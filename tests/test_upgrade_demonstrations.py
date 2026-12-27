from copy import deepcopy
from itertools import product
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_validation import state_fingerprint
from game.game_runner import legal_action_indices
from game.invariants import validate_game
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from map_data.constants import BANK_MAX_VALUES, BOOK_OF_KNOWLEDGE_MAX_VALUES, PRIVILEGE_COLORS
from training.balanced_curriculum import MATURITY_PROFILES
from training.self_play import apply_full_income_square_green_city_policy, training_action_mask
from training.upgrade_demonstrations import generate_upgrade_demonstration


ABILITIES = ("Actions", "Bank", "Book", "Privilege", "Keys")
PROFILES = {p.name: p for p in MATURITY_PROFILES}
CELLS = tuple(product((1, 2, 3), (3, 4, 5)))
APPROACHES = ("place", "move", "displace")
SHAPE_PAIRS = tuple(product(("square", "circle"), repeat=2))


def track_index(player, ability):
    if ability == "Actions":
        return player.actions_index
    if ability == "Keys":
        return player.keys_index
    if ability == "Bank":
        return BANK_MAX_VALUES.index(player.bank)
    if ability == "Book":
        return BOOK_OF_KNOWLEDGE_MAX_VALUES.index(player.book)
    if ability == "Privilege":
        return PRIVILEGE_COLORS.index(player.privilege)
    raise AssertionError(ability)


def network_facts(game, player):
    """Count offices in the largest connected component, not city controllers."""
    counts = {
        city: sum(o.controller is player for o in city.offices) for city in game.selected_map.cities
    }
    counts = {city: count for city, count in counts.items() if count}
    seen, components = set(), []
    for city in counts:
        if city in seen:
            continue
        pending, component = [city], {city}
        while pending:
            current = pending.pop()
            for route in current.routes:
                for neighbor in route.cities:
                    if neighbor in counts and neighbor not in component:
                        component.add(neighbor)
                        pending.append(neighbor)
        seen.update(component)
        components.append(component)
    largest = max(components, key=lambda group: sum(counts[c] for c in group), default=set())
    return (
        sum(counts[c] for c in largest),
        any(c.determine_controller() is not player for c in largest),
        any(counts[c] >= 2 for c in largest),
    )


class UpgradeDemonstrationWitnessTests(unittest.TestCase):
    def check_witness(
        self, demo, map_num, players, stage, ability, approach, pair=None, network=None
    ):
        start = demo.start_game
        self.assertEqual((start.map_num, len(start.players)), (map_num, players))
        self.assertEqual((demo.stage, demo.ability, demo.approach), (stage, ability, approach))
        self.assertFalse(start.game_end)
        profile = PROFILES[stage]
        self.assertLessEqual(profile.round_range[0], start.round_number)
        self.assertLessEqual(start.round_number, profile.round_range[1])
        if stage == "fresh":
            self.assertEqual(start.turn_number, 1)
            self.assertTrue(all(p.score == 0 for p in start.players))
            self.assertTrue(
                all(
                    post.owner is None
                    for route in start.selected_map.routes
                    for post in route.posts
                )
            )
            self.assertTrue(
                all(
                    office.controller is None
                    for city in start.selected_map.cities
                    for office in city.offices
                )
            )
            self.assertTrue(all(track_index(p, a) == 0 for p in start.players for a in ABILITIES))
        else:
            lo, hi = profile.score_range
            self.assertLessEqual(lo, max(p.score for p in start.players))
            self.assertLessEqual(max(p.score for p in start.players), hi)
        original = state_fingerprint(start)
        game = deepcopy(start)
        game.set_interactive_errors(False)
        validate_game(game)
        actor = game.players[demo.actor_index]
        self.assertEqual(track_index(actor, ability), demo.track_before)
        self.assertTrue(demo.action_trace)
        self.assertEqual(
            tuple(index for _, index, _ in demo.collector_actions), tuple(demo.action_trace)
        )
        self.assertEqual(
            tuple(i for i, (_, _, teach) in enumerate(demo.collector_actions) if teach),
            tuple(demo.learner_action_positions),
        )
        self.assertTrue(demo.learner_action_positions)
        approaches, displacement_pairs = set(), set()
        response_count = 0
        facts = None
        for step, (seat, index, teach) in enumerate(demo.collector_actions):
            self.assertEqual(seat, game.active_player)
            self.assertIn(index, legal_action_indices(game))
            if teach:
                self.assertEqual(seat, demo.actor_index)
                self.assertIsNot(game.turn_phase, TurnPhase.DISPLACEMENT)
            elif game.turn_phase is TurnPhase.DISPLACEMENT:
                response_count += 1
            action = DEFAULT_ACTION_CODEC.decode(index)
            if (
                teach
                and game.turn_phase is TurnPhase.ACTIONS
                and isinstance(action, PostInteraction)
            ):
                route, post = game.post_context(action.post_slot)
                if post.owner is actor:
                    approaches.add("move")
                elif post.owner is None:
                    if route is game.selected_map.routes[demo.route_slot]:
                        approaches.add("place")
                elif route is game.selected_map.routes[demo.route_slot]:
                    approaches.add("displace")
                    attacker = "square" if action.shape.value == "trader" else "circle"
                    displacement_pairs.add((attacker, post.owner_piece_shape))
            self.assertEqual(track_index(actor, ability), demo.track_before)
            if step + 1 == len(demo.collector_actions) and ability == "Keys":
                facts = network_facts(game, actor)
                self.assertEqual(facts[0], network)
                self.assertEqual(game.calculate_largest_network(actor), network)
            game.apply_ai_action(index)
            validate_game(game)
            if step + 1 < len(demo.collector_actions):
                self.assertEqual(track_index(actor, ability), demo.track_before)
                self.assertFalse(game.game_end)
        self.assertIsInstance(action, RouteInteraction)
        self.assertEqual(action.route_slot, demo.route_slot)
        self.assertTrue(teach)
        self.assertEqual(track_index(actor, ability), demo.track_before + 1)
        self.assertEqual(demo.track_after, demo.track_before + 1)
        self.assertFalse(game.game_end)
        self.assertFalse(game.game_end_pending_immediate_resolution)
        self.assertIn(approach, approaches)
        if approach == "displace":
            self.assertGreater(response_count, 0)
        if pair is not None:
            self.assertIn(pair, displacement_pairs)
        self.assertEqual(state_fingerprint(start), original)
        return facts

    def test_every_board_cell_and_maturity_replays_real_upgrade_on_legal_prefix(self):
        for stage_index, stage in enumerate(PROFILES):
            for cell_index, (map_num, players) in enumerate(CELLS):
                ability = ABILITIES[(stage_index + cell_index) % len(ABILITIES)]
                approach = APPROACHES[(stage_index + cell_index) % len(APPROACHES)]
                pair = (
                    SHAPE_PAIRS[(stage_index * 3 + cell_index) % 4]
                    if approach == "displace"
                    else None
                )
                options = (
                    {} if pair is None else dict(attacker_shape=pair[0], defender_shape=pair[1])
                )
                network = 2 if ability == "Keys" else None
                if network is not None:
                    options["network_size"] = network
                seed = 124 + 9 * stage_index + cell_index
                with self.subTest(
                    map=map_num,
                    players=players,
                    stage=stage,
                    ability=ability,
                    approach=approach,
                    seed=seed,
                ):
                    demo = generate_upgrade_demonstration(
                        map_num,
                        players,
                        seed,
                        stage,
                        ability,
                        approach,
                        maturity_profile=PROFILES[stage],
                        **options,
                    )
                    self.check_witness(
                        demo, map_num, players, stage, ability, approach, pair, network
                    )

    def test_extended_setup_witnesses_are_real_paid_actions(self):
        # Same generated seeds as the coverage audit, not custom boards.
        cases = (
            (20, 1, 3, "end", "Actions", "displace", ("circle", "square"), None, "income"),
            (24, 1, 3, "end", "Keys", "place", None, 2, "income"),
            (17, 1, 3, "late", "Book", "displace", ("square", "circle"), None, "place"),
            (112, 2, 4, "mid", "Book", "move", None, None, "place"),
            (197, 3, 4, "end", "Book", "displace", ("square", "circle"), None, "income"),
        )
        for i, map_num, players, stage, ability, approach, pair, network, prep in cases:
            with self.subTest(case=i):
                options = (
                    {} if pair is None else dict(attacker_shape=pair[0], defender_shape=pair[1])
                )
                demo = generate_upgrade_demonstration(
                    map_num,
                    players,
                    50124 + i * 100003,
                    stage,
                    ability,
                    approach,
                    maturity_profile=PROFILES[stage],
                    network_size=network,
                    extended_setup=True,
                    **options,
                )
                self.check_witness(demo, map_num, players, stage, ability, approach, pair, network)
                baseline = generate_upgrade_demonstration(
                    map_num,
                    players,
                    50124 + i * 100003,
                    stage,
                    ability,
                    approach,
                    maturity_profile=PROFILES[stage],
                    network_size=network,
                    **options,
                )
                self.assertEqual(demo.start_game.seed, baseline.start_game.seed)
                self.assertEqual(demo.route_slot, baseline.route_slot)
                self.assertEqual(demo.start_game.round_number, baseline.start_game.round_number)
                self.assertEqual(demo.track_before, baseline.track_before)
                self.assertEqual(demo.track_after, baseline.track_after)
                game = deepcopy(demo.start_game)
                for step, (_actor, index, _teach) in enumerate(demo.collector_actions):
                    # The legacy stock-based Move filter can exclude the original
                    # Move witness already. Check every new prep with it enabled;
                    # permit existing Move policy on the remaining interactions.
                    mask = training_action_mask(
                        game,
                        disable_move_action=(step == 0 or approach != "move"),
                        restrict_fresh_opening=True,
                    )
                    self.assertFalse(apply_full_income_square_green_city_policy(game, mask))
                    self.assertTrue(mask[index].item())
                    game.apply_ai_action(index)
                game = deepcopy(demo.start_game)
                first, second = [
                    DEFAULT_ACTION_CODEC.decode(index)
                    for _actor, index, _teach in demo.collector_actions[:2]
                ]
                self.assertTrue(all(teach for _, _, teach in demo.collector_actions[:2]))
                self.assertIsInstance(second, PostInteraction)
                if prep == "income":
                    self.assertIsInstance(first, IncomeInteraction)
                    self.assertEqual(game.current_player.personal_supply_squares, 0)
                    self.assertEqual(game.current_player.personal_supply_circles, 0)
                    for shape in (PieceShape.TRADER, PieceShape.MERCHANT):
                        self.assertNotIn(
                            PostInteraction(second.post_slot, shape), game.get_legal_actions()
                        )
                else:
                    self.assertIsInstance(first, PostInteraction)
                    route, post = game.post_context(first.post_slot)
                    self.assertIs(route, game.selected_map.routes[demo.route_slot])
                    self.assertIsNone(post.owner)
                game.apply_structured_action(first)
                self.assertIn(second, game.get_legal_actions())
                self.assertEqual(
                    game.current_player.actions_remaining,
                    demo.start_game.current_player.actions_remaining - 1,
                )

    def test_extended_setup_fallback_reuses_original_proof(self):
        args = (1, 3, 50124 + 20 * 100003, "end", "Actions", "displace")
        kwargs = dict(
            attacker_shape="circle", defender_shape="square", maturity_profile=PROFILES["end"]
        )
        original = generate_upgrade_demonstration(*args, **kwargs)
        with patch(
            "training.upgrade_demonstrations._extended_setup_witness", return_value=None
        ) as extend:
            recovered = generate_upgrade_demonstration(*args, extended_setup=True, **kwargs)
        extend.assert_called_once()
        self.assertEqual(
            state_fingerprint(original.start_game), state_fingerprint(recovered.start_game)
        )
        self.assertEqual(original.collector_actions, recovered.collector_actions)

    def test_every_legal_displacement_shape_pair_has_real_responder_and_upgrade(self):
        for index, pair in enumerate(SHAPE_PAIRS):
            with self.subTest(pair=pair):
                demo = generate_upgrade_demonstration(
                    1,
                    3,
                    310 + index,
                    "mid",
                    "Bank",
                    "displace",
                    maturity_profile=PROFILES["mid"],
                    attacker_shape=pair[0],
                    defender_shape=pair[1],
                )
                self.check_witness(demo, 1, 3, "mid", "Bank", "displace", pair)

    def test_fresh_map2_five_player_merchant_keys_rescues_exhausted_seed(self):
        # Batch 2 lesson 139 exhausted all original attempts for this setup seed.
        seed = 27_696_903_087_460_000
        pair = ("circle", "circle")
        demo = generate_upgrade_demonstration(
            2,
            5,
            seed,
            "fresh",
            "Keys",
            "displace",
            attacker_shape=pair[0],
            defender_shape=pair[1],
            network_size=3,
        )
        self.check_witness(demo, 2, 5, "fresh", "Keys", "displace", pair, 3)

    def test_keys_network_uses_actual_offices_at_claim(self):
        cases = (
            (1, 3, 126, "fresh", "place", 2),
            (2, 4, 127, "fresh", "move", 3),
            (3, 5, 128, "fresh", "displace", 3),
            (1, 3, 129, "early", "move", 3),
            (2, 4, 130, "mid", "displace", 4),
            (3, 5, 131, "late", "place", 7),
            (3, 5, 131, "late", "place", 5),
            (1, 3, 132, "end", "move", 6),
        )
        for map_num, players, seed, stage, approach, size in cases:
            with self.subTest(size=size, stage=stage, map_num=map_num, approach=approach):
                demo = generate_upgrade_demonstration(
                    map_num,
                    players,
                    seed,
                    stage,
                    "Keys",
                    approach,
                    maturity_profile=PROFILES[stage],
                    network_size=size,
                )
                facts = self.check_witness(
                    demo, map_num, players, stage, "Keys", approach, network=size
                )
                if seed in (129, 132):
                    self.assertTrue(facts[1], "Count offices in cities controlled by rivals")
                if seed == 131:
                    self.assertTrue(facts[2], "Count multiple own offices in one city")

    def test_maritime_and_regional_upgrade_routes_are_real_legal_witnesses(self):
        cases = (
            (13, 104000436, "Actions", "place"),  # Carlisle–Chester, two Merchant posts
            (7, 124, "Actions", "move"),  # Conway–Chester, Wales
            (2, 8000148, "Bank", "displace"),  # Dunbar–Newcastle, Scotland
        )
        for slot, seed, ability, approach in cases:
            with self.subTest(slot=slot, ability=ability, approach=approach):
                demo = generate_upgrade_demonstration(
                    3,
                    5,
                    seed,
                    "mid",
                    ability,
                    approach,
                    maturity_profile=PROFILES["mid"],
                    route_slot=slot,
                )
                self.assertEqual(demo.route_slot, slot)
                route = demo.start_game.selected_map.routes[slot]
                if slot == 13:
                    self.assertEqual(
                        sum(post.required_shape == "circle" for post in route.posts), 2
                    )
                elif slot == 7:
                    self.assertEqual(route.region, "Wales")
                else:
                    self.assertEqual(route.region, "Scotland")
                self.check_witness(demo, 3, 5, "mid", ability, approach)

    def test_same_seed_repeats_and_different_seeds_change_real_choices(self):
        def create(seed):
            return generate_upgrade_demonstration(
                1, 5, seed, "fresh", "Actions", "place", maturity_profile=PROFILES["fresh"]
            )

        first, repeated = create(124), create(124)
        self.assertEqual(
            state_fingerprint(first.start_game), state_fingerprint(repeated.start_game)
        )
        self.assertEqual(first.collector_actions, repeated.collector_actions)
        variants = (first,) + tuple(create(seed) for seed in (125, 126, 127, 128, 129))
        self.assertGreater(len({d.actor_index for d in variants}), 1)
        self.assertGreater(len({d.route_slot for d in variants}), 1)
        self.assertGreater(len({d.collector_actions for d in variants}), 1)

    def test_dual_upgrades_are_two_real_distinct_claims_and_only_primary_is_forced(self):
        cases = (
            (1, 3, 124, "mid", "Actions", "place", None),
            (2, 4, 125, "late", "Bank", "move", None),
            (3, 5, 126, "end", "Privilege", "displace", None),
            (1, 4, 127, "late", "Keys", "place", 5),
            (2, 5, 128, "mid", "Keys", "move", 5),
            (3, 3, 129, "end", "Keys", "displace", 6),
        )
        for map_num, players, seed, stage, ability, approach, network in cases:
            with self.subTest(
                map_num=map_num,
                players=players,
                seed=seed,
                stage=stage,
                ability=ability,
                approach=approach,
            ):
                options = {} if network is None else {"network_size": network}
                demo = generate_upgrade_demonstration(
                    map_num,
                    players,
                    seed,
                    stage,
                    ability,
                    approach,
                    maturity_profile=PROFILES[stage],
                    dual_upgrade=True,
                    **options,
                )
                self.check_witness(
                    demo, map_num, players, stage, ability, approach, network=network
                )
                self.assertIn(demo.secondary_ability, ABILITIES)
                self.assertNotEqual(demo.secondary_ability, demo.ability)
                self.assertNotEqual(demo.secondary_route_slot, demo.route_slot)
                self.assertNotIn(demo.secondary_action_index, demo.action_trace)
                primary_index = demo.collector_actions[-1][1]
                game = deepcopy(demo.start_game)
                for _, index, _ in demo.collector_actions[:-1]:
                    game.apply_ai_action(index)
                self.assertEqual(game.current_player_index, demo.actor_index)
                self.assertIs(game.turn_phase, TurnPhase.ACTIONS)
                self.assertIn(primary_index, legal_action_indices(game))
                self.assertIn(demo.secondary_action_index, legal_action_indices(game))
                primary = DEFAULT_ACTION_CODEC.decode(primary_index)
                secondary = DEFAULT_ACTION_CODEC.decode(demo.secondary_action_index)
                self.assertIsInstance(primary, RouteInteraction)
                self.assertIsInstance(secondary, RouteInteraction)
                self.assertGreaterEqual(primary.interaction_slot, 3)
                self.assertGreaterEqual(secondary.interaction_slot, 3)
                self.assertEqual(
                    (primary.route_slot, secondary.route_slot),
                    (demo.route_slot, demo.secondary_route_slot),
                )
                actor = game.players[demo.actor_index]
                primary_before = track_index(actor, ability)
                secondary_before = track_index(actor, demo.secondary_ability)
                # Both alternatives independently grant their actual track advances.
                alternate = deepcopy(game)
                alternate.apply_ai_action(demo.secondary_action_index)
                validate_game(alternate)
                other_actor = alternate.players[demo.actor_index]
                self.assertEqual(
                    track_index(other_actor, demo.secondary_ability), secondary_before + 1
                )
                self.assertEqual(track_index(other_actor, ability), primary_before)
                # The teacher stops after primary; the prepared second choice is still legal.
                game.apply_ai_action(primary_index)
                validate_game(game)
                self.assertEqual(track_index(actor, ability), primary_before + 1)
                self.assertEqual(track_index(actor, demo.secondary_ability), secondary_before)
                self.assertFalse(game.game_end)
                self.assertEqual(game.current_player_index, demo.actor_index)
                self.assertIs(game.turn_phase, TurnPhase.ACTIONS)
                self.assertIn(demo.secondary_action_index, legal_action_indices(game))
                game.apply_ai_action(demo.secondary_action_index)
                validate_game(game)
                self.assertEqual(track_index(actor, demo.secondary_ability), secondary_before + 1)
