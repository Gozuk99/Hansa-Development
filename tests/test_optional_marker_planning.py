"""Real engine proofs for held upgrades/adjacent offices and permanent Move2."""

from copy import deepcopy
import pickle
from unittest import TestCase, mock

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.optional_marker_planning import (
    ADJACENT,
    UPGRADE,
    possible_optional_marker_plan,
    productive_optional_marker_plan,
)
from game.route_planning import _outcome, step_matches
from game.strategic_coach import action_route
from game.structured_actions import AbilityInteraction, PostInteraction, RouteInteraction
from map_data.map_attributes import BonusMarker
from tests.test_marker_resolution import spend_fixture_piece
from tests.test_marker_workflow_serialization import grant_from_pool
from tests.test_strategic_coach import apply, legal, q


def fill(actor, posts):
    for post in posts:
        shape = post.required_shape or "square"
        spend_fixture_piece(actor, shape)
        post.claim(actor, shape)


def empty_personal(actor):
    actor.general_stock_squares += actor.personal_supply_squares
    actor.general_stock_circles += actor.personal_supply_circles
    actor.personal_supply_squares = actor.personal_supply_circles = 0


def first_office(game, city, owner):
    office = city.offices[0]
    spend_fixture_piece(owner, office.shape)
    if owner is game.current_player:
        city.update_next_open_office_ownership(game)
    else:
        office.controller = owner
        office.owner_piece_shape = office.shape
        office.color = owner.color
        if office.awards_points:
            owner.score += office.awards_points


def move_fixture(map_num, players=3, *, force_upgrade=True):
    game = create_headless_game(map_num, players, seed=144)
    actor = game.current_player
    if map_num == 2:
        actor.perform_upgrade("Book")
        actor.perform_upgrade("Privilege")
    maritime = next(
        r
        for r in game.selected_map.routes
        if r.has_permanent_bm_type == "MoveAny2"
        and (map_num == 2 or any(c.name == "Calais" for c in r.cities))
    )
    target = next(
        r
        for r in game.selected_map.routes
        if action_route(r)
        and r.region is None
        and not r.bonus_marker
        and not r.permanent_bonus_marker
        and len(r.posts) == (3 if map_num == 2 else 4)
    )
    fill(actor, maritime.posts)
    fill(actor, target.posts[:-2])
    donors = []
    for route in game.selected_map.routes:
        if (
            route in (maritime, target)
            or route.bonus_marker
            or route.permanent_bonus_marker
            or (force_upgrade and len(route.posts) < 4)
        ):
            continue
        post = next(
            (
                p
                for p in route.posts
                if p.required_shape in (None, "square") and p.region == target.posts[-1].region
            ),
            None,
        )
        if post:
            fill(actor, [post])
            donors.append(post)
        if len(donors) == 2:
            break
    if force_upgrade:
        if map_num == 2:
            # Mismar is already occupied (pink office unlocked later), while
            # Stralsund's orange office is a legal maritime claim.
            first_office(game, next(c for c in target.cities if c.name == "Mismar"), actor)
        else:
            for city in target.cities:
                first_office(game, city, actor)
    empty_personal(actor)
    validate_game(game)
    return game, maritime, target, donors


def upgrade_fixture(map_num, players=3, *, force_book=True):
    game = create_headless_game(map_num, players, seed=144)
    actor = game.current_player
    target = next(
        r
        for r in game.selected_map.routes
        if any("Book" in c.upgrade_city_type for c in r.cities)
        and r.region is None
        and not r.bonus_marker
        and not r.permanent_bonus_marker
        and all(p.required_shape in (None, "square") for p in r.posts)
    )
    fill(actor, target.posts[:-1])
    if force_book:
        # No competing office is available. The released action-upgrade
        # trader is the only personal supply piece with which to fill.
        for city in target.cities:
            if actor.player_can_claim_office(city.offices[0].color):
                first_office(game, city, actor)
            else:
                rival = game.players[1]
                while not rival.player_can_claim_office(city.offices[0].color):
                    rival.perform_upgrade("Privilege")
                first_office(game, city, rival)
        empty_personal(actor)
    actor.spend_action()
    grant_from_pool(game, "UpgradeAbility")
    validate_game(game)
    return game, target


def adjacent_fixture(map_num, players=3):
    game = create_headless_game(map_num, players, seed=144)
    actor, rival = game.players[:2]
    for _ in range(4):
        actor.perform_upgrade("Keys")
    names = {
        1: ("Dortmund", "Duisburg", "Paderborn"),
        2: ("Breslau", "Frankfurt", "Krackau"),
        3: ("Hereford", "Coventry", "Chester"),
    }[map_num]
    center, left, right = [
        next(c for c in game.selected_map.cities if c.name == name) for name in names
    ]
    route = next(r for r in center.routes if left in r.cities)
    for city in (left, right):
        first_office(game, city, actor)
    first_office(game, center, rival)
    fill(actor, route.posts)
    actor.spend_action()
    game.selected_map.bonus_marker_pool.remove("PlaceAdjacent")
    actor.bonus_markers.append(BonusMarker("PlaceAdjacent", actor))
    validate_game(game)
    return game, center, route


class OptionalMarkerPlanningTests(TestCase):
    def replay(self, game, proof):
        self.assertIsNotNone(proof)
        for step in proof:
            self.assertTrue(step_matches(game, step, legal(game)))
            apply(game, step.action_index)

    def test_terminal_only_preview_does_not_commit_productive_nonterminal_chain(self):
        game, *_ = adjacent_fixture(2)
        self.assertIsNotNone(productive_optional_marker_plan(game, legal(game), None, legal))
        self.assertIsNone(
            productive_optional_marker_plan(game, legal(game), None, legal, only_terminal_win=True)
        )

    def test_permanent_move2_then_upgrade_all_six_variants(self):
        for map_num in (2, 3):
            for players in (3, 4, 5):
                with self.subTest(map=map_num, players=players):
                    game, maritime, target, _ = move_fixture(map_num, players)
                    before = _outcome(game, 0)
                    actor = game.current_player
                    proof = productive_optional_marker_plan(game, legal(game), q, legal)
                    self.replay(game, proof)
                    self.assertEqual(
                        CODEC.decode(proof[0].action_index).route_slot,
                        game.selected_map.routes.index(maritime),
                    )
                    self.assertEqual(
                        CODEC.decode(proof[-1].action_index).route_slot,
                        game.selected_map.routes.index(target),
                    )
                    self.assertEqual(actor.paid_actions_spent_this_turn, 2)
                    self.assertEqual(actor.actions, 3)
                    self.assertGreater(_outcome(game, 0).offices, before.offices)

    def test_upgrade_releases_stock_grants_capacity_and_finishes_book_all_nine(self):
        for map_num in (1, 2, 3):
            for players in (3, 4, 5):
                with self.subTest(map=map_num, players=players):
                    game, _ = upgrade_fixture(map_num, players)
                    actor = game.current_player
                    assert not actor.personal_supply_squares
                    proof = productive_optional_marker_plan(game, legal(game), q, legal)
                    self.replay(game, proof)
                    self.assertEqual(proof[0].action_index, UPGRADE)
                    self.assertEqual(actor.actions, 3)
                    self.assertEqual(actor.book, 3)
                    self.assertEqual(actor.paid_actions_spent_this_turn, 3)

    def test_non_east_west_network_bridge_all_nine(self):
        for map_num in (1, 2, 3):
            for players in (3, 4, 5):
                with self.subTest(map=map_num, players=players):
                    game, center, _ = adjacent_fixture(map_num, players)
                    actor = game.current_player
                    original = _outcome(game, 0)
                    self.assertEqual(game.calculate_largest_network(actor), 1)
                    proof = productive_optional_marker_plan(game, legal(game), q, legal)
                    self.replay(game, proof)
                    self.assertEqual(proof[0].action_index, ADJACENT)
                    self.assertEqual(game.calculate_largest_network(actor), 3)
                    self.assertEqual(_outcome(game, 0).score - original.score, 9)
                    self.assertEqual(_outcome(game, 0).margin - original.margin, 8)
                    self.assertIs(center.determine_controller(), game.players[1])

    def test_preserve_better_office_instead_of_forcing_upgrade(self):
        game, _, _, _ = move_fixture(3, force_upgrade=False)
        actor = game.current_player
        before = _outcome(game, 0)
        proof = productive_optional_marker_plan(game, legal(game), q, legal)
        self.replay(game, proof)
        self.assertEqual(actor.actions, 2)
        self.assertEqual(_outcome(game, 0).score - before.score, 12)

        game, _ = upgrade_fixture(1, force_book=False)
        actor = game.current_player
        proof = productive_optional_marker_plan(game, legal(game), q, legal)
        self.replay(game, proof)
        self.assertEqual(actor.actions, 3)
        self.assertEqual(actor.book, 2)
        self.assertGreater(_outcome(game, 0).offices, 0)

    def test_insufficient_actions_no_compatible_donors_or_duplicate_action_step(self):
        game, _, _, _ = move_fixture(2)
        game.current_player.spend_action()
        self.assertFalse(possible_optional_marker_plan(game, legal(game)))
        self.assertIsNone(productive_optional_marker_plan(game, legal(game), q, legal))

        game, maritime, target, donors = move_fixture(3)
        actor = game.current_player
        for post in donors:
            post.reset_post()
            actor.general_stock_squares += 1
        # A maritime free Move2 cannot relocate Welsh/Scottish pieces into
        # the English target. The normal Move rule is not a substitute.
        wrong = next(
            post
            for r in game.selected_map.routes
            if r not in (maritime, target)
            for post in r.posts
            if post.owner is None
            and post.required_shape in (None, "square")
            and post.region != target.posts[-1].region
        )
        fill(actor, [wrong])
        validate_game(game)
        self.assertIsNone(productive_optional_marker_plan(game, legal(game), q, legal))

        game, _ = upgrade_fixture(1)
        actor = game.current_player
        actor.perform_upgrade("Actions")
        actor.spend_action()  # One action left; next Actions step repeats capacity.
        empty_personal(actor)
        validate_game(game)
        self.assertIsNone(productive_optional_marker_plan(game, legal(game), q, legal))
        self.assertIn(UPGRADE, legal(game))

    def test_hidden_order_unchanged_live_mask_and_immediate_win_preserved(self):
        game, center, route = adjacent_fixture(1)
        original = pickle.dumps(game)
        alternate = deepcopy(game)
        alternate.selected_map.bonus_marker_pool.reverse()
        result = productive_optional_marker_plan(game, legal(game), q, legal)
        self.assertEqual(
            result, productive_optional_marker_plan(alternate, legal(alternate), q, legal)
        )
        self.assertEqual(pickle.dumps(game), original)

        def masked(board):
            return tuple(
                i
                for i in legal(board)
                if not (
                    board.waiting_for_bm_place_adjacent
                    and isinstance(CODEC.decode(i), RouteInteraction)
                )
            )

        self.assertIsNone(productive_optional_marker_plan(game, legal(game), q, masked))
        game.current_player.score = 19
        direct = CODEC.encode(RouteInteraction(game.selected_map.routes.index(route), 0))
        branch = deepcopy(game)
        apply(branch, direct)
        self.assertTrue(_outcome(branch, 0).won)
        self.assertIsNone(productive_optional_marker_plan(game, legal(game), q, legal))

    def test_actual_collector_integrates_late_without_epsilon_override(self):
        import torch

        from ai.ai_model import HansaNNOutput
        from game.action_schema import ACTION_SPACE_SIZE
        from tests import test_self_play_training as fixtures
        from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig

        for epsilon in (False, True):
            game, _, _ = adjacent_fixture(1)
            game.round_number = 12
            game.turn_number = 34
            validate_game(game)
            trainer = SelfPlayTrainer(
                model=fixtures.TinyDualHead(),
                config=TrainingConfig(
                    seed=144,
                    route_planning=True,
                    max_actions=1 if epsilon else 2,
                    disable_move_action=False,
                ),
            )
            scores = torch.zeros((1, ACTION_SPACE_SIZE))

            def prefer_other(values, indices, tier, equivalent_groups=None, semantic_q_scores=None):
                groups = equivalent_groups or tuple((i,) for i in indices)
                choice = next((index for index in indices if index != ADJACENT), indices[0])
                group = next(g for g in groups if choice in g)
                return ActionSelection(choice, epsilon, 1, len(groups), group, (0.0,) * len(groups))

            with (
                mock.patch("training.self_play.load_game", return_value=game),
                mock.patch.object(
                    trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
                ),
                mock.patch.object(trainer, "_select_action", side_effect=prefer_other),
            ):
                result = trainer.collect_game(
                    fixtures.STATE, evaluation=True, capture_action_limit=True
                )
            self.assertEqual(result.route_plans_converted, 0 if epsilon else 1)
            self.assertEqual(result.route_plan_interactions, 0 if epsilon else 2)
            self.assertEqual(result.route_plans_aborted, 0)
