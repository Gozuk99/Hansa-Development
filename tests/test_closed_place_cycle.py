"""Completed engine traces for an exactly redundant pre-win setup cycle."""

from copy import deepcopy
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.invariants import validate_game
from game.game_runner import create_headless_game
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction, RouteInteraction
from map_data.map_attributes import BonusMarker
from tests import test_equal_place_move_claim as fixture
from tests import test_self_play_training as sp_tests


class ClosedPlaceCycleTests(unittest.TestCase):
    CASES = ((1, 3, 0, 6), (2, 3, 21, 5), (3, 3, 20, 18))
    CLOSED = ((1, 4, 32, 6), (2, 3, 24, 5), (3, 3, 12, 18))

    def run_trace(self, game, trace):
        replay = deepcopy(game)
        for index in trace:
            self.assertTrue(replay.ai_action_mask()[index])
            replay.apply_ai_action(index)
            validate_game(replay)
        self.assertTrue(replay.game_end)
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, trace, completed=True, evaluation=False
        )
        self.assertEqual(result.winner_indices, (0,))
        return result

    def build(self, case, *, own=False, opponent=False, marker=False, staged=False):
        m, players, target, end = case
        game = create_headless_game(m, players, seed=124)
        game.set_interactive_errors(False)
        game.round_number = 2
        game.turn_number = 4
        player = game.current_player
        for _ in range(5):
            player.perform_upgrade("Actions")
        for _ in range(3):
            player.perform_upgrade("Book")
        if m == 1 and target == 32:
            for _ in range(3):
                player.perform_upgrade("Privilege")
        player.start_turn()
        player.score = 18 if own else 19
        target_route, end_route = (game.selected_map.routes[i] for i in (target, end))
        for post in end_route.posts:
            fixture.EqualPlaceMoveClaimTests.put(player, post)
        end_city = next(
            city
            for city in end_route.cities
            if city.offices[0].shape == "square" and city.offices[0].color == "WHITE"
        )
        fixture.EqualPlaceMoveClaimTests.office(player, end_city)
        if own or opponent:
            owner = player if own else game.players[1]
            fixture.EqualPlaceMoveClaimTests.office(owner, target_route.cities[0])
        if marker:
            marked = next(
                route
                for route in game.selected_map.routes
                if route.bonus_marker and route is not end_route
            )
            target_route.bonus_marker = marked.bonus_marker
            target_route.has_bonus_marker = True
            marked.bonus_marker = None
            marked.has_bonus_marker = False
        if staged:
            fixture.EqualPlaceMoveClaimTests.put(player, target_route.posts[0])
        game.current_full_cities_count = sum(
            all(o.controller is not None for o in city.offices) for city in game.selected_map.cities
        )
        validate_game(game)
        places = tuple(
            slot
            for slot, (route, post) in enumerate(game._post_catalogue)
            if route is target_route and post.owner is None
        )
        claim = CODEC.encode(RouteInteraction(target, 0))
        winning = CODEC.encode(RouteInteraction(end, 0))
        return game, places, claim, winning

    def test_exact_cycle_no_terminal_credit_all_maps(self):
        for case in self.CLOSED:
            with self.subTest(case=case):
                game, places, claim, winning = self.build(case)
                direct = self.run_trace(game, (winning,))
                detour = self.run_trace(game, places + (claim, winning))
                self.assertEqual(direct.final_scores, detour.final_scores)
                self.assertEqual(direct.terminal_rewards, detour.terminal_rewards)
                self.assertEqual((direct.spent_action_count, detour.spent_action_count), (1, 5))
                self.assertEqual(detour.linked_setup_credit_total, 0)
                self.assertTrue(all(not d.receives_terminal_credit for d in detour.decisions[:-1]))
                self.assertTrue(all(d.reward_to_go == 0 for d in detour.decisions[:-2]))
                self.assertEqual(detour.decisions[-2].reward_to_go, 0 if case[0] == 1 else -200)
                self.assertEqual(
                    detour.decisions[-1].reward_to_go, direct.decisions[-1].reward_to_go
                )

    def test_real_points_marker_and_staged_setup_are_not_closed_cycle(self):
        for case in self.CASES:
            for options, claim_reward in (
                ({"own": True}, 100),
                ({"marker": True}, 150),
                ({"opponent": True}, -100),
                ({"staged": True}, 0),
            ):
                with self.subTest(case=case, options=options):
                    game, places, claim, winning = self.build(case, **options)
                    detour = self.run_trace(game, places + (claim, winning))
                    # Opponent's real point means final outcome differs. This
                    # is outside the narrow zero-effect proof, not approval of
                    # the claim or any blanket reward for giving points away.
                    self.assertTrue(
                        all(d.receives_terminal_credit for d in detour.decisions[: len(places)])
                    )
                    self.assertEqual(detour.decisions[len(places)].immediate_reward, claim_reward)
                    self.assertEqual(
                        detour.linked_setup_credit_total, 25 if options.get("marker") else 0
                    )

    def test_selected_wasteful_claim_does_not_discredit_setup_with_useful_choice(self):
        for case in self.CASES:
            with self.subTest(case=case):
                game, places, claim, winning = self.build(case)
                preclaim = deepcopy(game)
                for index in places:
                    preclaim.apply_ai_action(index)
                self.assertTrue(
                    any(
                        isinstance(action, RouteInteraction)
                        and action.route_slot == case[2]
                        and action.interaction_slot != 0
                        for action in preclaim.get_legal_actions()
                    )
                )
                detour = self.run_trace(game, places + (claim, winning))
                self.assertTrue(all(d.receives_terminal_credit for d in detour.decisions[:-2]))
                self.assertFalse(detour.decisions[-2].receives_terminal_credit)

    def test_interleaved_free_marker_and_unready_winning_route_preserve_placement_credit(self):
        game, places, claim, winning = self.build(self.CLOSED[1])
        player = game.current_player
        game.selected_map.bonus_marker_pool.remove("3Actions")
        player.bonus_markers.append(BonusMarker("3Actions", owner=player))
        validate_game(game)
        # A free action after the otherwise closed cycle must break its proof.
        result = self.run_trace(game, places + (claim, 595, winning))
        self.assertTrue(all(d.receives_terminal_credit for d in result.decisions[: len(places)]))
        # The scoring route is not already complete. The later placement and
        # claim cannot be replayed as one direct winning action.
        target = game.selected_map.routes[self.CLOSED[1][3]]
        post = target.posts[-1]
        post.reset_post()
        player.personal_supply_squares += 1
        slot = next(i for i, (route, p) in enumerate(game._post_catalogue) if p is post)
        validate_game(game)
        self.assertFalse(game.ai_action_mask()[winning])
        result = self.run_trace(game, (595,) + places + (claim, slot, winning))
        self.assertTrue(
            all(d.receives_terminal_credit for d in result.decisions[1 : 1 + len(places)])
        )

    def test_playable_additional_office_marker_preserves_useful_merchant_setup(self):
        # Waren is green; a PlaceAdjacent marker may add a merchant office
        # despite both ordinary city offices requiring traders. The chosen
        # pointless body must not discredit these genuinely useful placements.
        game, slots, claim, winning = self.build((2, 3, 11, 5))
        player = game.current_player
        for _ in range(3):
            player.perform_upgrade("Bank")
        player.personal_supply_circles += player.general_stock_circles
        player.general_stock_circles = 0
        game.selected_map.bonus_marker_pool.remove("PlaceAdjacent")
        player.bonus_markers.append(BonusMarker("PlaceAdjacent", owner=player))
        validate_game(game)
        places = tuple(
            CODEC.encode(PostInteraction(CODEC.decode(index).post_slot, PieceShape.MERCHANT))
            for index in slots
        )
        ready = deepcopy(game)
        for index in places:
            ready.apply_ai_action(index)
            validate_game(ready)
        self.assertEqual(
            tuple(
                CODEC.encode(a)
                for a in ready.get_legal_actions()
                if isinstance(a, RouteInteraction) and a.route_slot == 11
            ),
            (claim,),
        )
        self.assertTrue(ready.ai_action_mask()[600])
        ready.apply_ai_action(600)
        self.assertTrue(ready.ai_action_mask()[421])
        proper = self.run_trace(game, places + (600, 421, winning))
        useless = self.run_trace(game, places + (claim, winning))
        self.assertGreater(proper.final_scores[0], useless.final_scores[0])
        self.assertEqual(useless.decisions[-2].reward_to_go, 0)
        self.assertTrue(all(d.receives_terminal_credit for d in useless.decisions[:-2]))

    def test_unused_full_income_before_independent_win_all_maps_banks(self):
        for case in self.CASES:
            for maxed in (False, True):
                with self.subTest(case=case, maxed=maxed):
                    game, _, _, winning = self.build(case)
                    p = game.current_player
                    if maxed:
                        for _ in range(3):
                            p.perform_upgrade("Bank")
                    p.general_stock_squares += 4
                    p.personal_supply_squares -= 4
                    validate_game(game)
                    income = CODEC.encode(
                        next(
                            a for a in game.get_legal_actions() if isinstance(a, IncomeInteraction)
                        )
                    )
                    direct = self.run_trace(game, (winning,))
                    detour = self.run_trace(game, (income, winning))
                    self.assertEqual(direct.final_scores, detour.final_scores)
                    self.assertEqual(direct.terminal_rewards, detour.terminal_rewards)
                    self.assertEqual((direct.spent_action_count, detour.spent_action_count), (1, 2))
                    self.assertEqual(detour.decisions[0].immediate_reward, 0)
                    self.assertEqual(detour.decisions[0].reward_to_go, 0)
                    self.assertFalse(detour.decisions[0].receives_terminal_credit)
                    self.assertEqual(
                        detour.decisions[1].reward_to_go, direct.decisions[0].reward_to_go
                    )

    def test_unused_partial_finite_income_retains_penalty_without_terminal(self):
        game, _, _, winning = self.build(self.CASES[0])
        p = game.current_player
        p.personal_supply_squares += p.general_stock_squares - 1
        p.general_stock_squares = 1
        validate_game(game)
        result = self.run_trace(game, (576, winning))
        self.assertAlmostEqual(result.decisions[0].immediate_reward, -200 / 3)
        self.assertAlmostEqual(result.decisions[0].reward_to_go, -200 / 3)
        self.assertFalse(result.decisions[0].receives_terminal_credit)

    def test_required_income_to_place_or_displace_keeps_terminal_credit(self):
        for displace in (False, True):
            with self.subTest(displace=displace):
                game, _, _, winning = self.build(self.CASES[0])
                p = game.current_player
                target = game.selected_map.routes[6]
                post = target.posts[-1]
                slot = next(i for i, (_, q) in enumerate(game._post_catalogue) if q is post)
                post.reset_post()
                p.general_stock_squares += 1
                if displace:
                    fixture.EqualPlaceMoveClaimTests.put(game.players[1], post)
                p.general_stock_squares += p.personal_supply_squares
                p.personal_supply_squares = 0
                validate_game(game)
                self.assertFalse(game.ai_action_mask()[winning])
                self.assertFalse(game.ai_action_mask()[slot])
                trace = (576, slot, 13, 736, winning) if displace else (576, slot, winning)
                result = self.run_trace(game, trace)
                self.assertTrue(result.decisions[0].receives_terminal_credit)
                self.assertGreater(result.decisions[0].reward_to_go, 0)

    def test_playable_marker_preserves_income_choice(self):
        game, _, _, winning = self.build(self.CASES[0])
        p = game.current_player
        game.selected_map.bonus_marker_pool.remove("3Actions")
        p.bonus_markers.append(BonusMarker("3Actions", owner=p))
        validate_game(game)
        self.assertTrue(game.ai_action_mask()[595])
        result = self.run_trace(game, (576, winning))
        self.assertTrue(result.decisions[0].receives_terminal_credit)

    def test_income_with_an_actual_favour_response_keeps_terminal_credit(self):
        game, _, _, winning = self.build(self.CASES[0])
        owner = game.players[1]
        tile = "+1IncomeIfOthersIncome"
        game.use_emperors_favour = True
        game.initialize_tile_pool()
        if tile not in game.tile_pool:
            game.tile_pool[0] = tile
        game.tile_pool.remove(tile)
        owner.tiles.append(tile)
        game.OneIncomeIfOthersIncomeOwner = owner
        validate_game(game)
        pending = deepcopy(game)
        pending.apply_ai_action(576)
        self.assertIs(pending.pending_income_favour_owner, pending.players[1])
        response = CODEC.encode(pending.get_legal_actions()[0])
        result = self.run_trace(game, (576, response, winning))
        self.assertTrue(result.decisions[0].receives_terminal_credit)
