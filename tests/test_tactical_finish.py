import pickle
import unittest
from copy import deepcopy

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    BonusMarkerInteraction,
    IncomeInteraction,
    PieceShape,
    RouteInteraction,
)
from game.tactical_finish import _prove, _stock_line, find_tactical_finish
from map_data.map_attributes import BonusMarker
from tests.near_term_fixtures import shared_near_term_win
from training.balanced_state_generator import EndingCondition
from training.near_term_win import generate_near_term_win


class TacticalFinishTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        fixture = generate_near_term_win(14_000_042, max_attempts=2)
        cls._fixture_bytes = pickle.dumps(fixture, protocol=pickle.HIGHEST_PROTOCOL)

    def setUp(self):
        self.fixture = pickle.loads(self._fixture_bytes)
        self.game = self.fixture.game
        self.game.current_player.messages_enabled = False

    def test_verifies_final_scores_without_mutating_input(self):
        game = self.game
        before = game.projected_scores()
        legal = game.get_legal_actions()
        state = game.rng.getstate()
        result = find_tactical_finish(game, max_seconds=2)
        self.assertIsNotNone(result)
        self.assertEqual(result.winner_seat, 2)
        self.assertEqual(before, (26, 29, 26))
        self.assertEqual(result.final_scores, (26, 30, 26))
        replay = deepcopy(game)
        actor = replay.current_player
        for index in result.action_indices:
            action = CODEC.decode(index)
            self.assertIn(action, replay.get_legal_actions())
            replay.apply_structured_action(action)
        self.assertTrue(replay.game_end)
        self.assertEqual(replay.end_the_game(), [actor])
        self.assertEqual(game.get_legal_actions(), legal)
        self.assertEqual(game.rng.getstate(), state)
        self.assertEqual(game.projected_scores(), before)
        self.assertFalse(game.game_end)

    def test_empty_marker_pool_turns_a_move_and_claim_into_a_verified_finish(self):
        fixture = shared_near_term_win(
            10, ending_condition=EndingCondition.NEAR_BONUS_MARKERS, max_attempts=1
        )
        game = fixture.game
        game.current_player.messages_enabled = False
        before = game.projected_scores()
        legal = game.get_legal_actions()
        rng = game.rng.getstate()
        self.assertEqual(before, (24, 27, 26))

        result = find_tactical_finish(game, max_lines=10, max_seconds=3)
        self.assertIsNotNone(result)
        self.assertEqual(result.winner_seat, 3)
        self.assertEqual(result.final_scores, (24, 27, 31))
        last_move = CODEC.decode(result.action_indices[-1])
        self.assertEqual(last_move, RouteInteraction(fixture.target_route_slot, 0))
        replay = deepcopy(game)
        actor = replay.current_player
        for index in result.action_indices[:-1]:
            replay.apply_ai_action(index)
        self.assertFalse(replay.game_end)
        immediate = find_tactical_finish(replay, max_lines=10, max_seconds=3)
        self.assertEqual(immediate.action_indices, result.action_indices[-1:])
        replay.apply_ai_action(result.action_indices[-1])
        self.assertTrue(replay.bonus_pool_exhausted_during_claim)
        self.assertEqual(replay.end_the_game(), [actor])
        self.assertEqual(actor.paid_actions_spent_this_turn, 2)
        self.assertLess(max(player.score for player in replay.players), 20)

        for keep_target_marker in (False, True):
            with self.subTest(keep_target_marker=keep_target_marker):
                control = deepcopy(game)
                route = control.selected_map.routes[fixture.target_route_slot]
                source = route
                if keep_target_marker:
                    source = next(
                        r
                        for r in control.selected_map.routes
                        if r is not route and r.bonus_marker is not None
                    )
                control.selected_map.bonus_marker_pool.append(source.bonus_marker.type)
                source.bonus_marker = None
                source.has_bonus_marker = False
                validate_loaded_game(control)
                self.assertIsNone(find_tactical_finish(control, max_lines=10, max_seconds=3))
                for index in result.action_indices:
                    control.apply_ai_action(index)
                self.assertFalse(control.game_end)

        self.assertEqual(game.projected_scores(), before)
        self.assertEqual(game.get_legal_actions(), legal)
        self.assertEqual(game.rng.getstate(), rng)

    def test_move_then_office_can_fill_the_last_city(self):
        game = shared_near_term_win(
            8, ending_condition=EndingCondition.NEAR_COMPLETED_CITIES, max_attempts=1
        ).game
        game.set_interactive_errors(False)
        before = game.projected_scores()
        legal = game.get_legal_actions()
        rng = game.rng.getstate()
        result = find_tactical_finish(game, max_seconds=3)
        self.assertIsNotNone(result)
        self.assertEqual(result.winner_seat, 3)
        self.assertEqual(result.final_scores, (25, 26, 29))
        claim = CODEC.decode(result.action_indices[-1])
        self.assertIsInstance(claim, RouteInteraction)
        self.assertIn(claim.interaction_slot, (1, 2))

        replay = deepcopy(game)
        actor = replay.current_player
        for index in result.action_indices:
            self.assertIs(replay.current_player, actor)
            replay.apply_ai_action(index)
        self.assertTrue(replay.game_end)
        self.assertEqual(replay.end_the_game(), [actor])
        self.assertEqual(actor.paid_actions_spent_this_turn, 2)
        self.assertEqual(replay.current_full_cities_count, replay.selected_map.max_full_cities)
        self.assertEqual(game.projected_scores(), before)
        self.assertEqual(game.get_legal_actions(), legal)
        self.assertEqual(game.rng.getstate(), rng)
        self.assertFalse(game.game_end)

        # Removing a different full city's final office makes the same line non-terminal.
        control = deepcopy(game)
        route = control.selected_map.routes[claim.route_slot]
        city = next(
            city
            for city in control.selected_map.cities
            if city.city_is_full() and city not in route.cities
        )
        office = next(office for office in reversed(city.offices) if office.controller)
        owner = office.controller
        stock = f"general_stock_{office.owner_piece_shape}s"
        setattr(owner, stock, getattr(owner, stock) + 1)
        office.controller = office.owner_piece_shape = None
        office.color = office.printed_privilege
        control.check_for_game_end()
        validate_loaded_game(control)
        self.assertIsNone(find_tactical_finish(control, max_seconds=3))
        for index in result.action_indices:
            control.apply_ai_action(index)
        self.assertFalse(control.game_end)

        # Two pieces on the target route, then a full round of ordinary Income.
        # Remove the one other owned post, so no Move origin can complete this route.
        stock_game = deepcopy(game)
        for index in (7, 52, 29, 30, 576, 576, 576, 576, 576, 576):
            stock_game.apply_ai_action(index)
        actor = stock_game.current_player
        target = stock_game.selected_map.routes[10]
        for route, post in stock_game._post_catalogue:
            if route is not target and post.owner is actor:
                field = f"general_stock_{post.owner_piece_shape}s"
                setattr(actor, field, getattr(actor, field) + 1)
                post.owner = post.owner_piece_shape = None
        validate_loaded_game(stock_game)
        self.assertEqual(actor.actions_remaining, 2)
        stock_result = find_tactical_finish(stock_game, max_seconds=3)
        self.assertIsNotNone(stock_result)
        self.assertEqual(stock_result.action_indices, (31, 316))
        self.assertEqual(stock_result.winner_seat, actor.order)
        self.assertEqual(stock_result.final_scores, (25, 26, 29))
        for index in stock_result.action_indices:
            stock_game.apply_ai_action(index)
        self.assertTrue(stock_game.game_end)
        self.assertEqual(stock_game.end_the_game(), [actor])
        self.assertEqual(actor.paid_actions_spent_this_turn, 2)

    def test_rejects_illegal_actions_and_turn_handover(self):
        game = self.game
        actions = tuple(map(CODEC.decode, self.fixture.action_indices))
        self.assertIsNone(_prove(game, actions[-1:], lambda: False))
        income = next(
            action for action in game.get_legal_actions() if isinstance(action, IncomeInteraction)
        )
        self.assertIsNone(_prove(game, (income, *actions), lambda: False))
        game.apply_structured_action(income)
        actor = game.current_player
        spent = [
            marker for marker in actor.bonus_markers if marker.type in ("3Actions", "4Actions")
        ]
        actor.used_bonus_markers.extend(spent)
        actor.bonus_markers[:] = [marker for marker in actor.bonus_markers if marker not in spent]
        # Owning the tile does not give us another activation mid-turn.
        game.OneActionOwner = actor
        self.assertIsNone(find_tactical_finish(game, max_seconds=2))

    def test_one_owned_action_grant_can_enable_the_win_without_stacking(self):
        for kinds in (("3Actions",), ("4Actions",), ("3Actions", "4Actions")):
            with self.subTest(kinds=kinds):
                game = deepcopy(self.game)
                actor = game.current_player
                actor.bonus_markers = [BonusMarker(kind, actor) for kind in kinds]
                income = next(
                    action
                    for action in game.get_legal_actions()
                    if isinstance(action, IncomeInteraction)
                )
                game.apply_structured_action(income)
                self.assertEqual(actor.actions_remaining, 1)
                result = find_tactical_finish(game, max_seconds=2)
                self.assertIsNotNone(result)
                actions = tuple(map(CODEC.decode, result.action_indices))
                self.assertEqual(
                    [action for action in actions if isinstance(action, BonusMarkerInteraction)],
                    [BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[kinds[0]])],
                )
                self.assertIsInstance(actions[0], BonusMarkerInteraction)
                self.assertEqual(result.final_scores, (26, 30 if len(kinds) == 2 else 27, 26))
                self.assertEqual([marker.type for marker in actor.bonus_markers], list(kinds))
                self.assertEqual(actor.actions_remaining, 1)

    def test_stock_finish_can_use_two_owned_three_action_markers(self):
        for tile in (False, True):
            with self.subTest(tile=tile):
                game = create_headless_game(
                    map_num=1, num_players=3, seed=126, use_emperors_favour=tile
                )
                actor = game.current_player
                if tile:
                    game.tile_pool.remove("+1Action")
                    actor.tiles.append("+1Action")
                    game.OneActionOwner = actor
                    actor.start_turn(extra_actions=1)

                # Halle's sole adjacent route requires four placements.
                route = game.selected_map.routes[30]
                self.assertEqual(route.cities[0].name, "Halle")
                office = route.cities[0].offices[0]
                office.controller = actor
                office.owner_piece_shape = "square"
                office.color = actor.color
                actor.general_stock_squares -= 1
                for player in game.players:
                    player.score = 19
                for _ in range(2):
                    game.selected_map.bonus_marker_pool.remove("3Actions")
                    actor.bonus_markers.append(BonusMarker("3Actions", actor))

                while actor.actions_remaining > 1:
                    income = next(
                        action
                        for action in game.get_legal_actions()
                        if isinstance(action, IncomeInteraction)
                    )
                    game.apply_structured_action(income)
                game.check_for_game_end()
                validate_loaded_game(game)
                self.assertEqual(actor.actions_at_turn_start, 3 if tile else 2)
                self.assertEqual(actor.actions_remaining, 1)

                result = find_tactical_finish(game, max_seconds=3)
                self.assertIsNotNone(result)
                self.assertEqual(result.action_indices, (595, 595, 94, 95, 96, 97, 286))
                self.assertEqual(result.final_scores, (26, 19, 19))
                self.assertEqual(result.winner_seat, 1)
                self.assertEqual([marker.type for marker in actor.bonus_markers], ["3Actions"] * 2)
                self.assertEqual(actor.actions_remaining, 1)

                control = deepcopy(game)
                control.current_player.bonus_markers.pop()
                control.selected_map.bonus_marker_pool.append("3Actions")
                validate_loaded_game(control)
                actions = tuple(map(CODEC.decode, result.action_indices))
                self.assertIsNone(_prove(control, actions, lambda: False))
                self.assertIsNone(find_tactical_finish(control, max_seconds=3))

                replay = deepcopy(game)
                player = replay.current_player
                start_paid = player.paid_actions_spent_this_turn
                for index, action in enumerate(actions):
                    self.assertIs(replay.current_player, player)
                    replay.apply_structured_action(action)
                    if index < 2:
                        self.assertEqual(len(player.bonus_markers), 1 - index)
                        self.assertEqual(len(player.used_bonus_markers), index + 1)
                self.assertTrue(replay.game_end)
                self.assertEqual(replay.end_the_game(), [player])
                self.assertEqual(player.paid_actions_spent_this_turn - start_paid, 5)
                validate_loaded_game(replay)

    def test_owned_action_tile_is_already_counted_by_the_engine(self):
        game = create_headless_game(map_num=2, num_players=3, seed=124)
        game.OneActionOwner = game.players[1]
        game.current_player.forfeit_remaining_actions()
        game.advance_turn()
        self.assertIs(game.current_player, game.OneActionOwner)
        self.assertEqual(game.current_player.actions_remaining, game.current_player.actions + 1)

    def test_a_stock_fill_respects_the_paid_budget_and_one_marker(self):
        game = self.game
        actor = game.current_player
        route = game.selected_map.routes[6]
        empty = [
            (slot, post)
            for slot, (owner, post) in enumerate(game._post_catalogue)
            if owner is route and post.owner is None
        ]
        line = _stock_line(actor, game.get_legal_actions(), 6, empty)
        self.assertEqual(tuple(map(CODEC.encode, line)), (595, 18, 19, 262))
        merchant_line = _stock_line(
            actor, game.get_legal_actions(), 6, empty, claim_slot=1, need_merchant=True
        )
        self.assertIn(
            PieceShape.MERCHANT,
            [getattr(action, "shape", None) for action in merchant_line],
        )
        self.assertEqual(merchant_line[-1], RouteInteraction(6, 1))
        self.assertEqual(_prove(game, line, lambda: False).final_scores, (26, 30, 26))
        actor.bonus_markers.clear()
        self.assertFalse(_stock_line(actor, game.get_legal_actions(), 6, empty))

    def test_another_seat_can_gain_points_during_the_winning_line(self):
        game = generate_near_term_win(11, max_attempts=1).game
        self.assertEqual(game.projected_scores(), (29, 29, 26))
        result = find_tactical_finish(game, max_seconds=2)
        self.assertIsNotNone(result)
        self.assertEqual(result.winner_seat, 1)
        self.assertEqual(result.final_scores, (30, 29, 27))
        self.assertEqual(game.projected_scores(), (29, 29, 26))

    def test_stop_and_zero_budgets_return_no_verified_result(self):
        game = self.game
        self.assertIsNone(find_tactical_finish(game, should_stop=lambda: True))
        self.assertIsNone(find_tactical_finish(game, max_lines=0))
        self.assertIsNone(find_tactical_finish(game, max_seconds=0))
        game.use_mission_cards = True
        self.assertIsNone(find_tactical_finish(game))
