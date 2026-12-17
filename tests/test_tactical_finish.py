import unittest
from copy import deepcopy

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_runner import create_headless_game
from game.structured_actions import BonusMarkerInteraction, IncomeInteraction
from game.tactical_finish import _prove, _stock_line, find_tactical_finish
from map_data.map_attributes import BonusMarker
from training.near_term_win import generate_near_term_win


class TacticalFinishTests(unittest.TestCase):
    def setUp(self):
        self.fixture = generate_near_term_win(14_000_042, max_attempts=2)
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
