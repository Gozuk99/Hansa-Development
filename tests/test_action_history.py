from dataclasses import replace
import random
from pathlib import Path
import tempfile
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_history import GameHistory
from game.game_actions import InvalidActionError
from game.game_runner import create_headless_game, legal_action_indices, select_progress_action
from game.persistence import load_game, save_game


class ActionHistoryTests(unittest.TestCase):
    def assert_same_position(self, actual, expected):
        self.assertEqual(actual.turn_number, expected.turn_number)
        self.assertEqual(actual.current_player_index, expected.current_player_index)
        self.assertEqual(actual.active_player, expected.active_player)
        self.assertEqual(actual.turn_phase, expected.turn_phase)
        self.assertEqual(actual.rng.getstate(), expected.rng.getstate())
        self.assertEqual(legal_action_indices(actual), legal_action_indices(expected))
        for restored, original in zip(actual.players, expected.players, strict=True):
            self.assertEqual(restored.score, original.score)
            self.assertEqual(restored.actions_remaining, original.actions_remaining)
            self.assertEqual(restored.general_stock_squares, original.general_stock_squares)
            self.assertEqual(restored.personal_supply_squares, original.personal_supply_squares)
        for restored, original in zip(
            actual.selected_map.routes, expected.selected_map.routes, strict=True
        ):
            for actual_post, expected_post in zip(restored.posts, original.posts, strict=True):
                self.assertEqual(
                    actual_post.owner.order if actual_post.owner else None,
                    expected_post.owner.order if expected_post.owner else None,
                )
                self.assertEqual(actual_post.owner_piece_shape, expected_post.owner_piece_shape)

    def test_records_only_accepted_human_and_ai_decisions(self):
        game = create_headless_game(1, 3, seed=124)
        history = GameHistory.start(game)
        legal = legal_action_indices(game)
        rejected = next(i for i in range(768) if i not in legal)
        with self.assertRaises(InvalidActionError):
            game.apply_action(rejected)
        self.assertEqual(history.decisions, [])
        game.apply_action(legal[0])
        legal = legal_action_indices(game)
        game._apply_prevalidated_ai_action(legal[0], game.ai_action_mask())
        self.assertEqual(len(history.decisions), 2)
        self.assertEqual(history.decisions[-1].action_index, legal[0])
        self.assert_same_position(history.restore(2), game)

    def test_replay_rejects_a_legal_decision_with_the_wrong_context(self):
        game = create_headless_game(1, 3, seed=124)
        history = GameHistory.start(game)
        action = legal_action_indices(game)[0]
        game.apply_action(action)
        decision = history.decisions[0]

        for change in (
            {"turn": decision.turn + 1},
            {"turn_owner_seat": 2},
            {"acting_seat": 2},
            {"phase": "game_over"},
        ):
            with self.subTest(change=change):
                history.decisions[0] = replace(decision, **change)
                with self.assertRaisesRegex(ValueError, "decision 1"):
                    history.restore(1)

    def test_snapshot_boundary_uses_completed_turns_and_replays_tail(self):
        game = create_headless_game(1, 3, seed=124)
        history = GameHistory.start(game)
        rng = random.Random(124)
        while game.turn_number < 17 and not game.game_end:
            legal = legal_action_indices(game)
            index = select_progress_action(game, legal, rng)
            game.apply_structured_action(DEFAULT_ACTION_CODEC.decode(index))
        self.assertEqual(game.turn_number, 17)
        first, second = history.snapshots
        self.assertEqual((first.completed_turns, first.decision_count), (0, 0))
        self.assertEqual(second.completed_turns, 15)
        self.assertGreater(second.decision_count, 15)
        self.assertEqual(history.restore(second.decision_count).turn_number, 16)
        self.assert_same_position(history.restore(len(history.decisions)), game)
        with self.assertRaises(ValueError):
            history.restore(len(history.decisions) + 1)

    def test_recorded_terminal_result_and_snapshot_integrity(self):
        game = create_headless_game(1, 3, seed=124)
        history = GameHistory.start(game)
        rng = random.Random(124)
        for _ in range(1_000):
            if game.game_end:
                break
            legal = legal_action_indices(game)
            game.apply_ai_action(select_progress_action(game, legal, rng))
        self.assertTrue(game.game_end)
        count = len(history.decisions)
        self.assertEqual(history.snapshots[-1].decision_count, count)
        final = history.restore(count)
        self.assertTrue(final.game_end)
        self.assertEqual(
            [player.final_score for player in final.players],
            [player.final_score for player in game.players],
        )
        self.assertEqual(
            [p.order for p in final.end_the_game()], [p.order for p in game.end_the_game()]
        )
        history.snapshots[-1] = replace(history.snapshots[-1], checksum="invalid")
        with self.assertRaisesRegex(ValueError, "checksum"):
            history.restore(count)

    def test_exact_save_does_not_include_the_history_or_attach_it_on_load(self):
        game = create_headless_game(1, 3, seed=124)
        history = GameHistory.start(game)
        game.apply_action(legal_action_indices(game)[0])
        with tempfile.TemporaryDirectory() as directory:
            loaded = load_game(save_game(game, Path(directory) / "position.hansa"))
        self.assert_same_position(loaded, game)
        loaded.apply_action(legal_action_indices(loaded)[0])
        self.assertEqual(len(history.decisions), 1)
        self.assertEqual(GameHistory.start(loaded).decisions, [])
