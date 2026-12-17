from concurrent.futures import Future
from random import Random
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from game.game_config import GameConfiguration
from game.game_runner import create_headless_game, legal_action_indices, select_progress_action
from game.win_rollout import (
    LiveRollouts,
    RolloutResult,
    analyze_position,
    run_rollouts,
    snapshot_for_rollout,
)
from training.near_term_win import generate_near_term_win


class WinRolloutTests(TestCase):
    def test_declines_variants_and_keeps_live_state_and_draw_order(self):
        for kwargs in ({"use_mission_cards": True}, {"use_promo_markers": True}):
            self.assertIsNone(
                snapshot_for_rollout(GameConfiguration(seed=42, **kwargs).create_game())
            )

        game = create_headless_game(1, 3, 124)
        initial = (
            game.rng.getstate(),
            tuple(game.selected_map.bonus_marker_pool),
            legal_action_indices(game),
        )
        game.ai_model = object()
        snapshot = snapshot_for_rollout(game)
        self.assertIsNone(snapshot.ai_model)
        first = run_rollouts(snapshot, 3, seed=19, trials=3)
        self.assertIsNotNone(first.shares)
        self.assertAlmostEqual(sum(first.shares), 1)
        self.assertEqual(
            initial,
            (
                game.rng.getstate(),
                tuple(game.selected_map.bonus_marker_pool),
                legal_action_indices(game),
            ),
        )
        game.selected_map.bonus_marker_pool.reverse()
        second = run_rollouts(snapshot_for_rollout(game), 3, seed=19, trials=3)
        self.assertEqual(first, second)

    def test_supported_standard_maps_return_a_win_share(self):
        for map_number in (1, 2, 3):
            with self.subTest(map_number=map_number):
                game = create_headless_game(map_number, 3, 124)
                result = run_rollouts(snapshot_for_rollout(game), 0, trials=2)
                self.assertEqual(result.completed, 2)
                self.assertAlmostEqual(sum(result.shares), 1.0)

    def test_tie_credit_and_reject_stale_and_incomplete_result(self):
        with patch("game.win_rollout.winner_orders", side_effect=[(1, 2), (1,), (3,)]):
            result = run_rollouts(
                snapshot_for_rollout(create_headless_game(1, 3, 124)), 9, trials=3
            )
        self.assertIsNone(result.shares_for(10))
        self.assertEqual(result.shares_for(9), (0.5, 1 / 6, 1 / 3))
        with patch("game.win_rollout.winner_orders", side_effect=[(1,), ()]):
            partial = run_rollouts(
                snapshot_for_rollout(create_headless_game(1, 3, 124)), 9, trials=2
            )
        self.assertEqual(partial.completed, 1)
        self.assertIsNone(partial.shares_for(9))

    def test_only_current_revision_is_displayed(self):
        game = create_headless_game(1, 3, 124)
        worker = LiveRollouts()
        self.addCleanup(worker.close)
        stale, current = Future(), Future()
        executor = Mock()
        executor.submit.side_effect = [stale, current]
        worker.executor.shutdown()
        worker.executor = executor
        with patch("game.win_rollout.monotonic", side_effect=[0, 1, 2]):
            self.assertEqual(worker.poll(game), ("running", None))
            captured_snapshot = executor.submit.call_args.args[1]
            self.assertIsNot(captured_snapshot, game)
            worker.changed()
            self.assertIsNone(worker.result)
            stale.set_result(RolloutResult(0, 8, 8, (0.5, 0.25, 0.25)))
            self.assertEqual(worker.poll(game), ("running", None))
        expected = RolloutResult(1, 8, 8, (0.25, 0.5, 0.25))
        current.set_result(expected)
        self.assertEqual(worker.poll(game), ("ready", expected))

    def test_near_end_uses_full_scores_and_future_legal_moves(self):
        game = create_headless_game(1, 3, 227)
        rng = Random(227)
        for _ in range(208):
            game.apply_action(select_progress_action(game, legal_action_indices(game), rng))
        self.assertEqual(tuple(p.score for p in game.players), (0, 0, 0))
        scores = game.projected_scores()
        self.assertEqual(scores, (6, 9, 3))
        first = run_rollouts(snapshot_for_rollout(game), 0).shares
        self.assertEqual(first, (0.4375, 0.5625, 0.0))

        for _ in range(4):
            game.apply_action(select_progress_action(game, legal_action_indices(game), rng))
        self.assertEqual(game.projected_scores(), (6, 9, 3))
        self.assertEqual(
            run_rollouts(snapshot_for_rollout(game), 1).shares, (0.6875, 0.1875, 0.125)
        )

    def test_a_verified_finish_overrides_the_rule_simulations(self):
        game = generate_near_term_win(14_000_042, max_attempts=2).game
        snapshot = snapshot_for_rollout(game)
        with patch("game.win_rollout.run_rollouts") as estimate:
            result = analyze_position(snapshot, 5, stop=Event())
        estimate.assert_not_called()
        self.assertEqual(result.revision, 5)
        self.assertEqual(result.finish.winner_seat, 2)
        self.assertEqual(result.finish.final_scores, (26, 30, 26))
        self.assertEqual(game.projected_scores(), (26, 29, 26))
        self.assertFalse(game.game_end)
