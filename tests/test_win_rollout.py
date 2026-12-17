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
    score_outlook,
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
        self.assertEqual(snapshot.selected_map.bonus_marker_pool, sorted(initial[1]))
        self.assertEqual(
            initial,
            (
                game.rng.getstate(),
                tuple(game.selected_map.bonus_marker_pool),
                legal_action_indices(game),
            ),
        )

    def test_public_points_fall_back_without_reading_private_missions(self):
        game = GameConfiguration(seed=42, use_mission_cards=True).create_game()
        for player, score in zip(game.players, (10, 5, 5), strict=True):
            player.score = score
        worker = LiveRollouts()
        self.addCleanup(worker.close)
        with patch.object(game, "get_mission_card_points", side_effect=AssertionError):
            status, result = worker.poll(game)
        self.assertEqual(status, "ready")
        self.assertEqual(result.shares, (0.5, 0.25, 0.25))
        self.assertIsNone(result.finish)

    def test_all_zero_scores_give_each_player_an_even_share(self):
        game = create_headless_game(1, 3, 124)
        self.assertEqual(score_outlook(game, 0).shares, (1 / 3,) * 3)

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

    def test_score_outlook_uses_full_scores_not_just_prestige(self):
        game = create_headless_game(1, 3, 227)
        rng = Random(227)
        for _ in range(208):
            game.apply_action(select_progress_action(game, legal_action_indices(game), rng))
        self.assertEqual(tuple(p.score for p in game.players), (0, 0, 0))
        scores = game.projected_scores()
        self.assertEqual(scores, (6, 9, 3))
        self.assertEqual(score_outlook(game, 0).shares, (1 / 3, 1 / 2, 1 / 6))

    def test_a_verified_finish_overrides_score_outlook(self):
        game = generate_near_term_win(14_000_042, max_attempts=2).game
        snapshot = snapshot_for_rollout(game)
        with patch("game.win_rollout.score_outlook") as estimate:
            result = analyze_position(snapshot, 5, stop=Event())
        estimate.assert_not_called()
        self.assertEqual(result.revision, 5)
        self.assertEqual(result.finish.winner_seat, 2)
        self.assertEqual(result.finish.final_scores, (26, 30, 26))
        self.assertEqual(game.projected_scores(), (26, 29, 26))
        self.assertFalse(game.game_end)
