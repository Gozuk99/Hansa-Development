"""Prove recovery seed windows and rescue dispatch without training a model."""

from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from training.balanced_curriculum import BalancedCurriculumRunner
from training.focused_curriculum import FocusedCurriculumRunner
from training.focused_plan import (
    FOCUSED_RECOVERY_SEED_BASE,
    FOCUSED_RECOVERY_SEED_LIMIT,
    FOCUSED_SEED_WINDOW,
    focused_recovery_seed,
    focused_seed,
)


class RecoverySeedTests(TestCase):
    def test_normal_and_recovery_windows_are_distinct_across_generations(self):
        for retry_limit in (0, 1, 5):
            with self.subTest(retry_limit=retry_limit):
                group = retry_limit + 1
                normal = {
                    focused_seed(generation, retry, retry_limit)
                    for generation in (461956, 461957, 461958)
                    for retry in range(group)
                }
                recovery = {
                    focused_recovery_seed(generation, retry, retry_limit)
                    for generation in (461956, 461957, 461958)
                    for retry in range(group, 3 * group)
                }
                self.assertEqual(len(normal), 3 * group)
                self.assertEqual(len(recovery), 6 * group)
                self.assertLessEqual(max(normal) + FOCUSED_SEED_WINDOW, min(recovery))
                self.assertGreaterEqual(min(recovery), FOCUSED_RECOVERY_SEED_BASE)
                self.assertLessEqual(
                    max(recovery) + FOCUSED_SEED_WINDOW, FOCUSED_RECOVERY_SEED_LIMIT
                )
                windows = sorted(normal | recovery)
                self.assertTrue(
                    all(
                        right - left >= FOCUSED_SEED_WINDOW
                        for left, right in zip(windows, windows[1:])
                    )
                )

    def test_existing_scheduled_seed_is_preserved(self):
        self.assertEqual(focused_seed(461956, 0, 5), 27718443152080000)
        self.assertEqual(focused_seed(461957, 0, 5), 27718503152260000)

    def test_recovery_cursor_validation(self):
        for generation, retry, limit in ((1, 5, 5), (1, 18, 5), (-1, 6, 5)):
            with self.subTest(generation=generation, retry=retry, limit=limit):
                with self.assertRaises(ValueError):
                    focused_recovery_seed(generation, retry, limit)


class RecoveryDispatchTests(TestCase):
    def runner(self, runner_type):
        runner = object.__new__(runner_type)
        runner.config = SimpleNamespace(seed=124, retry_limit=5)
        runner.training_generation_number = 461957
        runner._report = Mock()
        return runner

    def test_balanced_dispatch_preserves_cell_and_changes_to_fresh_only_in_final_group(self):
        runner = self.runner(BalancedCurriculumRunner)
        self.assertEqual(runner._training_attempt_count(), 18)
        self.assertEqual(runner._training_attempt_setup_seed(1234, 5), 1234)
        directory = Path("test")
        with patch.object(runner, "_generate_state") as generate:
            for retry in range(6, 18):
                setup_seed = runner._training_attempt_setup_seed(1234 + retry, retry)
                runner._generate_recovery_state(None, 1234 + retry, directory, retry)
                if retry < 12:
                    generate.assert_called_with(None, setup_seed, directory)
                else:
                    generate.assert_called_with(None, setup_seed, directory, fresh_only=True)
        self.assertEqual(runner.training_generation_number, 461957)

    def test_focused_dispatch_reuses_current_lesson_before_fresh_rescue(self):
        runner = self.runner(FocusedCurriculumRunner)
        self.assertEqual(runner._training_attempt_count(), 18)
        directory = Path("test")
        with patch.object(runner, "_generate_focused_training_state") as generate:
            for retry in range(6, 18):
                setup_seed = runner._training_attempt_setup_seed(1234 + retry, retry)
                runner._generate_recovery_state(None, 1234 + retry, directory, retry)
                generate.assert_called_with(
                    None,
                    setup_seed,
                    directory,
                    final_retry=(retry + 1) % 6 == 0,
                    fresh_only=retry >= 12,
                )
        self.assertEqual(runner.training_generation_number, 461957)

    def test_isolated_saved_pair_plan_does_not_change(self):
        runner = self.runner(BalancedCurriculumRunner)
        runner._supports_mixed_plan = True
        self.assertEqual(runner._training_attempt_count(), 6)
