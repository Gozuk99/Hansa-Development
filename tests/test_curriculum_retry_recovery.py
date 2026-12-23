import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tests import test_curriculum_training as fixtures
from training.curriculum import CurriculumRunError, TrainingSetupIntegrityError
from training.self_play import IncompleteGameError
from training.targeted_state_generator import StateGenerationError


class RecoveringRunner(fixtures.TestRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recovery_attempts = []

    def _training_attempt_count(self):
        return super()._training_attempt_count() + 12

    def _generate_recovery_state(self, stage, seed, directory, retry_count):
        self.recovery_attempts.append((self.game_number, retry_count, seed))
        return self._generate_state(stage, seed, directory)


class RetryTrainer(fixtures.FakeTrainer):
    def __init__(self, failure_count):
        super().__init__()
        self.failure_count = failure_count
        self.failed = 0
        self.training_attempts = 0

    def collect_game(self, path, *, evaluation=False, **kwargs):
        if not evaluation:
            self.training_attempts += 1
            # First training game finishes. Then simulate the failed second game's attempts.
            if self.progress.completed_games == 1 and self.failed < self.failure_count:
                self.collect_calls += 1
                self.failed += 1
                if self.failed % 3 == 1:
                    return fixtures.deadlocked_trajectory()
                if self.failed % 3 == 2:
                    return fixtures.action_limited_trajectory()
                raise IncompleteGameError("no legal interaction")
        return super().collect_game(path, evaluation=evaluation, **kwargs)

    def update_model(self, trajectories, **kwargs):
        if any(not trajectory.completed for trajectory in trajectories):
            raise AssertionError("An unfinished game was used for learning")
        return super().update_model(trajectories, **kwargs)


class TrainingRetryRecoveryTests(unittest.TestCase):
    def runner(self, root, trainer):
        config = fixtures.CurriculumTrainingTests().config(
            training_games_per_batch=3,
            update_batch_size=2,
            retry_limit=5,
        )
        return RecoveringRunner(
            trainer,
            config,
            checkpoint_path=root / "model.pth",
            playable_model_path=root / "playable.pth",
            csv_path=root / "results.csv",
            temporary_directory=root / "states",
            failure_directory=root / "failures",
            evaluation_suite_directory=root / "evaluation",
            backup_directory=root / "backups",
        )

    @staticmethod
    def retry_groups(runner):
        paths = runner.failure_directory.glob("retry-group-*/diagnostics.json")
        return sorted(
            (json.loads(path.read_text(encoding="utf-8")) for path in paths),
            key=lambda group: group["attempts"][0]["retry_count"],
        )

    @staticmethod
    def read_rows(runner):
        with runner.csv_path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_recovery_after_six_failed_games_keeps_and_evaluates_all_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = RetryTrainer(6)
            runner = self.runner(Path(directory), trainer)
            state = runner.run()

            self.assertEqual(trainer.training_attempts, 9)
            self.assertEqual(trainer.update_calls, 3)
            self.assertEqual(runner.recovery_attempts, [(1, 6, 124 + 10_007 + 6)])
            rows = self.read_rows(runner)
            self.assertEqual([row["game#"] for row in rows], ["1", "2", "3", "4"])
            self.assertEqual([row["retry_count"] for row in rows], ["0", "6", "0", "0"])
            self.assertTrue(all(row["completion_reason"] == "normal" for row in rows))
            self.assertEqual(state["game_number"], 4)
            groups = self.retry_groups(runner)
            self.assertEqual(len(groups), 1)
            group = groups[0]
            self.assertEqual(group["failure_kind"], "training_retry_exhaustion")
            self.assertEqual(group["game_index"], 2)
            self.assertTrue(group["will_retry"])
            attempts = group["attempts"]
            self.assertEqual([attempt["retry_count"] for attempt in attempts], list(range(6)))
            self.assertEqual(
                [attempt["setup_seed"] for attempt in attempts],
                [124 + 10_007 + retry for retry in range(6)],
            )
            self.assertEqual(len({attempt["reason"] for attempt in attempts}), 3)
            self.assertTrue(state["batch_complete"])

    def test_all_recovery_attempts_fail_preserves_completed_games_only(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = RetryTrainer(18)
            runner = self.runner(Path(directory), trainer)
            with self.assertRaisesRegex(CurriculumRunError, "18 attempts"):
                runner.run()

            self.assertEqual(trainer.training_attempts, 19)
            self.assertEqual(trainer.update_calls, 1)
            self.assertEqual(
                [attempt[1] for attempt in runner.recovery_attempts], list(range(6, 18))
            )
            self.assertEqual(runner.game_number, 1)
            self.assertEqual(trainer.saved_curriculum_state["game_number"], 1)
            self.assertFalse(trainer.saved_curriculum_state["batch_complete"])
            self.assertEqual([row["game#"] for row in self.read_rows(runner)], ["1"])
            groups = self.retry_groups(runner)
            self.assertEqual([group["will_retry"] for group in groups], [True, True, False])
            self.assertEqual(
                [attempt["retry_count"] for group in groups for attempt in group["attempts"]],
                list(range(18)),
            )

    def test_failure_diagnostic_write_error_does_not_prevent_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = RetryTrainer(6)
            runner = self.runner(Path(directory), trainer)
            messages = []
            runner.progress_callback = messages.append
            with mock.patch.object(
                runner,
                "_record_training_retry_group",
                side_effect=OSError("diagnostic write failed"),
            ) as audit:
                state = runner.run()

            audit.assert_called_once()
            self.assertEqual(trainer.training_attempts, 9)
            self.assertEqual(trainer.update_calls, 3)
            self.assertTrue(state["batch_complete"])
            self.assertEqual(len(self.read_rows(runner)), 4)
            self.assertTrue(
                any(
                    "diagnostic write failed" in message and '"retry_count":5' in message
                    for message in messages
                )
            )

    def test_generation_exhaustion_reaches_recovery_with_truthful_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = fixtures.FakeTrainer()
            runner = self.runner(Path(directory), trainer)
            generate = runner._generate_state

            def fail_setup(stage, seed, directory, **kwargs):
                if runner.game_number == 1 and not runner.recovery_attempts:
                    raise StateGenerationError("synthetic setup constraint")
                return generate(stage, seed, directory, **kwargs)

            with mock.patch.object(runner, "_generate_state", side_effect=fail_setup):
                runner.run()

            self.assertEqual(trainer.update_calls, 3)
            self.assertEqual(trainer.collect_calls, 4)
            self.assertEqual(runner.recovery_attempts, [(1, 6, 124 + 10_007 + 6)])
            (group,) = self.retry_groups(runner)
            self.assertTrue(group["will_retry"])
            for attempt in group["attempts"]:
                self.assertIn("synthetic setup constraint", attempt["reason"])
                self.assertIsNone(attempt["state_seed"])
                self.assertIsNone(attempt["action_seed"])
            self.assertEqual(
                [row["retry_count"] for row in self.read_rows(runner)], ["0", "6", "0", "0"]
            )

    def test_setup_integrity_error_is_not_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = fixtures.FakeTrainer()
            runner = self.runner(Path(directory), trainer)
            with (
                mock.patch.object(
                    runner,
                    "_generate_state",
                    side_effect=TrainingSetupIntegrityError("bad generated state"),
                ) as generate,
                self.assertRaisesRegex(TrainingSetupIntegrityError, "bad generated state"),
            ):
                runner.run()
            self.assertEqual(generate.call_count, 1)
            self.assertFalse(runner.recovery_attempts)
            self.assertEqual(trainer.update_calls, 0)
            self.assertFalse(self.retry_groups(runner))

    def test_unexpected_runtime_error_is_not_retried(self):
        class BrokenTrainer(fixtures.FakeTrainer):
            def collect_game(self, *args, **kwargs):
                raise ValueError("unexpected engine invariant")

        with tempfile.TemporaryDirectory() as directory:
            trainer = BrokenTrainer()
            runner = self.runner(Path(directory), trainer)
            with self.assertRaisesRegex(ValueError, "unexpected engine invariant"):
                runner.run()

            self.assertFalse(runner.recovery_attempts)
            self.assertEqual(trainer.update_calls, 0)
            self.assertEqual(trainer.checkpoint_calls, 0)
            diagnostics = list(runner.failure_directory.glob("*/diagnostics.json"))
            self.assertEqual(len(diagnostics), 1)
            detail = json.loads(diagnostics[0].read_text(encoding="utf-8"))
            self.assertEqual(detail["exception_type"], "ValueError")
