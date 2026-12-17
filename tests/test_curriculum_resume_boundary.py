import copy
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch

from tests import test_curriculum_training as fixtures
from training.balanced_curriculum import BalancedCurriculumRunner
from training.curriculum import _pointless_move_attribution_lines, verify_completed_backup


class CurriculumResumeBoundaryTests(unittest.TestCase):
    def runner(self, root, trainer=None, **options):
        return fixtures.CurriculumTrainingTests().runner(root, trainer, **options)

    def test_retry_checkpoint_is_rejected_after_an_optimizer_update(self):
        class InterruptedTrainer(fixtures.FakeTrainer):
            def collect_game(self, path, **options):
                trajectory = super().collect_game(path, **options)
                trajectory.completion_reason = "no_replacement_route"
                return trajectory

            def save_checkpoint(self, path, states, **options):
                super().save_checkpoint(path, states, **options)
                raise RuntimeError("Interrupted after checkpoint")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = InterruptedTrainer()
            runner = self.runner(root, trainer, update_batch_size=1)
            # Avoid the unrelated failure-bundle machinery during this synthetic interruption.
            with mock.patch.object(runner, "_save_failure"):
                with self.assertRaisesRegex(RuntimeError, "Interrupted"):
                    runner.run()

            self.assertEqual(trainer.update_calls, 1)
            self.assertFalse(trainer.curriculum_state["batch_complete"])
            with self.assertRaisesRegex(ValueError, "unfinished curriculum batch"):
                self.runner(root, trainer, update_batch_size=1)

    def test_completed_checkpoint_and_matching_legacy_result_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = fixtures.FakeTrainer()
            runner = self.runner(root, trainer)
            state = runner.run()
            self.assertTrue(state["batch_complete"])
            self.assertEqual(self.runner(root, trainer).batch_number, state["batch_number"])

            trainer.curriculum_state = copy.deepcopy(state)
            del trainer.curriculum_state["batch_complete"]
            del trainer.curriculum_state["results_sha256"]
            self.assertEqual(self.runner(root, trainer).batch_number, state["batch_number"])

            with (root / "results.csv").open("a", encoding="utf-8") as output:
                output.write("99,99,training_early,\n")
            with self.assertRaisesRegex(ValueError, "no evaluation in the latest results batch"):
                self.runner(root, trainer)

    def test_balanced_runner_saves_partial_and_final_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = fixtures.FakeTrainer()
            runner = BalancedCurriculumRunner(
                trainer,
                fixtures.CurriculumTrainingTests().config(update_batch_size=1),
                checkpoint_path=root / "model.pth",
                playable_model_path=root / "playable.pth",
                csv_path=root / "results.csv",
                temporary_directory=root / "states",
                failure_directory=root / "failures",
                evaluation_suite_directory=root / "evaluation",
                backup_directory=root / "backups",
            )

            def generate(_stage, seed, _directory, *, map_num=None, player_count=None):
                if map_num is None:
                    runner.training_generation_number += 1
                return fixtures.StateDescriptor(
                    fixtures.VALIDATION_STATE, None, map_num or 2, player_count or 5, seed
                )

            with (
                mock.patch.object(runner, "_generate_state", side_effect=generate),
                mock.patch.object(
                    trainer, "save_checkpoint", wraps=trainer.save_checkpoint
                ) as save,
            ):
                runner.run()

            states = [call.kwargs["curriculum_state"] for call in save.call_args_list]
            self.assertEqual([state["batch_complete"] for state in states], [False, True])
            self.assertEqual([state["training_generation_number"] for state in states], [1, 1])

    def test_interrupted_active_save_can_restore_the_complete_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = fixtures.FakeTrainer()
            runner = self.runner(root, trainer)
            completed = runner.run()
            backup = runner.backup_directory / "batch_0001"
            manifest = verify_completed_backup(backup)
            with mock.patch.object(runner, "_collect_evaluation", side_effect=OSError("stopped")):
                with self.assertRaisesRegex(OSError, "stopped"):
                    runner.run()

            self.assertFalse(trainer.curriculum_state["batch_complete"])
            with self.assertRaisesRegex(ValueError, "Verified recovery pair: .*batch_0001"):
                self.runner(root, trainer)
            self.assertEqual(verify_completed_backup(backup), manifest)

            recovery = root / "recovery"
            recovery.mkdir()
            for source, target in (
                ("training_checkpoint.pth", "model.pth"),
                ("hansa_nn_model.pth", "playable.pth"),
                ("results.csv", "results.csv"),
            ):
                shutil.copyfile(backup / source, recovery / target)
            recovered = fixtures.FakeTrainer()
            recovered.curriculum_state = torch.load(recovery / "model.pth", weights_only=True)[
                "curriculum_state"
            ]
            resume = self.runner(recovery, recovered)
            self.assertEqual(resume.batch_number, completed["batch_number"])
            self.assertEqual(resume.report_batch_number, 1)
            self.assertEqual(resume.run()["batch_number"], 2)

    def test_failed_backup_write_keeps_older_pair_and_republishes_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = fixtures.FakeTrainer()
            runner = self.runner(root, trainer)
            runner.run()
            original_copy = shutil.copy2

            def fail_results_copy(source, destination):
                if Path(destination).name == "results.csv":
                    raise OSError("interrupted backup copy")
                return original_copy(source, destination)

            with mock.patch("training.curriculum.shutil.copy2", side_effect=fail_results_copy):
                with self.assertRaisesRegex(OSError, "interrupted backup copy"):
                    runner.run()
            verify_completed_backup(runner.backup_directory / "batch_0001")
            self.assertFalse((runner.backup_directory / "batch_0002").exists())

            self.runner(root, trainer).run()
            names = sorted(path.name for path in runner.backup_directory.glob("batch_*"))
            self.assertEqual(names, ["batch_0002", "batch_0003"])
            for name in names:
                verify_completed_backup(runner.backup_directory / name)

    def test_completed_checkpoint_rejects_nonmatching_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = fixtures.FakeTrainer()
            runner = self.runner(root, trainer)
            runner.run()
            runner.run()
            newest = runner.backup_directory / "batch_0002"
            (newest / "results.csv").write_text("changed backup", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integrity verification: results.csv"):
                verify_completed_backup(newest)

            runner.csv_path.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "results CSV do not match.*Verified recovery pair: .*batch_0001"
            ):
                self.runner(root, trainer)

    def test_timeout_is_not_double_counted_for_promotion(self):
        class OneTimeoutTrainer(fixtures.FakeTrainer):
            def collect_game(self, path, *, evaluation=False, **options):
                if not evaluation and not self.collect_calls:
                    self.collect_calls += 1
                    return fixtures.action_limited_trajectory()
                return super().collect_game(path, evaluation=evaluation, **options)

        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory), OneTimeoutTrainer(), training_games_per_batch=19)
            with mock.patch.object(runner, "_should_promote", wraps=runner._should_promote) as gate:
                runner.run()

            (training_rows, _evaluation, _trajectories, unfinished, _other), _ = gate.call_args
            self.assertEqual(len(training_rows), 18)
            self.assertEqual(unfinished, 1)
            self.assertFalse(gate(*gate.call_args.args))

    def test_training_audit_keeps_summary_not_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory))
            with mock.patch(
                "training.curriculum._pointless_move_attribution_lines",
                wraps=_pointless_move_attribution_lines,
            ) as summary:
                runner.run()

            (records,), _ = summary.call_args
            self.assertTrue(records)
            self.assertFalse(any(hasattr(record, "decisions") for _, record in records))
