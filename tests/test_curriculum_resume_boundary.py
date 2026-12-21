import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch

from ai.observation_schema import (
    LEGACY_OBSERVATION_SCHEMA_V5_FINGERPRINT,
    LEGACY_OBSERVATION_SIZE_V5,
    OBSERVATION_SIZE,
    observation_schema_metadata,
)
from tests import test_curriculum_training as fixtures
from training.balanced_curriculum import BalancedCurriculumRunner
from training.curriculum import _pointless_move_attribution_lines, verify_completed_backup
from training.self_play import _file_sha256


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

    def legacy_run(self, root):
        trainer = fixtures.FakeTrainer()
        runner = self.runner(root, trainer)
        state = runner.run()
        legacy = {
            key: value
            for key, value in state.items()
            if key not in ("batch_complete", "results_sha256")
        }
        trainer.save_checkpoint(runner.checkpoint_path, (), curriculum_state=legacy)
        shutil.rmtree(runner.backup_directory)
        runner = self.runner(root, trainer)
        originals = {
            "training_checkpoint.pth": runner.checkpoint_path,
            "hansa_nn_model.pth": runner.playable_model_path,
            "results.csv": runner.csv_path,
        }
        return runner, originals

    def test_interrupted_first_upgraded_batch_preserves_legacy_files(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, originals = self.legacy_run(Path(directory))
            before = {name: path.read_bytes() for name, path in originals.items()}
            with mock.patch.object(runner, "_collect_evaluation", side_effect=OSError("stopped")):
                with self.assertRaisesRegex(OSError, "stopped"):
                    runner.run()
            self.assertFalse(runner.trainer.curriculum_state["batch_complete"])
            backup = runner.backup_directory / "legacy_batch_0001"
            self.assertEqual({name: (backup / name).read_bytes() for name in before}, before)
            self.assertFalse((backup / "metadata.json").exists())

    def test_failed_legacy_copy_stops_before_any_active_write(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, originals = self.legacy_run(Path(directory))
            before = {name: path.read_bytes() for name, path in originals.items()}
            with mock.patch("training.curriculum.shutil.copy2", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    runner.run()
            self.assertEqual({name: path.read_bytes() for name, path in originals.items()}, before)
            self.assertEqual(list(runner.backup_directory.iterdir()), [])

    def test_legacy_checkpoint_is_preserved_when_starting_a_new_results_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner, originals = self.legacy_run(root)
            checkpoint = originals["training_checkpoint.pth"].read_bytes()
            originals["hansa_nn_model.pth"].unlink()
            originals["results.csv"].unlink()

            runner = self.runner(root, runner.trainer)
            runner.run()

            backup = runner.backup_directory / "legacy_batch_0001"
            self.assertEqual((backup / "training_checkpoint.pth").read_bytes(), checkpoint)
            self.assertFalse((backup / "results.csv").exists())
            self.assertTrue(runner.csv_path.is_file())

    def test_existing_different_legacy_backup_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, originals = self.legacy_run(Path(directory))
            before = {name: path.read_bytes() for name, path in originals.items()}
            backup = runner.backup_directory / "legacy_batch_0001"
            backup.mkdir(parents=True)
            existing = backup / "training_checkpoint.pth"
            existing.write_bytes(b"existing backup")
            with self.assertRaisesRegex(ValueError, "Existing legacy backup differs"):
                runner.run()
            self.assertEqual(existing.read_bytes(), b"existing backup")
            self.assertEqual({name: path.read_bytes() for name, path in originals.items()}, before)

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

    def test_new_completed_backup_requires_playable_file_but_reuse_does_not(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory), fixtures.FakeTrainer())
            runner.run()
            backup = runner.backup_directory / "batch_0001"
            manifest = verify_completed_backup(backup)
            playable = runner.playable_model_path
            playable_bytes = playable.read_bytes()
            checkpoint_before = runner.checkpoint_path.read_bytes()
            csv_before = runner.csv_path.read_bytes()
            playable.unlink()

            # An existing verified backup can still be reused unchanged.
            self.assertEqual(runner._create_rolling_backup(completed_batch=True), backup)
            self.assertEqual(verify_completed_backup(backup), manifest)
            self.assertFalse(playable.exists())

            # A separate migration/recovery run needs all three files to publish a backup.
            shutil.rmtree(runner.backup_directory)
            with (
                mock.patch("training.curriculum.shutil.copy2") as copying,
                mock.patch("training.curriculum.tempfile.mkdtemp") as temporary,
                self.assertRaisesRegex(ValueError, "same completed backup") as failure,
            ):
                runner._create_rolling_backup(completed_batch=True)
            self.assertIn(str(playable), str(failure.exception))
            self.assertIn("--playable-model", str(failure.exception))
            copying.assert_not_called()
            temporary.assert_not_called()
            self.assertFalse(runner.backup_directory.exists())
            self.assertFalse(playable.exists())
            self.assertEqual(runner.checkpoint_path.read_bytes(), checkpoint_before)
            self.assertEqual(runner.csv_path.read_bytes(), csv_before)

            playable.write_bytes(playable_bytes)
            self.assertEqual(runner._create_rolling_backup(completed_batch=True), backup)
            self.assertEqual(
                verify_completed_backup(backup)["model_sha256"], manifest["model_sha256"]
            )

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
            older = runner.backup_directory / "batch_0001"
            newest = runner.backup_directory / "batch_0002"
            metadata = verify_completed_backup(newest)
            # A relocated backup is still valid when explicitly verified, but its
            # directory number must not make an older batch look newer in a recovery hint.
            renamed = runner.backup_directory / "batch_9999"
            shutil.copytree(older, renamed)
            self.assertEqual(verify_completed_backup(renamed)["batch_number"], 1)
            self.assertEqual(
                runner._recovery_hint(trainer.curriculum_state),
                f". Verified recovery pair: {newest}",
            )
            with mock.patch(
                "training.curriculum.verify_completed_backup",
                side_effect=[
                    {"configuration_signature": metadata["configuration_signature"]},
                    metadata,
                ],
            ):
                self.assertEqual(
                    runner._recovery_hint(trainer.curriculum_state),
                    f". Verified recovery pair: {newest}",
                )
            for filename in ("training_checkpoint.pth", "hansa_nn_model.pth", "results.csv"):
                with self.subTest(filename=filename):
                    artifact = newest / filename
                    original = artifact.read_bytes()
                    artifact.write_bytes(b"interrupted test copy")
                    with self.assertRaisesRegex(ValueError, f"integrity verification: {filename}"):
                        verify_completed_backup(newest)
                    artifact.write_bytes(original)

            # A valid older CSV with its own checksum still doesn't belong to batch 2.
            older_metadata = verify_completed_backup(older)
            shutil.copyfile(older / "results.csv", newest / "results.csv")
            metadata["results_sha256"] = older_metadata["results_sha256"]
            (newest / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mismatched checkpoint and results CSV"):
                verify_completed_backup(newest)

            runner.csv_path.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "results CSV do not match.*Verified recovery pair: .*batch_0001"
            ):
                self.runner(root, trainer)

    def test_completed_backup_checks_playable_weights_even_if_file_hashes_match(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory), fixtures.FakeTrainer())
            runner.run()
            backup = runner.backup_directory / "batch_0001"
            metadata = verify_completed_backup(backup)
            model_path = backup / "hansa_nn_model.pth"
            model = torch.load(model_path, weights_only=True)
            original_weights = model["state_dict"]
            for weights in ({"test_weight": torch.tensor([9.0])}, {}, None):
                with self.subTest(weights=weights):
                    model["state_dict"] = weights
                    torch.save(model, model_path)
                    metadata["model_sha256"] = _file_sha256(model_path)
                    (backup / "metadata.json").write_text(json.dumps(metadata))
                    with self.assertRaisesRegex(ValueError, "playable model weights"):
                        verify_completed_backup(backup)
            model["state_dict"] = original_weights
            torch.save(model, model_path)
            metadata["model_sha256"] = _file_sha256(model_path)
            (backup / "metadata.json").write_text(json.dumps(metadata))
            verify_completed_backup(backup)

    def test_completed_backup_accepts_only_exact_zero_expansion_of_legacy_playable(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory), fixtures.FakeTrainer())
            runner.run()
            backup = runner.backup_directory / "batch_0001"
            metadata = verify_completed_backup(backup)
            checkpoint_path = backup / "training_checkpoint.pth"
            model_path = backup / "hansa_nn_model.pth"
            checkpoint = torch.load(checkpoint_path, weights_only=True)
            model = torch.load(model_path, weights_only=True)
            old = torch.arange(LEGACY_OBSERVATION_SIZE_V5, dtype=torch.float32).reshape(1, -1)
            expanded = torch.zeros((1, OBSERVATION_SIZE))
            expanded[:, :LEGACY_OBSERVATION_SIZE_V5] = old
            checkpoint["state_dict"] = {
                "layer1.weight": expanded,
                "test_weight": torch.tensor([1.0]),
            }
            checkpoint.update(observation_schema_metadata())
            model["state_dict"] = {"layer1.weight": old, "test_weight": torch.tensor([1.0])}
            model.update(
                observation_schema_version=5,
                observation_size=LEGACY_OBSERVATION_SIZE_V5,
                observation_schema_fingerprint=LEGACY_OBSERVATION_SCHEMA_V5_FINGERPRINT,
            )
            torch.save(model, model_path)
            metadata["model_sha256"] = _file_sha256(model_path)

            def save_checkpoint():
                torch.save(checkpoint, checkpoint_path)
                metadata["training_checkpoint_sha256"] = _file_sha256(checkpoint_path)
                (backup / "metadata.json").write_text(json.dumps(metadata))

            save_checkpoint()
            verify_completed_backup(backup)
            for position in (0, LEGACY_OBSERVATION_SIZE_V5):
                with self.subTest(position=position):
                    expanded[0, position] += 1
                    save_checkpoint()
                    with self.assertRaisesRegex(ValueError, "playable model weights"):
                        verify_completed_backup(backup)
                    expanded[0, position] -= 1
            checkpoint["state_dict"]["test_weight"][0] = 2
            save_checkpoint()
            with self.assertRaisesRegex(ValueError, "playable model weights"):
                verify_completed_backup(backup)

    def test_timeout_is_not_double_counted_for_promotion(self):
        class OneTimeoutTrainer(fixtures.FakeTrainer):
            def collect_game(self, path, *, evaluation=False, **options):
                if not evaluation and not self.collect_calls:
                    self.collect_calls += 1
                    return fixtures.action_limited_trajectory()
                return super().collect_game(path, evaluation=evaluation, **options)

        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory), OneTimeoutTrainer(), training_games_per_batch=18)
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
