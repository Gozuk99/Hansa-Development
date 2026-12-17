"""CLI resume and file isolation checks without running training."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import run_curriculum_training as cli


class CurriculumCLIPathTests(unittest.TestCase):
    def test_missing_checkpoint_refuses_to_replace_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv = root / "results.csv"
            history = "game#,batch#\n12,1\n"
            csv.write_text(history, encoding="utf-8")
            with (
                patch.object(cli, "DEFAULT_DIRECTORY", root / "default"),
                patch.object(cli, "SelfPlayTrainer") as trainer,
                patch.object(cli, "HansaNN") as model,
                patch.object(cli, "BalancedCurriculumRunner") as runner,
                patch("builtins.print"),
                self.assertRaisesRegex(SystemExit, "checkpoint.*results"),
            ):
                cli.main(["--checkpoint", str(root / "missing.pth"), "--csv", str(csv)])
            trainer.assert_not_called()
            model.assert_not_called()
            runner.assert_not_called()
            self.assertEqual(csv.read_text(encoding="utf-8"), history)

    def test_custom_checkpoints_do_not_share_scratch_or_backup_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            default = root / "default"
            active = default / "states" / "active"
            active.parent.mkdir(parents=True)
            active.write_text("another active run", encoding="utf-8")
            with (
                patch.object(cli, "DEFAULT_DIRECTORY", default),
                patch.object(cli, "DEFAULT_CHECKPOINT", default / "training_checkpoint.pth"),
                patch.object(cli, "SelfPlayTrainer") as trainer,
                patch.object(cli, "HansaNN"),
                patch.object(cli, "BalancedCurriculumRunner") as runner,
                patch("builtins.print"),
            ):
                runner.return_value.stopped_after_evaluation = False
                for name in ("one", "two"):
                    self.assertEqual(
                        cli.main(
                            [
                                "--checkpoint",
                                str(root / f"{name}.pth"),
                                "--csv",
                                str(root / f"{name}.csv"),
                                "--playable-model",
                                str(root / f"{name}-model.pth"),
                            ]
                        ),
                        0,
                    )
            self.assertTrue(active.is_file())
            trainer.from_checkpoint.assert_not_called()
            self.assertEqual(trainer.call_count, 2)
            first, second = (call.kwargs for call in runner.call_args_list)
            for key in ("temporary_directory", "backup_directory"):
                self.assertNotEqual(first[key], second[key])
                self.assertTrue(first[key].is_relative_to(root))
                self.assertTrue(second[key].is_relative_to(root))

    def test_existing_checkpoint_resumes_with_existing_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "training_checkpoint.pth"
            checkpoint.touch()
            csv = root / "results.csv"
            csv.write_text("game#,batch#\n12,1\n", encoding="utf-8")
            with (
                patch.object(cli, "DEFAULT_DIRECTORY", root),
                patch.object(cli, "DEFAULT_CHECKPOINT", checkpoint),
                patch.object(cli, "SelfPlayTrainer") as trainer,
                patch.object(cli, "HansaNN") as model,
                patch.object(cli, "BalancedCurriculumRunner") as runner,
                patch("builtins.print"),
            ):
                trainer.from_checkpoint.return_value.config = cli.TrainingConfig()
                runner.return_value.stopped_after_evaluation = False
                self.assertEqual(cli.main(["--csv", str(csv)]), 0)
            trainer.from_checkpoint.assert_called_once_with(checkpoint)
            trainer.assert_not_called()
            model.assert_not_called()
            self.assertEqual(runner.call_args.kwargs["temporary_directory"], root / "states")
            self.assertEqual(runner.call_args.kwargs["backup_directory"], root.parent / "backups")
