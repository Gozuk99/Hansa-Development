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
            for key in ("temporary_directory", "backup_directory", "evaluation_record_directory"):
                self.assertNotEqual(first[key], second[key])
                self.assertTrue(first[key].is_relative_to(root))
                self.assertTrue(second[key].is_relative_to(root))
        self.assertNotEqual(runner.return_value.shadow_filter_csv_path, root / "filter_shadow.csv")

    def test_omitted_custom_outputs_are_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "experiment.pth"
            champion = Path(directory) / "hansa_nn_model.pth"
            champion.write_bytes(b"immutable seed")
            with (
                patch.object(cli, "DEFAULT_PLAYABLE_MODEL", champion),
                patch.object(cli, "SelfPlayTrainer"),
                patch.object(cli, "HansaNN") as model,
                patch.object(cli, "BalancedCurriculumRunner") as runner,
                patch("builtins.print"),
            ):
                runner.return_value.stopped_after_evaluation = False
                self.assertEqual(cli.main(["--checkpoint", str(checkpoint)]), 0)
            model.assert_called_once_with(model_file=champion)
            self.assertEqual(champion.read_bytes(), b"immutable seed")
            paths = runner.call_args.kwargs
            run = checkpoint.with_name("experiment.pth.run")
            self.assertEqual(paths["csv_path"], run / "results.csv")
            self.assertEqual(paths["playable_model_path"], run / "hansa_nn_model.pth")
            self.assertEqual(paths["evaluation_record_directory"], run / "evaluation_records")
            self.assertEqual(runner.return_value.shadow_filter_csv_path, run / "filter_shadow.csv")

    def test_output_collision_and_aliases_are_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "experiment.pth"
            champion = root / "deployed.pth"
            history = root / "history.csv"
            alias = root / "alias.pth"
            alias.symlink_to(champion)
            for flags in (
                ["--playable-model", str(alias)],
                ["--csv", str(history)],
                ["--csv", str(checkpoint)],
                ["--csv", str(root / "candidate"), "--playable-model", str(root / "candidate")],
            ):
                with (
                    self.subTest(flags=flags),
                    patch.object(cli, "DEFAULT_PLAYABLE_MODEL", champion),
                    patch.object(cli, "DEFAULT_CSV", history),
                    patch.object(cli, "SelfPlayTrainer") as trainer,
                    patch.object(cli, "HansaNN"),
                    patch.object(cli, "BalancedCurriculumRunner"),
                    self.assertRaisesRegex(SystemExit, "distinct|protected"),
                ):
                    cli.main(["--checkpoint", str(checkpoint), *flags])
                trainer.assert_not_called()

    def test_hard_link_to_protected_history_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "existing.pth"
            checkpoint.touch()
            history = root / "history.csv"
            existing = b"game#,batch#,run\n1,1,training_fresh\n"
            history.write_bytes(existing)
            alias = root / "candidate.csv"
            try:
                alias.hardlink_to(history)
            except OSError as error:
                self.skipTest(f"Hard links are unavailable: {error}")

            with (
                patch.object(cli, "DEFAULT_CSV", history),
                patch.object(cli, "SelfPlayTrainer") as trainer,
                patch.object(cli, "BalancedCurriculumRunner") as runner,
                self.assertRaisesRegex(SystemExit, "protected default training output"),
            ):
                cli.main(["--checkpoint", str(checkpoint), "--csv", str(alias)])
            trainer.from_checkpoint.assert_not_called()
            runner.assert_not_called()
            self.assertEqual(history.read_bytes(), existing)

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
            self.assertEqual(
                runner.call_args.kwargs["playable_model_path"], cli.DEFAULT_PLAYABLE_MODEL
            )
            self.assertEqual(
                runner.call_args.kwargs["evaluation_record_directory"], root / "evaluation_records"
            )
