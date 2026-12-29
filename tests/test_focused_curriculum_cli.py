"""Validate CLI routing and copy safeguards without collecting games or updating weights."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_curriculum_training as cli
from training.curriculum import CurriculumRunner
from training.focused_plan import FOCUSED_PROFILE, LEGACY_FOCUSED_PROFILE


class FocusedCurriculumCLITests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "backup"
        self.source.mkdir()
        self.checkpoint = self.root / "experiment" / "training_checkpoint.pth"
        self.run = self.checkpoint.with_name("training_checkpoint.pth.run")
        self.run.mkdir(parents=True)
        self.csv = self.run / "results.csv"
        self.playable = self.run / "hansa_nn_model.pth"
        self.metadata = {}
        for name, key, copy in (
            ("training_checkpoint.pth", "training_checkpoint_sha256", self.checkpoint),
            ("results.csv", "results_sha256", self.csv),
            ("hansa_nn_model.pth", "model_sha256", self.playable),
        ):
            payload = name.encode()
            (self.source / name).write_bytes(payload)
            copy.write_bytes(payload)
            self.metadata[key] = hashlib.sha256(payload).hexdigest()
        self.state = {"batch_complete": True, "results_sha256": self.metadata["results_sha256"]}
        self.trainer = SimpleNamespace(
            config=cli.TrainingConfig(full_income_square_green_city=True),
            curriculum_state=self.state,
        )
        self.loader = self.enterContext(
            patch.object(cli.SelfPlayTrainer, "from_checkpoint", return_value=self.trainer)
        )
        self.verify = self.enterContext(
            patch.object(cli, "verify_completed_backup", return_value=self.metadata)
        )
        self.runner = self.enterContext(patch.object(cli, "FocusedCurriculumRunner"))
        self.runner.return_value.run.side_effect = RuntimeError("stop before games")
        self.args = [
            "--checkpoint",
            str(self.checkpoint),
            "--iterations",
            "500",
            "--focused-curriculum",
        ]
        self.first = [*self.args, "--focused-backup", str(self.source)]

    def test_upgrade_search_teacher_accepts_saved_income_green_policy(self):
        argv = [
            "--checkpoint",
            str(self.checkpoint),
            "--iterations",
            "10",
            "--upgrade-demonstration",
            "--search-teaching",
        ]
        with (
            patch.object(cli, "UpgradeDemonstrationCurriculumRunner") as upgrade,
            patch("experiments.search_teacher.teach_batch") as teach,
        ):
            upgrade.return_value.run.side_effect = RuntimeError("stop before games")
            with self.assertRaisesRegex(RuntimeError, "stop before games"):
                cli.main(argv)
            self.assertTrue(upgrade.call_args.args[0].config.full_income_square_green_city)
            upgrade.return_value.search_teaching_callback()
            teach.assert_called_once_with(upgrade.return_value, 200)
            self.loader.assert_called_once_with(self.checkpoint)

    def test_targeted_teacher_opt_in_shares_search_budget(self):
        self.assertFalse(cli.parse_args([]).targeted_search_teaching)
        for arguments in (
            ["--targeted-search-teaching"],
            ["--search-teaching", "--targeted-search-teaching"],
            ["--upgrade-demonstration", "--targeted-search-teaching"],
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(SystemExit, "requires --search-teaching"):
                    cli.main(arguments)
        with (
            patch.object(cli, "UpgradeDemonstrationCurriculumRunner") as upgrade,
            patch("experiments.search_teacher.teach_batch") as teach,
        ):
            upgrade.return_value.run.side_effect = RuntimeError("stop before games")
            upgrade.return_value.trainer = self.trainer
            with self.assertRaisesRegex(RuntimeError, "stop before games"):
                cli.main(
                    [
                        "--checkpoint",
                        str(self.checkpoint),
                        "--iterations",
                        "10",
                        "--upgrade-demonstration",
                        "--search-teaching",
                        "200",
                        "--targeted-search-teaching",
                    ]
                )
            upgrade.return_value.search_teaching_callback()
            teach.assert_called_once_with(
                upgrade.return_value,
                200,
                final_placement_pool=self.trainer.final_placement_pool,
                setup_pool=self.trainer.setup_witness_pool,
            )
            self.assertEqual(self.trainer.final_placement_pool.capacity, 40)
            self.assertEqual(self.trainer.setup_witness_pool.capacity, 20)

    def test_human_teaching_opt_in_and_combines_with_save(self):
        self.assertFalse(cli.parse_args([]).human_teaching)
        with self.assertRaisesRegex(SystemExit, "requires --upgrade-demonstration"):
            cli.main(["--human-teaching"])
        with (
            patch.object(cli, "UpgradeDemonstrationCurriculumRunner") as upgrade,
            patch("experiments.human_teacher.teach_batch") as teach,
        ):
            upgrade.return_value.run.side_effect = RuntimeError("stop before games")
            with self.assertRaisesRegex(RuntimeError, "stop before games"):
                cli.main(
                    [
                        "--checkpoint",
                        str(self.checkpoint),
                        "--iterations",
                        "10",
                        "--upgrade-demonstration",
                        "--search-teaching",
                        "--human-teaching",
                    ]
                )
            upgrade.return_value.human_teaching_callback()
            teach.assert_called_once_with(upgrade.return_value)

    def test_search_teacher_position_count_bounds(self):
        self.assertEqual(cli.parse_args([]).search_teaching, 0)
        self.assertEqual(cli.parse_args(["--search-teaching"]).search_teaching, 200)
        for count in (0, 100, 200):
            with self.subTest(count=count):
                self.assertEqual(
                    cli.parse_args(["--search-teaching", str(count)]).search_teaching, count
                )
        for count in (-1, 201):
            with self.subTest(count=count):
                with self.assertRaisesRegex(SystemExit, "between 0 and 200 positions"):
                    cli.main(["--search-teaching", str(count)])
        self.loader.assert_not_called()

    def test_first_opt_in_verifies_copy_and_retains_checkpoint_policy(self):
        with self.assertRaisesRegex(SystemExit, "--focused-backup"):
            cli.main(self.args)
        self.runner.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "stop before games"):
            cli.main(self.first)
        self.verify.assert_called_once_with(self.source)
        self.assertTrue(self.runner.call_args.args[0].config.full_income_square_green_city)
        self.assertEqual(self.runner.call_args.args[1].training_games_per_batch, 500)
        self.runner.return_value.run.assert_called_once()

    def test_resume_requires_profile_flag_and_preserves_opt_in(self):
        self.trainer.curriculum_state = {**self.state, "focused_profile": FOCUSED_PROFILE}
        with self.assertRaisesRegex(SystemExit, "requires --focused-curriculum"):
            cli.main(self.args[:-1])
        self.runner.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "stop before games"):
            cli.main(self.args)
        self.verify.assert_not_called()
        self.runner.return_value.run.assert_called_once()

    def test_existing_focused_profile_can_resume_without_results_csv(self):
        self.csv.unlink()
        with self.assertRaisesRegex(SystemExit, "Copy results.csv from the completed backup"):
            cli.main(self.first)
        self.loader.assert_not_called()
        with self.assertRaisesRegex(SystemExit, "First-time focused training requires"):
            cli.main(self.args)
        self.runner.assert_not_called()
        for profile in (LEGACY_FOCUSED_PROFILE, FOCUSED_PROFILE):
            with self.subTest(profile=profile):
                self.runner.reset_mock()
                self.trainer.curriculum_state = {**self.state, "focused_profile": profile}
                with self.assertRaisesRegex(RuntimeError, "stop before games"):
                    cli.main(self.args)
                self.runner.return_value.run.assert_called_once()
                self.verify.assert_not_called()
                self.assertFalse(self.csv.exists())

    def test_copy_mismatch_and_protected_eval_fail_before_loading(self):
        self.csv.write_text("tampered")
        with self.assertRaisesRegex(SystemExit, "does not match the completed backup"):
            cli.main(self.first)
        self.loader.assert_not_called()
        self.csv.write_bytes((self.source / "results.csv").read_bytes())
        with self.assertRaisesRegex(SystemExit, "evaluation, or practice"):
            cli.main([*self.first, "--evaluation-suite", str(self.checkpoint.parent)])
        self.loader.assert_not_called()
        self.runner.assert_not_called()

    def test_reject_other_experiments_and_wrong_batch_size(self):
        with (
            patch.object(cli, "DEFAULT_CHECKPOINT", self.root / "missing.pth"),
            self.assertRaisesRegex(SystemExit, "existing completed checkpoint"),
        ):
            cli.main(
                [
                    "--checkpoint",
                    str(self.root / "missing.pth"),
                    "--focused-curriculum",
                    "--iterations",
                    "500",
                ]
            )
        with self.assertRaisesRegex(SystemExit, "exactly 500"):
            cli.main([*self.first, "--iterations", "250"])
        with self.assertRaisesRegex(SystemExit, "separate from undo and opening"):
            cli.main([*self.first, "--learn-avoidable-move-undos"])
        with self.assertRaisesRegex(SystemExit, "without other experimental switches"):
            cli.main([*self.first, "--mixed-positions", str(self.root / "unused.json")])
        self.loader.assert_not_called()
        self.trainer.config = replace(self.trainer.config, learn_avoidable_move_undos=True)
        with self.assertRaisesRegex(SystemExit, "separate from undo and opening"):
            cli.main(self.first)
        self.runner.assert_not_called()

    def test_core_ordinary_runner_rejects_accidental_focused_resume(self):
        trainer = SimpleNamespace(curriculum_state={"focused_profile": FOCUSED_PROFILE})
        with self.assertRaisesRegex(ValueError, "original focused curriculum profile"):
            CurriculumRunner(
                trainer,
                None,
                checkpoint_path=self.checkpoint,
                playable_model_path=self.playable,
                csv_path=self.csv,
            )

    def test_explicit_historical_focused_transition_and_resume_use_original_outputs(self):
        default_directory = self.checkpoint.parent
        default_backup = default_directory.parent / "backups"
        default_backup.mkdir()
        nested = self.root / "previous-run/training_checkpoint.pth.run/backups/batch_0923"
        nested.mkdir(parents=True)
        for file in self.source.iterdir():
            (nested / file.name).write_bytes(file.read_bytes())
        with (
            patch.object(cli, "DEFAULT_DIRECTORY", default_directory),
            patch.object(cli, "DEFAULT_CHECKPOINT", self.checkpoint),
            patch.object(cli, "DEFAULT_PLAYABLE_MODEL", self.playable),
            patch.object(cli, "DEFAULT_CSV", self.csv),
        ):
            args = [
                "--checkpoint",
                str(self.checkpoint),
                "--focused-curriculum",
                "--iterations",
                "500",
            ]
            first = [*args, "--focused-backup", str(nested)]
            with self.assertRaisesRegex(SystemExit, "--focused-backup"):
                cli.main(args)
            self.runner.assert_not_called()
            with self.assertRaisesRegex(SystemExit, "default model and results paths"):
                cli.main([*first, "--csv", str(self.root / "other.csv")])
            self.csv.write_text("tampered")
            with self.assertRaisesRegex(SystemExit, "does not match the completed backup"):
                cli.main(first)
            self.csv.write_bytes((nested / "results.csv").read_bytes())
            self.verify.reset_mock()
            (nested / "metadata.json").write_text(
                json.dumps({"backup_kind": "completed_batch", **self.metadata})
            )
            duplicate = default_backup / "batch_0923"
            duplicate.mkdir()
            for file in nested.iterdir():
                (duplicate / file.name).write_bytes(file.read_bytes())
            with self.assertRaisesRegex(SystemExit, "No unique completed backup"):
                cli.main(args)
            self.verify.assert_not_called()
            for file in duplicate.iterdir():
                file.unlink()
            duplicate.rmdir()
            with self.assertRaisesRegex(RuntimeError, "stop before games"):
                cli.main(args)
            self.verify.assert_called_once_with(nested)
            self.assertEqual(self.runner.call_args.kwargs["backup_directory"], default_backup)
            self.assertEqual(self.runner.call_args.kwargs["checkpoint_path"], self.checkpoint)
            self.assertEqual(self.runner.call_args.kwargs["playable_model_path"], self.playable)
            self.assertEqual(self.runner.call_args.kwargs["csv_path"], self.csv)
            self.assertTrue(self.runner.call_args.args[0].config.full_income_square_green_city)
            self.trainer.curriculum_state = {**self.state, "focused_profile": FOCUSED_PROFILE}
            self.verify.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "stop before games"):
                cli.main(args)
            self.verify.assert_not_called()
            self.assertEqual(self.runner.return_value.run.call_count, 2)
            self.assertEqual(
                self.checkpoint.read_bytes(), (nested / self.checkpoint.name).read_bytes()
            )
            self.assertEqual(self.playable.read_bytes(), (nested / self.playable.name).read_bytes())
            self.assertEqual(self.csv.read_bytes(), (nested / self.csv.name).read_bytes())
