"""Production wide selection must preserve one model and never fall back silently."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ai import current_model
from ai.hidden_width import WIDE
from ai.owner_input import EXPANDED
from ai.post_symmetry import NATIVE_POSTS
from game import game_config
from tools import evaluate_model_lineage as lineage
from tools import run_curriculum_training as cli
from training.owner_input_trial import paths, verify_current_wide
from training.self_play import TrainingConfig


class WideProductionDefaultTests(unittest.TestCase):
    def test_automatic_curriculum_modes_all_route_to_wide(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            default = root / "curriculum"
            for args in (
                [],
                ["--focused-curriculum", "--iterations", "500"],
                ["--upgrade-demonstration", "--iterations", "500"],
                ["--expanded-owner-input", "--upgrade-demonstration", "--iterations", "500"],
            ):
                with (
                    self.subTest(args=args),
                    patch.object(cli, "DEFAULT_DIRECTORY", default),
                    patch.object(cli, "DEFAULT_CHECKPOINT", default / "training_checkpoint.pth"),
                    patch.object(
                        cli, "prepare_trial", side_effect=ValueError("routing witness")
                    ) as prepare,
                    self.assertRaisesRegex(SystemExit, "routing witness"),
                ):
                    cli.main(args)
                arguments, options = prepare.call_args
                self.assertEqual(arguments[0], root / "expanded_owner_wide")
                self.assertEqual(
                    arguments[1], root / "expanded_owner_input/training_checkpoint.pth.run/backups"
                )
                self.assertTrue(options["wide"])
                self.assertIsNone(options["source_batch"])

    def test_existing_wide_receipt_is_resumed_with_original_outputs_and_batch_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            default = root / "curriculum"
            wide = root / "expanded_owner_wide"
            checkpoint, playable, csv_path = paths(wide)
            playable.parent.mkdir(parents=True)
            for path in (checkpoint, playable, csv_path):
                path.write_bytes(b"existing trained artifact")
            for extra, expected_batches in (
                ([], 100),
                (["--expanded-owner-input"], 100),
                (
                    ["--expanded-owner-input", "--wide-owner-input", "--wide-source-batch", "1005"],
                    3,
                ),
            ):
                with (
                    self.subTest(extra=extra),
                    patch.object(cli, "DEFAULT_DIRECTORY", default),
                    patch.object(cli, "DEFAULT_CHECKPOINT", default / "training_checkpoint.pth"),
                    patch.object(cli, "DEFAULT_PLAYABLE_MODEL", root / "hansa_nn_model.pth"),
                    patch.object(cli, "prepare_trial", return_value=checkpoint) as prepare,
                    patch.object(
                        cli, "verify_current_wide", return_value={"batch_number": 1007}
                    ) as verify,
                    patch.object(cli, "SelfPlayTrainer") as trained,
                    patch.object(cli, "UpgradeDemonstrationCurriculumRunner") as runner,
                    patch.object(cli, "_TrainingRunLog"),
                ):
                    trainer = trained.from_checkpoint.return_value
                    trainer.model.owner_input_version = EXPANDED
                    trainer.model.post_symmetry_version = NATIVE_POSTS
                    trainer.model.hidden_width_version = WIDE
                    trainer.curriculum_state = {"batch_number": 1007, "batch_complete": True}
                    trainer.config = TrainingConfig()
                    runner.return_value.stopped_after_evaluation = False
                    self.assertEqual(
                        cli.main(
                            [
                                "--upgrade-demonstration",
                                "--iterations",
                                "500",
                                "--batch",
                                "100",
                                *extra,
                            ]
                        ),
                        0,
                    )
                trained.from_checkpoint.assert_called_once_with(checkpoint)
                trained.assert_not_called()
                self.assertEqual(runner.call_args.args[0], trainer)
                self.assertEqual(runner.call_args.args[1].iterations, expected_batches)
                self.assertEqual(runner.call_args.kwargs["checkpoint_path"], checkpoint)
                self.assertEqual(runner.call_args.kwargs["playable_model_path"], playable)
                self.assertEqual(runner.call_args.kwargs["csv_path"], csv_path)
                self.assertEqual(prepare.call_args.args[0], wide)
                if extra and "--wide-owner-input" in extra:
                    verify.assert_not_called()
                    self.assertEqual(prepare.call_args.kwargs["source_batch"], 1005)
                else:
                    verify.assert_called_once_with(wide)
                    self.assertIsNone(prepare.call_args.kwargs["source_batch"])
            self.assertEqual(checkpoint.read_bytes(), b"existing trained artifact")
            self.assertEqual(playable.read_bytes(), b"existing trained artifact")
            self.assertEqual(csv_path.read_bytes(), b"existing trained artifact")

    def test_explicit_narrow_and_canonical_flags_remain_historical(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for flags, name in (
                (["--narrow-owner-input"], "expanded_owner_input"),
                (["--expanded-owner-input", "--canonical-posts"], "expanded_owner_post_symmetry"),
            ):
                with (
                    self.subTest(flags=flags),
                    patch.object(cli, "DEFAULT_DIRECTORY", root / "curriculum"),
                    patch.object(
                        cli, "prepare_trial", side_effect=ValueError("route witness")
                    ) as prepare,
                    self.assertRaisesRegex(SystemExit, "route witness"),
                ):
                    cli.main(["--upgrade-demonstration", "--iterations", "500", *flags])
                self.assertEqual(prepare.call_args.args[0], root / name)
                self.assertFalse(prepare.call_args.kwargs.get("wide", False))

    def test_no_verified_source_stops_without_creating_or_replacing_any_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / "hansa_nn_model.pth"
            legacy.write_bytes(b"old model")
            with (
                patch.object(cli, "DEFAULT_DIRECTORY", root / "curriculum"),
                patch.object(cli, "DEFAULT_PLAYABLE_MODEL", legacy),
                patch.object(cli, "SelfPlayTrainer") as trained,
                self.assertRaisesRegex(SystemExit, "No fresh model was created"),
            ):
                cli.main(["--upgrade-demonstration", "--iterations", "500"])
            trained.assert_not_called()
            self.assertFalse((root / "expanded_owner_wide").exists())
            self.assertEqual(legacy.read_bytes(), b"old model")

    def test_custom_outputs_cannot_write_into_production_or_archived_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            default = root / "curriculum"
            cp = default / "training_checkpoint.pth"
            for destination in (
                root / "expanded_owner_wide/training_checkpoint.pth.run/hansa_nn_model.pth",
                root / "expanded_owner_input/new.pth",
                root / "archive/v10/new.pth",
            ):
                with (
                    self.subTest(destination=destination),
                    patch.object(cli, "DEFAULT_DIRECTORY", default),
                    patch.object(cli, "DEFAULT_CHECKPOINT", cp),
                    patch.object(cli, "SelfPlayTrainer") as trainer,
                    self.assertRaisesRegex(SystemExit, "protected"),
                ):
                    cli.main(["--checkpoint", str(cp), "--playable-model", str(destination)])
                trainer.assert_not_called()
                self.assertFalse(destination.exists())

    def test_constructor_cannot_boot_random_legacy_model_for_missing_current_path(self):
        from ai.ai_model import HansaNN

        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "wide/hansa_nn_model.pth"
            with (
                patch("ai.ai_model.WIDE_PLAYABLE_PATH", missing),
                self.assertRaisesRegex(ValueError, "Missing current wide model"),
            ):
                HansaNN(model_file=missing)

    def test_current_wide_receipt_and_results_match_even_if_origin_backup_is_gone(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "wide"
            checkpoint, playable, results = paths(root)
            playable.parent.mkdir(parents=True)
            for path in (checkpoint, playable):
                path.write_bytes(b"existing")
            results.write_bytes(b"historical and wide results")
            (root / "trial_origin.json").write_text(
                json.dumps(
                    {
                        "owner_input_version": EXPANDED,
                        "post_symmetry_version": NATIVE_POSTS,
                        "hidden_width_version": WIDE,
                        "source_batch": 1005,
                        "source_checkpoint_sha256": "a" * 64,
                        "source_model_sha256": "b" * 64,
                        "source_results_sha256": "c" * 64,
                        "source_backup": str(root / "gone"),
                    }
                ),
                encoding="utf-8",
            )
            state = {
                "batch_number": 1007,
                "batch_complete": True,
                "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest(),
            }
            with patch(
                "training.owner_input_trial._validate_backup_artifacts", return_value=state
            ) as verified:
                self.assertEqual(verify_current_wide(root), state)
                verified.assert_called_once_with(
                    checkpoint, playable, compare_playable=True, expected_hidden_width=WIDE
                )
                results.write_bytes(b"unexpected replacement")
                with self.assertRaisesRegex(ValueError, "results do not match"):
                    verify_current_wide(root)

    def test_desktop_default_missing_is_safe_for_humans_and_legacy_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "wide/training_checkpoint.pth.run/hansa_nn_model.pth"
            historical = root / "historical.pth"
            historical.write_bytes(b"legacy")
            with patch.object(game_config, "AI_MODEL_PATH", missing):
                self.assertEqual(game_config.selected_ai_model_path(), missing)
                with patch.object(game_config.GameConfiguration, "_load_ai_model") as load:
                    game_config.GameConfiguration(map_num=1, seed=124).create_game()
                load.assert_not_called()
                with self.assertRaisesRegex(ValueError, "Missing AI model"):
                    game_config.ai_model_path()
                with game_config.use_ai_model(historical):
                    self.assertEqual(game_config.ai_model_path(), historical)

    def test_default_chart_refuses_copied_narrow_only_results(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / "results.csv"
            results.write_text("hidden_width_version,latest_loss\n0,10\n", encoding="utf-8")
            with (
                patch.object(current_model, "WIDE_RESULTS_PATH", results),
                patch.object(current_model, "verify_default_playable") as verify,
                self.assertRaisesRegex(ValueError, "does not have recorded training results"),
            ):
                current_model.verify_default_results(results)
            verify.assert_called_once()
            results.write_text("hidden_width_version,latest_loss\n0,10\n1,20\n", encoding="utf-8")
            with (
                patch.object(current_model, "WIDE_RESULTS_PATH", results),
                patch.object(current_model, "verify_default_playable"),
            ):
                self.assertEqual(current_model.verify_default_results(results), results)

    def test_lineage_automatic_current_is_wide_explicit_historical_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wide = root / "wide.pth"
            historical = root / "old.pth"
            for model in (None, historical):
                with (
                    self.subTest(model=model),
                    patch.object(lineage, "DEFAULT_CURRENT_MODEL", wide),
                    patch.object(lineage, "verify_default_playable", return_value=wide) as verify,
                    patch.object(
                        lineage, "discover_models", side_effect=ValueError("witness")
                    ) as discover,
                    self.assertRaisesRegex(ValueError, "witness"),
                ):
                    lineage.run_lineage_evaluation(current_model=model)
                self.assertEqual(discover.call_args.args[1], historical if model else wide)
                if model is None:
                    verify.assert_called_once_with(wide)
                else:
                    verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
