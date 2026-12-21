from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from game.game_config import GameConfiguration
from game.game_info import GAME_END_SCORE
from game.persistence import save_game
from tests.test_close_call_capture import FrozenQ
from tests.close_call_storage_fixtures import capture_fixture as main
from training.practice_positions import (
    RetiredPracticePositionError,
    load_practice_position,
    practice_position_metadata,
    retire_practice_position,
    save_close_call_practice,
    save_practice_position,
    trusted_close_call_input,
)


class PracticePositionTests(unittest.TestCase):
    def test_close_call_storage_reports_both_limits_without_extra_scoring(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            games = [GameConfiguration(seed=seed).create_game() for seed in (9001, 9002, 9003)]
            saves = [save_game(game, folder / f"{game.seed}.hansa") for game in games]
            original = {path: path.read_bytes() for path in saves}
            weights = folder / "stub.pth"
            weights.write_bytes(b"not a checkpoint")
            model = FrozenQ(games[0])
            model.output.fill_(0)
            model.load_model = Mock()
            model.eval = Mock()

            for input_limit, save_limit, unopened, unscored in (
                (3, 1, 0, 2),
                (1, 3, 2, 0),
                (2, 1, 1, 1),
            ):
                with self.subTest(input_limit=input_limit, save_limit=save_limit):
                    root = folder / f"training-{input_limit}-{save_limit}"
                    with (
                        patch("training.practice_positions.PRACTICE_ROOT", root),
                        patch("ai.ai_model.HansaNN", return_value=model),
                        patch(
                            "tools.capture_close_calls.trusted_close_call_input",
                            wraps=trusted_close_call_input,
                        ) as open_input,
                        patch.object(model, "forward_q", wraps=model.forward_q) as score,
                        redirect_stdout(io.StringIO()) as output,
                    ):
                        self.assertEqual(
                            main(
                                [
                                    *map(str, saves),
                                    "--trusted-non-eval-practice",
                                    "--practice-stage",
                                    "early",
                                    "--engine-revision",
                                    "a" * 40,
                                    "--trusted-mature-model",
                                    str(weights),
                                    "--max-q-gap",
                                    "0",
                                    "--max-inputs",
                                    str(input_limit),
                                    "--max-states",
                                    str(save_limit),
                                ]
                            ),
                            0,
                        )
                    self.assertEqual(open_input.call_count, input_limit)
                    self.assertEqual(score.call_count, 1)
                    report = json.loads(output.getvalue())
                    self.assertEqual(report["examined"], 1)
                    self.assertEqual(report["positions_scored"], 1)
                    self.assertEqual(report["saved"], 1)
                    self.assertEqual(report["inputs_skipped_at_input_limit"], unopened)
                    self.assertEqual(report["loaded_inputs_skipped_at_save_limit"], unscored)
                    self.assertEqual(len(list(root.rglob("*.hansa"))), 1)
            self.assertEqual({path: path.read_bytes() for path in saves}, original)

    def test_close_call_storage_skips_retired_positions_and_continues(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            root = folder / "training"
            games = [GameConfiguration(seed=seed).create_game() for seed in (9011, 9012, 9013)]
            saves = [save_game(game, folder / f"{game.seed}.hansa") for game in games]
            model = FrozenQ(games[0])
            model.output.fill_(0)
            model.load_model = Mock()
            model.eval = Mock()
            weights = folder / "stub.pth"
            weights.write_bytes(b"not a checkpoint")
            options = [
                "--trusted-non-eval-practice",
                "--practice-stage",
                "late",
                "--engine-revision",
                "a" * 40,
                "--trusted-mature-model",
                str(weights),
                "--max-q-gap",
                "0",
                "--max-states",
                "1",
            ]
            with (
                patch("training.practice_positions.PRACTICE_ROOT", root),
                patch("ai.ai_model.HansaNN", return_value=model),
            ):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(main([str(saves[0]), *options]), 0)
                (active,) = (root / "close_calls/map1/3p").glob("*.hansa")
                before = active.read_bytes()
                retired = retire_practice_position(active, root=root)

                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main([str(saves[0]), *options]), 0)
                report = json.loads(output.getvalue())
                self.assertEqual(report["retired"], 1)
                self.assertEqual(report["saved"], 0)

                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main([*map(str, saves), *options]), 0)
                report = json.loads(output.getvalue())
                self.assertEqual(report["retired"], 1)
                self.assertEqual(report["saved"], 1)
                self.assertEqual(report["examined"], 2)
                self.assertEqual(report["positions_scored"], 2)
                self.assertFalse(active.exists())
                self.assertEqual(retired.read_bytes(), before)
                self.assertEqual(len(list((root / "close_calls").rglob("*.hansa"))), 1)

                retired.write_text("invalid snapshot", encoding="utf-8")
                with (
                    redirect_stderr(io.StringIO()) as errors,
                    self.assertRaises(SystemExit) as failure,
                ):
                    main([str(saves[0]), str(saves[2]), *options])
                self.assertEqual(failure.exception.code, 1)
                self.assertIn("Capture stopped:", errors.getvalue())
                self.assertFalse(active.exists())
                self.assertEqual(len(list((root / "close_calls").rglob("*.hansa"))), 1)
                self.assertEqual(retired.read_text(encoding="utf-8"), "invalid snapshot")

    def test_retired_close_call_cannot_be_captured_under_another_stage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            game = GameConfiguration(seed=9014).create_game()
            manual = save_practice_position(game, stage="late", root=root)
            before = manual.read_bytes()

            def capture(path, stage):
                loaded, document = trusted_close_call_input(path, root=root)
                return save_close_call_practice(
                    loaded, document, stage=stage, discovery={}, root=root
                )

            active, created = capture(manual, "late")
            self.assertTrue(created)
            retired = retire_practice_position(active, root=root)
            retired_before = retired.read_bytes()
            with self.assertRaises(RetiredPracticePositionError):
                capture(manual, "end")
            self.assertFalse(list((root / "close_calls").rglob("*.hansa")))
            self.assertEqual(retired.read_bytes(), retired_before)
            self.assertEqual(manual.read_bytes(), before)

            manual_end = save_practice_position(game, stage="end", root=root)
            self.assertEqual(
                practice_position_metadata(manual_end, root=root)["payload_sha256"],
                practice_position_metadata(manual, root=root)["payload_sha256"],
            )
            self.assertTrue(manual_end.is_file())
            other = save_practice_position(
                GameConfiguration(seed=9015).create_game(), stage="end", root=root
            )
            _, created = capture(other, "end")
            self.assertTrue(created)

            retired.write_text("invalid snapshot", encoding="utf-8")
            with self.assertRaises(ValueError) as failure:
                capture(manual, "end")
            self.assertNotIsInstance(failure.exception, RetiredPracticePositionError)

    def test_manual_round_trip_is_lazy_and_retirement_keeps_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "training"
            game = GameConfiguration(seed=18).create_game()
            controller_rng = Random(8).getstate()
            ordinary = save_game(game, Path(directory) / "ordinary.hansa")
            original = ordinary.read_bytes()

            self.assertFalse(root.exists())
            path = save_practice_position(
                game, stage="fresh", controller_rng_state=controller_rng, root=root
            )
            self.assertEqual(path.parent, root / "manual/map1/3p")
            self.assertTrue(path.name.startswith("fresh-"))
            self.assertFalse((root / "close_calls").exists())
            self.assertFalse((root / "retired").exists())
            saved, metadata = load_practice_position(path, root=root)
            self.assertEqual(metadata, practice_position_metadata(path, root=root))
            self.assertEqual(saved.rng.getstate(), game.rng.getstate())
            self.assertEqual(saved._saved_controller_rng_state, controller_rng)
            self.assertFalse(metadata["settings"]["promo_markers"])
            before = path.read_bytes()
            self.assertEqual(
                save_practice_position(
                    game, stage="fresh", controller_rng_state=controller_rng, root=root
                ),
                path,
            )
            self.assertEqual(path.read_bytes(), before)

            retired = retire_practice_position(path, root=root)
            self.assertEqual(retired, root / "retired/manual/map1/3p" / path.name)
            self.assertFalse(path.exists())
            self.assertEqual(retired.read_bytes(), before)
            self.assertEqual(ordinary.read_bytes(), original)
            with self.assertRaises(ValueError):
                load_practice_position(retired, root=root)
            with self.assertRaisesRegex(ValueError, "retired"):
                save_practice_position(
                    game, stage="fresh", controller_rng_state=controller_rng, root=root
                )

    def test_reject_terminal_and_mismatched_settings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "training"
            game = GameConfiguration(seed=19).create_game()
            game.game_end = True
            with self.assertRaisesRegex(ValueError, "playable turn"):
                save_practice_position(game, stage="end", root=root)
            self.assertFalse(root.exists())
            game.game_end = False
            path = save_practice_position(game, stage="early", root=root)
            document = json.loads(path.read_text())
            document["practice"]["settings"]["tiles"] = True
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "settings"):
                load_practice_position(path, root=root)

    def test_storage_rejects_copied_held_out_game_before_model_or_output(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            root = folder / "training"
            suite = folder / "private-suite"
            held_out = GameConfiguration(seed=400_123_456).create_game()
            save_game(held_out, suite / "opening.hansa")
            (suite / "manifest.json").write_text(
                json.dumps([{"save_file": "opening.hansa", "map_num": 1, "player_count": 3}])
            )
            held_out.players[0].score = GAME_END_SCORE - 2
            copied_late = save_game(held_out, folder / "copied-late.hansa")
            with (
                patch("training.practice_positions.PRACTICE_ROOT", root),
                patch("ai.ai_model.HansaNN") as model_type,
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                main(
                    [
                        str(copied_late),
                        "--trusted-non-eval-practice",
                        "--held-out-suite",
                        str(suite),
                        "--engine-revision",
                        "a" * 40,
                        "--trusted-mature-model",
                        str(folder / "not-opened.pth"),
                        "--max-q-gap",
                        "0",
                    ]
                )
            self.assertIn("belongs to held-out eval", errors.getvalue())
            model_type.assert_not_called()
            self.assertFalse(root.exists())

    def test_storage_preserves_exact_non_eval_snapshot_and_blocks_eval_provenance(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            root = folder / "training"
            game = GameConfiguration(seed=400_123_123).create_game()
            source = save_game(game, folder / "locally-played-position.hansa")
            source_payload = json.loads(source.read_text())["payload"]
            game.set_interactive_errors(False)
            quiet = save_game(game, folder / "quiet-copy.hansa")
            model = FrozenQ(game)
            model.output.fill_(0)
            model.load_model, model.eval = Mock(), Mock()
            weights = folder / "mock.pth"
            weights.write_bytes(b"synthetic data, never deserialized")
            args = [
                str(source),
                "--trusted-non-eval-practice",
                "--engine-revision",
                "a" * 40,
                "--trusted-mature-model",
                str(weights),
                "--max-q-gap",
                "0",
                "--practice-stage",
                "early",
            ]
            with patch("training.practice_positions.PRACTICE_ROOT", root):
                with (
                    patch("ai.ai_model.HansaNN", return_value=model),
                    redirect_stdout(io.StringIO()) as output,
                ):
                    self.assertEqual(main(args[:-2]), 0)
                    self.assertEqual(json.loads(output.getvalue())["ineligible"], 1)
                self.assertFalse(root.exists())
                for field in ("saved", "duplicate"):
                    with (
                        patch("ai.ai_model.HansaNN", return_value=model),
                        redirect_stdout(io.StringIO()) as output,
                    ):
                        # Keep the first input as the authoritative archived bytes.
                        inputs = [args[0], str(quiet), *args[1:]] if field == "saved" else args
                        self.assertEqual(main(inputs), 0)
                        report = json.loads(output.getvalue())
                        self.assertEqual(report[field], 1)
                        if field == "saved":
                            self.assertEqual(report["duplicate"], 1)
                (captured,) = (root / "close_calls/map1/3p").glob("early-*.hansa")
                _, metadata = load_practice_position(captured, root=root)
                self.assertEqual(metadata["source"], "close_calls")
                self.assertEqual(metadata["discovery"]["top_q_gap"], 0)
                self.assertEqual(metadata["discovery"]["late_game_reasons"], [])
                self.assertEqual(json.loads(captured.read_text())["payload"], source_payload)

                source.with_name("capture.json").write_text(
                    json.dumps({"source_evaluation": {"record": "fixed.json.gz"}})
                )
                with (
                    patch("ai.ai_model.HansaNN") as model_type,
                    redirect_stderr(io.StringIO()) as errors,
                    self.assertRaises(SystemExit),
                ):
                    main(args)
                model_type.assert_not_called()
                self.assertIn("Evaluation", errors.getvalue())
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["--retire-practice", str(captured)]), 0)
                self.assertFalse(captured.exists())
                self.assertTrue((root / "retired/close_calls/map1/3p" / captured.name).is_file())
