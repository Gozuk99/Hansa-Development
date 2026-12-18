"""Test the archive-readiness command without loading any models."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from game.game_runner import create_headless_game
from game.persistence import save_game
from notation.export_base import export_base_game
from notation.played_archive import save_played_game
from tests.test_htn_favour_export import play_ef_fixture
from tests.test_htn_rotation_export import completed_rotation_game
from tools.audit_played_archive import MAX_GAMES, MAX_INTERACTIONS, main, verified_archive_examples


class AuditPlayedArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record, cls.final = completed_rotation_game()
        cls.text = export_base_game(cls.record)

    def create_archive(self, root, **changes):
        options = {
            "map_num": self.record.map_num,
            "player_count": self.record.num_players,
            "setup_seed": self.record.seed,
            "human_seats": (2,),
            "action_trace": self.record.action_trace,
        }
        return save_played_game(self.text, root=root, **(options | changes))

    def run_cli(self, root, *args, error=None):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            if error is None:
                main(list(map(str, args)), root=root)
            else:
                with self.assertRaises(SystemExit) as failure:
                    main(list(map(str, args)), root=root)
                self.assertEqual(failure.exception.code, 2)
                self.assertIn(error, err.getvalue())
                self.assertEqual(out.getvalue(), "")
                return None
        return json.loads(out.getvalue())

    def test_cli_uses_exact_trace_and_human_in_a_true_shared_win(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.create_archive(root)
            before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            report = self.run_cli(root, archive)
            self.assertEqual(report["eligible_decisions"], 29)
            (result,) = report["games"]
            self.assertEqual(result["scores"], [3, 12, 12])
            self.assertEqual(result["winner_seats"], [2, 3])
            self.assertEqual(result["human_winner_seats"], [2])
            self.assertEqual(result["choices_with_equivalent_actions"], 10)
            self.assertEqual(result["by_phase"], {"actions": 24, "replace_bonus_markers": 5})
            self.assertEqual({p: p.read_bytes() for p in root.rglob("*") if p.is_file()}, before)

    def test_cli_refuses_duplicate_and_private_holdout_before_emitting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.create_archive(root)
            self.run_cli(root, archive, archive, error="only once")
            holdout = root / "holdout"
            holdout.mkdir()
            save_game(create_headless_game(2, 3, self.record.seed), holdout / "fixture.hansa")
            (holdout / "manifest.json").write_text(
                json.dumps([{"save_file": "fixture.hansa", "map_num": 2, "player_count": 3}])
            )
            self.run_cli(root, archive, "--held-out-suite", holdout, error="held-out eval")

    def test_cli_refuses_a_different_transcript_or_tampered_text(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.create_archive(root)
            archive.write_bytes(archive.read_bytes() + b"\n")
            self.run_cli(root, archive, error="archive identity")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.create_archive(root, action_trace=self.record.action_trace[:-1])
            with patch("tools.audit_played_archive.export_base_game", return_value="other text"):
                self.run_cli(root, archive, error="does not reproduce")

    def test_cli_counts_no_examples_when_the_human_lost(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.create_archive(root, human_seats=(1,))
            report = self.run_cli(root, archive)
            self.assertEqual(report["eligible_decisions"], 0)
            self.assertEqual(report["games"][0]["human_winner_seats"], [])

    def test_cli_verifies_exact_reordered_favours_with_a_tile_purchase_and_response(self):
        record, _ = play_ef_fixture(185, True)
        default = create_headless_game(1, 3, 185, use_emperors_favour=True)
        display = tuple(reversed(default.tile_pool))
        text = export_base_game(record, initial_favours=display)
        values = dict(
            map_num=1,
            player_count=3,
            setup_seed=185,
            human_seats=(3,),
            action_trace=record.action_trace,
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = save_played_game(text, initial_favours=display, root=root, **values)
            (result,) = self.run_cli(root, archive)["games"]
            self.assertEqual(result["scores"], [28, 12, 38])
            self.assertEqual(result["human_winner_seats"], [3])
            self.assertGreater(result["by_phase"]["income_favour_response"], 0)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = save_played_game(
                text, initial_favours=tuple(default.tile_pool), root=root, **values
            )
            self.run_cli(root, archive, error="does not reproduce")

    def test_cli_bounds_file_count_and_interactions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_cli(root, *(["unused.htn"] * (MAX_GAMES + 1)), error="between 1 and 20")
            archive = self.create_archive(root, action_trace=(0,) * (MAX_INTERACTIONS + 1))
            self.run_cli(root, archive, error="20,000 interactions")

    def test_verified_example_caller_filters_actual_human_shared_winner(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.create_archive(root, human_seats=(1, 2))
            examples = verified_archive_examples([archive], root=root)
            self.assertEqual(list(examples), [archive.stem])
            self.assertEqual(len(examples[archive.stem]), 29)
            self.assertTrue(
                all(example.observation.observer_index == 1 for example in examples[archive.stem])
            )
            self.assertTrue(
                all(len(example.legal_groups) > 1 for example in examples[archive.stem])
            )

    def test_library_refuses_invalid_or_held_out_batches_before_capture(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.create_archive(root)
            invalid = self.create_archive(root, action_trace=self.record.action_trace[:-1])
            invalid.write_bytes(invalid.read_bytes() + b"\n")
            holdout = root / "holdout"
            holdout.mkdir()
            save_game(create_headless_game(2, 3, self.record.seed), holdout / "fixture.hansa")
            (holdout / "manifest.json").write_text(
                json.dumps([{"save_file": "fixture.hansa", "map_num": 2, "player_count": 3}])
            )
            with patch("training.archive_examples.archive_example") as capture:
                with self.assertRaisesRegex(ValueError, "archive identity"):
                    verified_archive_examples([archive, invalid], root=root)
                with self.assertRaisesRegex(ValueError, "held-out eval"):
                    verified_archive_examples([archive], root=root, additional_suites=(holdout,))
                capture.assert_not_called()

    def test_library_cannot_return_partially_verified_games(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.create_archive(root)
            invalid = self.create_archive(root, action_trace=self.record.action_trace[:-1])
            with self.assertRaises(ValueError):
                verified_archive_examples([archive, invalid], root=root)
