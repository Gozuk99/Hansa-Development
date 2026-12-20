from datetime import UTC, datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from game.game_runner import create_headless_game
from tools import capture_close_calls as capture


class SavedCloseCallDetailsTests(unittest.TestCase):
    def test_batch_summarizes_only_new_saves_and_preserves_discovery_metadata(self):
        games = [create_headless_game(i, i + 2, seed=5) for i in (1, 2)]
        for game in games:
            game.players[0].score = 19

        def scan(_args, _model, *, keep, prefer_closest):
            self.assertFalse(prefer_closest)
            for step, game, gap in ((0, games[0], 0.25), (1, games[0], 0.25), (2, games[1], 0.75)):
                candidates = [
                    {"actions": [{"type": name}]} for name in ("FirstAction", "SecondAction")
                ]
                keep(
                    Path("synthetic.json"),
                    "a" * 64,
                    {"start_sha256": "b" * 64, "action_trace": [0, 0, 0]},
                    step,
                    game,
                    {"top_q_gap": gap, "candidates": candidates},
                )
            return {}

        args = SimpleNamespace(
            engine_revision="c" * 40,
            max_inputs=5,
            max_states=4,
            score_gap=4,
            city_gap=1,
            markers_remaining=0,
            max_q_gap=1,
            min_best_q=None,
        )
        first = datetime(2026, 1, 2, tzinfo=UTC)
        later = datetime(2026, 1, 3, tzinfo=UTC)
        with (
            TemporaryDirectory() as directory,
            patch.object(capture, "ROOT", Path(directory)),
            patch.object(capture, "scan_evaluations", side_effect=scan),
            patch.object(capture, "datetime") as clock,
        ):
            clock.now.side_effect = (first, later)
            report = capture.save_evaluation_close_calls(args, None, "d" * 64)
            storage = report["storage"]
            self.assertEqual((storage["saved"], storage["duplicate"]), (2, 1))
            details = report["saved_details"]
            self.assertEqual(details["by_map"], {1: 1, 2: 1})
            self.assertEqual(details["by_player_count"], {3: 1, 4: 1})
            self.assertEqual(details["by_late_game_reason"], {"near_score_limit": 2})
            self.assertEqual(details["by_top_two_action_types"], {"FirstAction vs SecondAction": 2})
            self.assertEqual(details["average_top_q_gap"], 0.5)

            paths = list(Path(storage["directory"]).glob("state-*/capture.json"))
            records = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in paths]
            first_path, first_record = next(item for item in records if item[1]["map"] == 1)
            self.assertEqual(first_record["discovered_at"], first.isoformat())
            self.assertEqual(first_record["encounter_count"], 2)
            first_record.pop("discovered_at")
            first_path.write_text(json.dumps(first_record), encoding="utf-8")

            report = capture.save_evaluation_close_calls(args, None, "d" * 64)
            storage = report["storage"]
            self.assertEqual((storage["saved"], storage["duplicate"]), (0, 3))
            self.assertIsNone(report["saved_details"]["average_top_q_gap"])
            self.assertEqual(report["saved_details"]["by_map"], {})
            self.assertNotIn("discovered_at", json.loads(first_path.read_text(encoding="utf-8")))
            self.assertEqual(clock.now.call_count, 2)

    def test_new_save_cap_is_per_exact_archive_and_applies_after_sorting(self):
        games = [create_headless_game(1, 3, seed=i) for i in (5, 6, 7)]
        for game in games:
            game.players[0].score = 19

        for prefer_closest, chosen_step in ((False, 0), (True, 1)):

            def scan(_args, _model, *, keep, prefer_closest):
                for name, digest, step, game, gap in (
                    ("original.json", "a", 0, games[0], 0.5),
                    ("original.json", "a", 1, games[1], 0.1),
                    ("copy.json", "a", 0, games[0], 0.5),
                    ("copy.json", "a", 1, games[1], 0.1),
                    ("other.json", "b", 0, games[2], 0.2),
                ):
                    candidates = [
                        {"actions": [{"type": action_type}], "mean_member_q": score}
                        for action_type, score in (("FirstAction", 0), ("SecondAction", -gap))
                    ]
                    keep(
                        Path(name),
                        digest * 64,
                        {"start_sha256": "c" * 64, "action_trace": [0, 0]},
                        step,
                        game,
                        {"top_q_gap": gap, "candidates": candidates},
                    )
                return {}

            args = SimpleNamespace(
                engine_revision="c" * 40,
                max_inputs=5,
                max_states=3,
                max_new_per_archive=1,
                prefer_closest=prefer_closest,
                score_gap=4,
                city_gap=1,
                markers_remaining=0,
                max_q_gap=1,
                min_best_q=None,
            )
            with (
                self.subTest(prefer_closest=prefer_closest),
                TemporaryDirectory() as directory,
                patch.object(capture, "ROOT", Path(directory)),
                patch.object(capture, "scan_evaluations", side_effect=scan),
            ):
                report = capture.save_evaluation_close_calls(args, None, "d" * 64)
                storage = report["storage"]
                self.assertEqual(
                    (
                        storage["saved"],
                        storage["duplicate"],
                        storage["cap_skipped"],
                        storage["archive_cap_skipped"],
                    ),
                    (2, 1, 0, 2),
                )
                records = {}
                for path in Path(storage["directory"]).glob("state-*/capture.json"):
                    record = json.loads(path.read_text(encoding="utf-8"))
                    records[record["source_evaluation"]["archive_sha256"]] = record
                self.assertEqual(set(records), {"a" * 64, "b" * 64})
                first = records["a" * 64]
                self.assertEqual(first["source_evaluation"]["record"], "original.json")
                self.assertEqual(first["source_evaluation"]["after_interactions"], chosen_step)
                self.assertEqual(first["encounter_count"], 2)
