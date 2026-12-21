"""Focused synthetic archive tests for the claim decision review."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from game.game_runner import create_headless_game
from game.persistence import save_game
from tests.test_htn_export_base import play_supported_match
from tools import review_evaluation as review
from training.evaluation_records import save_evaluation_record

from tests.htn_fixtures import rules_of


class ClaimSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace, cls.terminal = play_supported_match()

    def _record(self):
        return {
            "action_trace": list(self.trace.action_trace),
            **rules_of(self.trace),
            "scores": [player.final_score for player in self.terminal.players],
            "winner_seats": [player.order for player in self.terminal.end_the_game()],
            "completion_reason": "20_points",
            "seat_tiers": [1, 2, 3],
        }

    def _start(self):
        game = create_headless_game(1, 3, 124, **rules_of(self.trace))
        game.set_interactive_errors(False)
        for player in game.players:
            player.messages_enabled = False
        return game

    def _report(self, path):
        with redirect_stdout(StringIO()) as stdout:
            code = review.main([str(path), "--claim-summary"])
        return code, json.loads(stdout.getvalue())

    def _check_completed(self, outcome):
        code, result = outcome
        self.assertEqual((code, result["status"]), (0, "completed"))
        self.assertEqual(
            [
                (
                    row["seat"],
                    row["claims_with_office_and_upgrade"],
                    row["chosen"],
                    row["city_control_points"],
                    row["largest_network_points"],
                )
                for row in result["by_seat"]
            ],
            [
                (1, 2, {"office": 1, "upgrade": 1, "other": 0}, 8, 2),
                (2, 1, {"office": 0, "upgrade": 0, "other": 1}, 2, 1),
                (3, 1, {"office": 0, "upgrade": 1, "other": 0}, 10, 3),
            ],
        )

    def test_completed_replay_works_without_loading_model(self):
        with patch.object(
            review, "load_evaluation_record", return_value=(self._record(), self._start())
        ) as load:
            self._check_completed(self._report("synthetic.json.gz"))
        load.assert_called_once_with(Path("synthetic.json.gz"), restore_ai_model=False)

    def test_real_synthetic_archive_round_trip(self):
        row = {
            "batch#": 1,
            "game#": 1,
            "run": "eval",
            "scenario": "fresh",
            "map": 1,
            "player_count": 3,
            "evaluation_suite_version": 1,
            "state_seed": 124,
            "action_seed": 124,
            "retry_count": 0,
            "completion_reason": "20_points",
        }
        record = self._record()
        trajectory = SimpleNamespace(
            seat_tiers=record["seat_tiers"],
            final_scores=record["scores"],
            winner_indices=[seat - 1 for seat in record["winner_seats"]],
            action_trace=record["action_trace"],
            **rules_of(self.trace),
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            start = save_game(self._start(), root / "synthetic.hansa")
            archive = save_evaluation_record(root / "archive", start, trajectory, row)
            self._check_completed(self._report(archive))

    def test_completed_trace_cannot_be_reported_as_an_interaction_limit(self):
        record = self._record()
        finished = review.replay_record(record, self._start(), emit=None)
        self.assertTrue(finished.game_end)
        self.assertEqual(
            [player.order for player in finished.end_the_game()], record["winner_seats"]
        )
        with self.assertRaisesRegex(ValueError, "scores or winners differ"):
            review.replay_record({**record, "winner_seats": []}, self._start(), emit=None)

        mislabeled = {
            **record,
            "completion_reason": "action_limit",
            "scores": list(finished.projected_scores()),
            "winner_seats": [],
        }
        with self.assertRaisesRegex(ValueError, "recorded as an interaction-limit result"):
            review.replay_record(mislabeled, self._start(), emit=None)

        # Partial playback does not verify a full archive's recorded ending.
        partial = review.replay_record(mislabeled, self._start(), step=1, emit=None)
        self.assertFalse(partial.game_end)
        unfinished = {
            **mislabeled,
            "action_trace": record["action_trace"][:1],
            "scores": list(partial.projected_scores()),
        }
        self.assertFalse(review.replay_record(unfinished, self._start(), emit=None).game_end)

    def test_unfinished_and_unsupported_do_not_report_scores(self):
        record = self._record()
        game = self._start()
        record.update(
            action_trace=[],
            scores=list(game.projected_scores()),
            winner_seats=[],
            completion_reason="action_limit",
        )
        with patch.object(review, "load_evaluation_record", return_value=(record, game)):
            self.assertEqual(
                self._report("unfinished.json.gz"),
                (0, {"status": "unfinished", "completion_reason": "action_limit"}),
            )
        with patch.object(review, "load_evaluation_record", side_effect=ValueError("bad archive")):
            self.assertEqual(
                self._report("unsupported.json.gz"),
                (1, {"status": "unsupported", "reason": "bad archive"}),
            )
