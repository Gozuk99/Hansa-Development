from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.report_paired_evaluation import main, report


class PairedEvaluationReportTests(unittest.TestCase):
    def pair(self, state, scores, swapped_scores):
        return [
            {
                "comparison": "head_to_head",
                "selection_mode": "T0",
                "archived_model": "v9",
                "current_model": "current",
                "evaluation_state": state,
                "state_seed": "42",
                "action_seed": "100",
                "map": "1",
                "player_count": "3",
                "seat_ownership": json.dumps(owners),
                "final_scores": json.dumps(result),
                "winner_players": "[1]",
                "completion_reason": "20_points",
            }
            for owners, result in (
                (("current", "v9", "current"), scores),
                (("v9", "current", "v9"), swapped_scores),
            )
        ]

    def test_midrank_and_margin_weight_mirrors_equally(self):
        rows = self.pair("first", [12, 12, 6], [9, 21, 15])
        actual = report(rows, "v9", "T0")
        self.assertEqual(actual["complete_pairs"], 1)
        self.assertEqual(actual["mean_score_margin_per_seat"], 3)
        self.assertEqual(actual["mean_current_normalized_score_rank"], 0.6875)

    def test_incomplete_mirror_excludes_both_games_and_reports_coverage(self):
        complete = self.pair("complete", [12, 12, 6], [9, 21, 15])
        cutoff = self.pair("cutoff", [100, 10, 95], [2, 80, 3])
        cutoff[1]["completion_reason"] = "action_limit"
        missing = self.pair("missing", [99, 10, 95], [2, 80, 3])[:1]
        actual = report(complete + cutoff + missing, "v9", "T0")
        self.assertEqual(actual["recorded_pairs"], 3)
        self.assertEqual(actual["complete_pairs"], 1)
        self.assertEqual(actual["incomplete_states"], ["cutoff", "missing"])
        self.assertEqual(actual["mean_score_margin_per_seat"], 3)
        self.assertIsNone(report(cutoff, "v9", "T0")["mean_score_margin_per_seat"])

    def test_cli_reads_csv_and_ignores_other_modes(self):
        rows = self.pair("first", [12, 12, 6], [9, 21, 15])
        rows.append({**rows[0], "selection_mode": "T5"})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "game_details.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=tuple(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            output = StringIO()
            with redirect_stdout(output):
                main([str(path), "--archive", "v9", "--mode", "T0"])
        self.assertEqual(json.loads(output.getvalue())["complete_pairs"], 1)

    def test_unmatched_seed_and_duplicate_mirror_do_not_produce_metrics(self):
        first, second = self.pair("first", [12, 12, 6], [9, 21, 15])
        for rows in ([first, first], [first, {**second, "action_seed": "101"}]):
            with self.assertRaises(ValueError):
                report(rows, "v9", "T0")


if __name__ == "__main__":
    unittest.main()
