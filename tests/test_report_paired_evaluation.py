from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.evaluation_suite import (
    CURRENT_EVALUATION_RULES_PROTOCOL,
    GREEN_CITY_TRIBUTE_EVALUATION_RULES_PROTOCOL,
    HISTORICAL_EVALUATION_RULES_PROTOCOL,
    PREVIOUS_EVALUATION_RULES_PROTOCOL,
    lineage_action_seed,
    suite_fingerprint,
)
from tools.evaluation_turns import TurnRecords
from tools.report_paired_evaluation import holdout_plan, main, report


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
                "winner_players": json.dumps([result.index(max(result)) + 1]),
                "completion_reason": "20_points",
            }
            for owners, result in (
                (("current", "v9", "current"), scores),
                (("v9", "current", "v9"), swapped_scores),
            )
        ]

    def test_rules_protocol_keeps_history_descriptive_and_rejects_mixed_rules(self):
        historical = self.pair("first", [20, 4, 3], [3, 20, 4])
        modern = [
            {**row, "evaluation_rules_protocol": CURRENT_EVALUATION_RULES_PROTOCOL}
            for row in historical
        ]
        old = report(historical, "v9", "T0")
        current = report(modern, "v9", "T0")
        self.assertEqual(old.pop("evaluation_rules_protocol"), HISTORICAL_EVALUATION_RULES_PROTOCOL)
        self.assertEqual(
            current.pop("evaluation_rules_protocol"), CURRENT_EVALUATION_RULES_PROTOCOL
        )
        self.assertEqual(old, current)
        previous = [
            {**row, "evaluation_rules_protocol": PREVIOUS_EVALUATION_RULES_PROTOCOL}
            for row in historical
        ]
        prior = report(previous, "v9", "T0")
        self.assertEqual(prior.pop("evaluation_rules_protocol"), PREVIOUS_EVALUATION_RULES_PROTOCOL)
        self.assertEqual(prior, current)
        pre_alias = [
            {**row, "evaluation_rules_protocol": GREEN_CITY_TRIBUTE_EVALUATION_RULES_PROTOCOL}
            for row in historical
        ]
        old_selection = report(pre_alias, "v9", "T0")
        self.assertEqual(
            old_selection.pop("evaluation_rules_protocol"),
            GREEN_CITY_TRIBUTE_EVALUATION_RULES_PROTOCOL,
        )
        self.assertEqual(old_selection, current)
        with self.assertRaisesRegex(ValueError, "different evaluation rules protocols"):
            report(pre_alias[:1] + modern[1:], "v9", "T0")
        with self.assertRaisesRegex(ValueError, "different evaluation rules protocols"):
            report(previous[:1] + modern[1:], "v9", "T0")
        with self.assertRaisesRegex(ValueError, "different evaluation rules protocols"):
            report(previous, "v9", "T0", rules_protocol=CURRENT_EVALUATION_RULES_PROTOCOL)
        with self.assertRaisesRegex(ValueError, "different evaluation rules protocols"):
            report(historical[:1] + modern[1:], "v9", "T0")
        with self.assertRaisesRegex(ValueError, "different evaluation rules protocols"):
            report(historical, "v9", "T0", rules_protocol=CURRENT_EVALUATION_RULES_PROTOCOL)
        with self.assertRaisesRegex(ValueError, "Unknown evaluation rules protocol"):
            report([{**historical[0], "evaluation_rules_protocol": ""}], "v9", "T0")

    def test_cli_rejects_non_mapping_run_config(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            details = root / "game_details.csv"
            details.write_text("", encoding="utf-8")
            for invalid in ("[]", "1", "null"):
                with self.subTest(invalid=invalid):
                    (root / "run_config.json").write_text(invalid, encoding="utf-8")
                    with (
                        redirect_stderr(StringIO()) as stderr,
                        self.assertRaises(SystemExit) as exit_info,
                    ):
                        main([str(details), "--archive", "v9", "--mode", "T0"])
                    self.assertEqual(exit_info.exception.code, 2)
                    self.assertIn("Invalid evaluation rules protocol record", stderr.getvalue())

    def test_plain_report_rejects_mixed_current_models(self):
        first = self.pair("first", [20, 4, 3], [3, 20, 4])
        second = self.pair("second", [4, 20, 3], [20, 4, 3])
        for row in second:
            row["current_model"] = "different"
            owners = json.loads(row["seat_ownership"])
            row["seat_ownership"] = json.dumps(
                ["different" if owner == "current" else owner for owner in owners]
            )
        self.assertEqual(report(first, "v9", "T0")["mean_current_win_share"], 1)
        self.assertEqual(report(second, "v9", "T0")["mean_current_win_share"], 0)
        with self.assertRaisesRegex(ValueError, "identify one current model"):
            report(first + second, "v9", "T0")

    def test_midrank_and_margin_weight_mirrors_equally(self):
        rows = self.pair("first", [12, 12, 6], [9, 21, 15])
        actual = report(rows, "v9", "T0")
        self.assertEqual(actual["complete_pairs"], 1)
        self.assertEqual(actual["mean_score_margin_per_seat"], 3)
        self.assertEqual(actual["mean_current_normalized_score_rank"], 0.6875)
        self.assertEqual(actual["mean_current_win_share"], 1)

    def test_win_share_splits_ties_and_weights_mirrors_equally(self):
        rows = self.pair("tied", [12, 12, 12], [9, 21, 15])
        rows[0]["winner_players"] = "[1, 2, 3]"
        rows[1]["winner_players"] = "[2]"
        self.assertAlmostEqual(report(rows, "v9", "T0")["mean_current_win_share"], 5 / 6)

    def test_win_share_interval_preserves_fixture_weights_and_row_order(self):
        rows = []
        for name, seed, board, win in (
            ("a", 1, 1, True),
            ("b", 2, 1, False),
            ("c", 3, 2, True),
            ("d", 4, 2, True),
            ("e", 5, 2, True),
        ):
            pair = (
                self.pair(name, [20, 4, 3], [3, 20, 4])
                if win
                else self.pair(name, [4, 20, 3], [20, 4, 3])
            )
            for row in pair:
                row.update(state_seed=str(seed), map=str(board))
            rows.extend(pair)
        result = report(rows, "v9", "T0")
        self.assertEqual(result["mean_current_win_share"], 0.8)
        self.assertAlmostEqual(result["current_win_share_minus_neutral"], 0.3)
        self.assertEqual(result["win_share_interval_basis"], "available_completed_pairs")
        self.assertEqual(result["current_win_share_95_percent_interval"], [0.6, 1.0])
        self.assertEqual(
            report(rows[::-1], "v9", "T0")["current_win_share_95_percent_interval"],
            result["current_win_share_95_percent_interval"],
        )

    def test_interval_rejects_insufficient_or_unknown_seed_clusters(self):
        first = self.pair("a", [20, 4, 3], [3, 20, 4])
        second = self.pair("b", [4, 20, 3], [20, 4, 3])
        for seed in ("42", "", "unknown"):
            for row in second:
                row["state_seed"] = seed
            self.assertIsNone(
                report(first + second, "v9", "T0")["current_win_share_95_percent_interval"]
            )
        for row in second:
            row["state_seed"] = "43"
        incomplete = self.pair("c", [4, 20, 3], [20, 4, 3])
        for row in incomplete:
            row["state_seed"] = "44"
        incomplete[1]["completion_reason"] = "action_limit"
        self.assertEqual(
            report(first + second + incomplete, "v9", "T0")[
                "current_win_share_95_percent_interval"
            ],
            [0.0, 1.0],
        )

    def test_interval_resamples_shared_seed_as_one_cluster(self):
        first = self.pair("a", [20, 4, 3], [3, 20, 4])
        second = self.pair("b", [4, 20, 3], [20, 4, 3])
        third = self.pair("c", [4, 20, 3], [20, 4, 3])
        for row in third:
            row["state_seed"] = "43"
        rows = first + second + third
        result = report(rows, "v9", "T0")
        self.assertAlmostEqual(result["mean_current_win_share"], 1 / 3)
        self.assertEqual(result["current_win_share_95_percent_interval"], [0.0, 0.5])
        for row in third:
            row["map"] = "2"
        self.assertIsNone(report(rows, "v9", "T0")["current_win_share_95_percent_interval"])

    def test_interval_unavailable_if_resampled_outcomes_are_constant(self):
        first = self.pair("a", [20, 4, 3], [3, 20, 4])
        second = self.pair("b", [20, 4, 3], [3, 20, 4])
        for row in second:
            row["state_seed"] = "43"
        result = report(first + second, "v9", "T0")
        self.assertEqual(result["mean_current_win_share"], 1.0)
        self.assertIsNone(result["current_win_share_95_percent_interval"])

    def test_interval_unavailable_for_uniform_fractional_credit_with_unequal_clusters(self):
        rows = []
        for seed, count in ((1, 1), (2, 5), (3, 10)):
            for fixture in range(count):
                pair = self.pair(f"{seed}-{fixture}", [12, 12, 12], [20, 4, 3])
                pair[0]["winner_players"] = "[1, 2, 3]"
                for row in pair:
                    row["state_seed"] = str(seed)
                rows.extend(pair)
        result = report(rows, "v9", "T0")
        self.assertAlmostEqual(result["mean_current_win_share"], 1 / 3)
        self.assertIsNone(result["current_win_share_95_percent_interval"])

    def test_seat_breakdown_uses_verified_mirrors_and_shared_win_credit(self):
        complete = self.pair("tied", [12, 12, 12], [9, 21, 15])
        complete[0]["winner_players"] = "[1, 2, 3]"
        cutoff = self.pair("cutoff", [100, 10, 95], [2, 80, 3])
        cutoff[1]["completion_reason"] = "action_limit"
        expected = [
            {
                "seat": 1,
                "complete_pairs": 1,
                "mean_current_win_share": 1 / 3,
                "mean_archive_win_share": 0,
                "mean_current_score_margin": 3,
            },
            {
                "seat": 2,
                "complete_pairs": 1,
                "mean_current_win_share": 1,
                "mean_archive_win_share": 1 / 3,
                "mean_current_score_margin": 9,
            },
            {
                "seat": 3,
                "complete_pairs": 1,
                "mean_current_win_share": 1 / 3,
                "mean_archive_win_share": 0,
                "mean_current_score_margin": -3,
            },
        ]
        for rows in (complete + cutoff, cutoff[::-1] + complete[::-1]):
            self.assertEqual(report(rows, "v9", "T0")["by_seat_position"], expected)
        self.assertEqual(report(cutoff, "v9", "T0")["by_seat_position"], [])

    def test_rejects_invalid_winning_seats(self):
        for winners in ("[0]", "[4]", "[1, 1]", "[true]", '{"1": true}'):
            with self.subTest(winners=winners):
                rows = self.pair("invalid", [12, 12, 6], [9, 21, 15])
                rows[0]["winner_players"] = winners
                with self.assertRaisesRegex(ValueError, "distinct winning seat numbers"):
                    report(rows, "v9", "T0")

    def test_holdout_rejects_unknown_completion_even_with_plausible_winners(self):
        fixture = {
            "seed": 42,
            "map_num": 1,
            "player_count": 3,
            "evaluation_set": "fresh",
        }
        rows = self.pair("fresh", [12, 9, 6], [6, 19, 8])
        for row in rows:
            row.update(
                evaluation_set="fresh",
                scenario="",
                retry_count="0",
                action_seed=str(lineage_action_seed(42, 0)),
            )
        for reason in ("", "aborted_unknown", "20_points+error", "20_points+20_points"):
            with self.subTest(reason=reason):
                rows[1]["completion_reason"] = reason
                result = report(rows, "v9", "T0", expected={"fresh": fixture})
                self.assertFalse(result["coverage_complete"])
                self.assertEqual(result["complete_pairs"], 0)
                self.assertIsNone(result["mean_current_win_share"])
                self.assertEqual(
                    result["incomplete_pairs_by_reason"],
                    [{"reasons": ["unknown"], "pairs": 1, "states": ["fresh"]}],
                )
        for reason in ("normal", "bonus_markers_exhausted", "full_cities", "20_points+full_cities"):
            with self.subTest(reason=reason):
                rows[1]["completion_reason"] = reason
                result = report(rows, "v9", "T0", expected={"fresh": fixture})
                self.assertTrue(result["coverage_complete"])

    def test_turn_receipts_are_bound_to_mirrors_and_run_without_changing_csv(self):
        fixture = {"seed": 42, "map_num": 1, "player_count": 3, "evaluation_set": "fresh"}

        def pair(name):
            rows = self.pair(name, [12, 9, 6], [6, 19, 8])
            for row in rows:
                row.update(
                    evaluation_set="fresh",
                    scenario="",
                    retry_count="0",
                    action_seed=str(lineage_action_seed(42, 0)),
                    action_count=12,
                )
            return rows

        known = pair("known")
        unknown = pair("unknown")
        cutoff = pair("cutoff")
        cutoff[1].update(completion_reason="action_limit", winner_players="[]")

        def trajectory(start, end, terminal):
            return SimpleNamespace(turn_numbers=(start, end), terminal_turn=terminal)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run_config.json").write_text("{}", encoding="utf-8")
            discovery = root / "model_discovery.csv"
            discovery.write_text("model,model_hash\ncurrent,original\n", encoding="utf-8")
            records = TurnRecords.from_run(root, create=True)
            self.assertEqual(TurnRecords.from_run(root, create=True), records)
            known_trajectories = (trajectory(8, 8, True), trajectory(8, 13, True))
            records.write_pair(known, known_trajectories)
            records.write_pair(cutoff, (trajectory(8, 8, True), trajectory(8, 10, False)))
            path = root / "game_details.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=tuple(known[0]))
                writer.writeheader()
                writer.writerows(known + unknown + cutoff)
            before = path.read_bytes()
            with path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            actual = report(rows[::-1], "v9", "T0", turn_records=records)
            self.assertEqual(
                actual["completed_pair_turns"],
                {
                    "games_with_recorded_turns": 2,
                    "mean_completed_handoffs": 2.5,
                    "median_completed_handoffs": 2.5,
                    "max_completed_handoffs": 5,
                    "terminal_turns": 2,
                    "mean_turns_including_terminal": 3.5,
                    "median_turns_including_terminal": 3.5,
                    "max_turns_including_terminal": 6,
                },
            )
            self.assertEqual(actual["recorded_timeout_turns"]["mean_completed_handoffs"], 2)
            self.assertEqual(actual["recorded_timeout_turns"]["terminal_turns"], 0)
            self.assertIsNone(report(unknown, "v9", "T0")["completed_pair_turns"]["terminal_turns"])
            locked = report(
                known + unknown,
                "v9",
                "T0",
                expected={"known": fixture, "unknown": fixture},
                turn_records=records,
            )
            self.assertTrue(locked["coverage_complete"])
            self.assertIsNone(locked["completed_pair_turns"]["mean_completed_handoffs"])
            self.assertIsNone(records.read_pair([{**known[0], "action_count": 13}, known[1]]))
            self.assertEqual(path.read_bytes(), before)

            # Same config, model names, hashes and rows are not a second run's identity.
            other = root / "other"
            (other / "turn_records").mkdir(parents=True)
            for filename in ("run_config.json", "model_discovery.csv"):
                (other / filename).write_bytes((root / filename).read_bytes())
            for receipt in records.directory.iterdir():
                (other / "turn_records" / receipt.name).write_bytes(receipt.read_bytes())
            self.assertIsNone(TurnRecords.from_run(other).read_pair(known))
            with (
                patch(
                    "tools.evaluation_turns.os.link", side_effect=OSError("nonce publish failed")
                ),
                self.assertRaisesRegex(OSError, "nonce publish failed"),
            ):
                TurnRecords.from_run(other, create=True)
            self.assertFalse((other / "turn_receipt_run_nonce").exists())
            foreign = TurnRecords.from_run(other, create=True)
            self.assertNotEqual(foreign.run_sha256, records.run_sha256)
            with self.assertRaisesRegex(ValueError, "does not match the run"):
                foreign.read_pair(known)

            # A crash can leave a receipt before its CSV rows are committed.
            # Recollecting the exact rows must invalidate it even if no new receipt can be made.
            records.write_pair(known, (SimpleNamespace(turn_numbers=None), known_trajectories[1]))
            self.assertIsNone(records.read_pair(known))
            records.write_pair(known, known_trajectories)
            with (
                patch(
                    "tools.evaluation_turns.tempfile.NamedTemporaryFile",
                    side_effect=OSError("cannot write receipt"),
                ),
                self.assertRaisesRegex(OSError, "cannot write receipt"),
            ):
                records.write_pair(known, known_trajectories)
            self.assertIsNone(records.read_pair(known))
            records.write_pair(known, known_trajectories)
            with (
                patch("tools.evaluation_turns.Path.unlink", side_effect=PermissionError("denied")),
                self.assertRaisesRegex(RuntimeError, "Cannot invalidate prior"),
            ):
                records.write_pair(known, known_trajectories)
            self.assertIsNotNone(records.read_pair(known))
            TurnRecords(records.directory, None).write_pair(known, known_trajectories)
            self.assertIsNone(records.read_pair(known))
            records.write_pair(known, known_trajectories)
            discovery.write_text("model,model_hash\ncurrent,other\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match the run"):
                TurnRecords.from_run(root).read_pair(known)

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

    def test_cli_counts_each_incomplete_pair_once_with_all_observed_reasons(self):
        def pair(state):
            return self.pair(state, [12, 12, 6], [9, 21, 15])

        rows = pair("complete")
        for state, reasons in (
            ("dead-end", ["engine_dead_end", "engine_dead_end"]),
            ("replacement", ["no_replacement_route", "20_points"]),
            ("mixed", ["action_limit", "engine_dead_end"]),
            ("unexplained", ["unknown prior error", "20_points"]),
            ("missing", ["action_limit"]),
        ):
            mirrors = pair(state)[: len(reasons)]
            for row, reason in zip(mirrors, reasons, strict=True):
                if reason != "20_points":
                    row.update(completion_reason=reason, winner_players="[]")
            rows.extend(mirrors)

        with TemporaryDirectory() as directory:
            details = Path(directory) / "game_details.csv"
            with details.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=tuple(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            output = StringIO()
            with redirect_stdout(output):
                main([str(details), "--archive", "v9", "--mode", "T0"])
            result = json.loads(output.getvalue())

        self.assertEqual(result["complete_pairs"], 1)
        self.assertEqual(result["mean_score_margin_per_seat"], 3)
        self.assertEqual(
            result["incomplete_pairs_by_reason"],
            [
                {"reasons": ["action_limit", "engine_dead_end"], "pairs": 1, "states": ["mixed"]},
                {"reasons": ["action_limit", "missing_mirror"], "pairs": 1, "states": ["missing"]},
                {"reasons": ["engine_dead_end"], "pairs": 1, "states": ["dead-end"]},
                {"reasons": ["no_replacement_route"], "pairs": 1, "states": ["replacement"]},
                {"reasons": ["unknown"], "pairs": 1, "states": ["unexplained"]},
            ],
        )

    def test_incomplete_reasons_do_not_depend_on_mirror_order(self):
        rows = self.pair("cutoff", [12, 12, 6], [9, 21, 15])
        rows[0].update(completion_reason="action_limit", winner_players="[]")
        rows[1]["winner_players"] = "not valid JSON"
        expected = [{"reasons": ["action_limit", "unknown"], "pairs": 1, "states": ["cutoff"]}]
        for pair in (rows, rows[::-1]):
            self.assertEqual(report(pair, "v9", "T0")["incomplete_pairs_by_reason"], expected)

    def test_completed_lengths_exclude_both_mirrors_of_timeout(self):
        complete = self.pair("complete", [12, 12, 6], [9, 21, 15])
        complete[0]["action_count"] = "11"
        complete[1]["action_count"] = "23"
        timeout = self.pair("timeout", [12, 12, 6], [9, 21, 15])
        timeout[0]["action_count"] = "50"
        timeout[1].update(action_count="10000", completion_reason="action_limit")
        older = self.pair("older", [12, 12, 6], [9, 21, 15])
        older[0]["action_count"] = "99"

        result = report(complete + timeout + older, "v9", "T0")
        self.assertEqual(result["complete_pairs"], 2)
        self.assertEqual(
            result["completed_pair_game_length"],
            {
                "games_with_recorded_length": 2,
                "mean_interactions": 17,
                "median_interactions": 17,
                "max_interactions": 23,
            },
        )
        self.assertEqual(
            result["recorded_timeout_length"],
            {
                "games_with_recorded_length": 1,
                "mean_interactions": 10000,
                "median_interactions": 10000,
                "max_interactions": 10000,
            },
        )
        old_report = report(older, "v9", "T0")["completed_pair_game_length"]
        self.assertEqual(old_report["games_with_recorded_length"], 0)
        self.assertIsNone(old_report["mean_interactions"])

    def test_breakdown_shows_margins_and_incomplete_pair_counts(self):
        first = self.pair("first", [12, 12, 6], [9, 21, 15])
        second = self.pair("second", [5, 5, 5], [5, 5, 5])
        for row in second:
            row["map"] = "2"
        partial = self.pair("partial", [99, 10, 95], [2, 80, 3])[:1]
        actual = report(first + second + partial, "v9", "T0")
        self.assertEqual(
            actual["by_map_and_player_count"],
            [
                {
                    "map": 1,
                    "player_count": 3,
                    "recorded_pairs": 2,
                    "complete_pairs": 1,
                    "mean_score_margin_per_seat": 3,
                },
                {
                    "map": 2,
                    "player_count": 3,
                    "recorded_pairs": 1,
                    "complete_pairs": 1,
                    "mean_score_margin_per_seat": 0,
                },
            ],
        )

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

    def test_cli_rejects_a_reported_winner_below_the_highest_score(self):
        rows = self.pair("wrong-winner", [12, 12, 6], [9, 21, 15])
        rows[1]["winner_players"] = "[1]"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "game_details.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=tuple(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with (
                redirect_stdout(StringIO()) as output,
                redirect_stderr(StringIO()) as error,
                self.assertRaises(SystemExit) as refused,
            ):
                main([str(path), "--archive", "v9", "--mode", "T0"])
        self.assertEqual(refused.exception.code, 2)
        self.assertEqual(output.getvalue(), "")
        self.assertIn("wrong-winner: a reported winner has fewer", error.getvalue())

    def holdout_files(self, root):
        entries = []
        for i, (map_num, count) in enumerate(
            ((m, n) for m in (1, 2, 3) for n in (3, 4, 5)), start=42
        ):
            name = f"fixture-{i}"
            entry = {
                "name": name,
                "seed": i,
                "map_num": map_num,
                "player_count": count,
                "evaluation_set": "fresh",
                "save_file": f"{name}.hansa",
                "metadata_file": f"{name}.json",
            }
            entries.append(entry)
            (root / entry["save_file"]).write_bytes(f"trusted-fixture-{i}".encode())
            (root / entry["metadata_file"]).write_text("{}", encoding="utf-8")
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps(entries), encoding="utf-8")

        monitoring = root / "monitoring.json"
        (root / "monitor.hansa").write_bytes(b"monitoring position")
        (root / "monitor.json").write_text("{}", encoding="utf-8")
        monitoring.write_text(
            json.dumps(
                [
                    {
                        **entries[0],
                        "name": "monitor",
                        "seed": 1000000000,
                        "save_file": "monitor.hansa",
                        "metadata_file": "monitor.json",
                    }
                ]
            ),
            encoding="utf-8",
        )

        # Recreate the persistent hash independently of the report helper.
        fingerprints = b"".join(
            hashlib.sha256((root / entry[key]).read_bytes()).digest()
            for entry in entries
            for key in ("save_file", "metadata_file")
        )
        fingerprint = hashlib.sha256(
            json.dumps(entries, sort_keys=True).encode() + fingerprints
        ).hexdigest()
        config = root / "run_config.json"
        config.write_text(
            json.dumps(
                {
                    "evaluation_suite_sha256": fingerprint,
                    "head_to_head_limit": None,
                }
            ),
            encoding="utf-8",
        )
        return manifest, monitoring, config

    def test_manifest_phase_coverage_distinguishes_legacy_fresh_and_complete_plans(self):
        for phases, missing_count in (
            (("",), 18),
            (("fresh_game",), 9),
            (("fresh_game", "played_midgame"), 0),
        ):
            with self.subTest(phases=phases):
                expected = {}
                for board in range(1, 4):
                    for seats in range(3, 6):
                        for phase in phases:
                            name = f"{board}-{seats}-{phase}"
                            expected[name] = {
                                "name": name,
                                "map_num": board,
                                "player_count": seats,
                                "scenario": phase,
                            }
                actual = report([], "v9", "T0", expected=expected)
                self.assertFalse(actual["coverage_complete"])
                coverage = actual["manifest_phase_coverage"]
                self.assertEqual(coverage["complete"], missing_count == 0)
                self.assertEqual(len(coverage["missing"]), missing_count)
                unlabeled = sorted(expected) if phases == ("",) else []
                self.assertEqual(coverage["unlabeled_states"], unlabeled)
                if phases == ("fresh_game",):
                    missing_phases = {item["scenario"] for item in coverage["missing"]}
                    self.assertEqual(missing_phases, {"played_midgame"})

    def test_holdout_metrics_require_all_expected_matched_pairs(self):
        with TemporaryDirectory() as directory:
            expected = holdout_plan(*self.holdout_files(Path(directory)))
        rows = []
        for name, entry in expected.items():
            pair = self.pair(name, [12, 12, 6], [9, 21, 15])
            ownership = [
                ["current" if i % 2 == 0 else "v9" for i in range(entry["player_count"])],
                ["v9" if i % 2 == 0 else "current" for i in range(entry["player_count"])],
            ]
            for row, owners in zip(pair, ownership, strict=True):
                row.update(
                    state_seed=str(entry["seed"]),
                    action_seed=str(lineage_action_seed(entry["seed"], 1)),
                    retry_count="1",
                    scenario="",
                    evaluation_set="fresh",
                    map=str(entry["map_num"]),
                    player_count=str(entry["player_count"]),
                    seat_ownership=json.dumps(owners),
                    final_scores=json.dumps([10] * len(owners)),
                    winner_players="[1]",
                    action_count="33",
                )
            rows.extend(pair)
        actual = report(rows, "v9", "T0", expected=expected)
        self.assertTrue(actual["coverage_complete"])
        self.assertFalse(actual["manifest_phase_coverage"]["complete"])
        self.assertEqual(actual["manifest_phase_coverage"]["unlabeled_states"], sorted(expected))
        self.assertEqual(actual["expected_pairs"], 9)
        self.assertEqual(len(actual["by_map_and_player_count"]), 9)
        self.assertEqual(
            [(row["seat"], row["complete_pairs"]) for row in actual["by_seat_position"]],
            [(1, 9), (2, 9), (3, 9), (4, 6), (5, 3)],
        )
        self.assertEqual(actual["mean_score_margin_per_seat"], 0)
        self.assertEqual(actual["completed_pair_game_length"]["mean_interactions"], 33)
        mixed = rows[:-2] + [{**row, "current_model": "other"} for row in rows[-2:]]
        with self.assertRaisesRegex(ValueError, "one current model"):
            report(mixed, "v9", "T0", expected=expected)
        missing = report(rows[:-2], "v9", "T0", expected=expected)
        self.assertFalse(missing["coverage_complete"])
        self.assertEqual(
            missing["incomplete_pairs_by_reason"],
            [{"reasons": ["not_recorded"], "pairs": 1, "states": [rows[-1]["evaluation_state"]]}],
        )
        self.assertEqual(missing["missing_states"], ["fixture-50"])
        self.assertIsNone(missing["mean_score_margin_per_seat"])
        self.assertIsNone(missing["mean_current_win_share"])
        self.assertIsNone(missing["current_win_share_95_percent_interval"])
        self.assertEqual(missing["win_share_interval_basis"], "verified_holdout")
        for row in missing["by_seat_position"]:
            self.assertIsNone(row["mean_current_win_share"])
            self.assertIsNone(row["mean_archive_win_share"])
            self.assertIsNone(row["mean_current_score_margin"])
        self.assertIsNone(missing["completed_pair_game_length"]["mean_interactions"])
        breakdown = missing["by_map_and_player_count"]
        self.assertTrue(all(row["mean_score_margin_per_seat"] is None for row in breakdown))
        self.assertEqual(breakdown[-1]["expected_pairs"], 1)
        self.assertEqual(breakdown[-1]["recorded_pairs"], 0)
        self.assertEqual(actual["mean_current_win_share"], 0.5)
        self.assertIsNone(actual["current_win_share_95_percent_interval"])
        wrong_scenario = rows[:-1] + [{**rows[-1], "scenario": "wrong scenario"}]
        with self.assertRaisesRegex(ValueError, "does not match its holdout fixture"):
            report(wrong_scenario, "v9", "T0", expected=expected)
        rows[-1]["state_seed"] = "51"
        with self.assertRaisesRegex(ValueError, "does not match its holdout fixture"):
            report(rows, "v9", "T0", expected=expected)

    def test_holdout_accepts_real_lineage_fingerprint_with_legacy_evaluation_set(self):
        from tools.evaluate_model_lineage import _lineage_run_config, load_evaluation_manifest

        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, monitoring, config = self.holdout_files(root)
            entries = json.loads(manifest.read_text(encoding="utf-8"))
            entries[0].pop("evaluation_set")
            ignored = {**entries[1], "evaluation_set": "retired", "save_file": "absent.hansa"}
            manifest.write_text(json.dumps([*entries, ignored]), encoding="utf-8")
            settings = _lineage_run_config(
                root,
                load_evaluation_manifest(root),
                evaluation_rotation=0,
                standard_limit=None,
                head_to_head_limit=None,
            )
            config.write_text(json.dumps(settings), encoding="utf-8")
            expected = holdout_plan(manifest, monitoring, config)

        pair = self.pair(entries[0]["name"], [12, 12, 6], [9, 21, 15])
        for row in pair:
            row.update(
                evaluation_set="mid_late_end",
                scenario="",
                retry_count="0",
                action_seed=str(lineage_action_seed(entries[0]["seed"], 0)),
                evaluation_rules_protocol=CURRENT_EVALUATION_RULES_PROTOCOL,
            )
        actual = report(pair, "v9", "T0", expected=expected)
        self.assertEqual(actual["complete_pairs"], 1)
        self.assertEqual(actual["expected_pairs"], 9)
        self.assertIsNone(actual["mean_score_margin_per_seat"])

    def test_holdout_rejects_a_pinned_synthetic_endgame_in_every_stratum(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, monitoring, config = self.holdout_files(root)
            self.assertEqual(len(holdout_plan(manifest, monitoring, config)), 9)
            entries = json.loads(manifest.read_text(encoding="utf-8"))
            for entry in entries:
                entry.update(
                    evaluation_set="mid_late_end",
                    scenario="endgame",
                    setup_seed=entry["seed"],
                    starting_seat=1,
                )
            manifest.write_text(json.dumps(entries), encoding="utf-8")
            settings = json.loads(config.read_text(encoding="utf-8"))
            settings["evaluation_suite_sha256"] = suite_fingerprint(root, entries)[0]
            config.write_text(json.dumps(settings), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "locked endgame report"):
                holdout_plan(manifest, monitoring, config)

    def test_holdout_rejects_monitoring_overlap_and_changed_suite_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, monitoring, config = self.holdout_files(root)
            mixed = json.loads(monitoring.read_text(encoding="utf-8"))
            mixed[0]["seed"] = 42
            monitoring.write_text(json.dumps(mixed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disjoint"):
                holdout_plan(manifest, monitoring, config)
            mixed[0]["seed"] = 1000000000
            monitoring.write_text(json.dumps(mixed), encoding="utf-8")
            (root / "fixture-42.hansa").write_bytes(b"changed fixture")
            with self.assertRaisesRegex(ValueError, "exact holdout suite"):
                holdout_plan(manifest, monitoring, config)

    def test_holdout_rejects_reused_save_bytes_and_limited_lineage_run(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, monitoring, config = self.holdout_files(root)
            (root / "monitor.hansa").write_bytes((root / "fixture-42.hansa").read_bytes())
            with self.assertRaisesRegex(ValueError, "disjoint"):
                holdout_plan(manifest, monitoring, config)
            (root / "monitor.hansa").write_bytes(b"monitoring position")
            settings = json.loads(config.read_text(encoding="utf-8"))
            settings["head_to_head_limit"] = 5
            config.write_text(json.dumps(settings), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "limited head-to-head"):
                holdout_plan(manifest, monitoring, config)

    def test_verified_report_checks_actual_lineage_retry_and_seat_protocol(self):
        import torch

        from tools import evaluate_model_lineage as lineage
        from training.self_play import IncompleteGameError

        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, monitoring, config = self.holdout_files(root)
            expected = holdout_plan(manifest, monitoring, config)
            current = lineage.ModelArtifact("current", root / "current.pth", "current-hash")
            archive = lineage.ModelArtifact("v9", root / "archive.pth", "archive-hash")
            trajectory = SimpleNamespace(
                winner_indices=(0,),
                seat_tiers=(0, 0, 0),
                final_scores=(20, 12, 10),
                completion_reason="20_points",
                action_trace=(1, 2),
            )

            for mode, trainer in lineage.HEAD_TO_HEAD_TRAINERS.items():
                with (
                    self.subTest(mode=mode),
                    patch.object(
                        lineage,
                        "_load_frozen_model",
                        side_effect=(
                            torch.nn.Linear(1, 1),
                            torch.nn.Linear(1, 1),
                        ),
                    ),
                    patch.object(
                        trainer,
                        "collect_game",
                        side_effect=(
                            trajectory,
                            IncompleteGameError("retry the whole pair"),
                            trajectory,
                            trajectory,
                        ),
                    ) as play,
                ):
                    rows = lineage.evaluate_head_to_head_pair(
                        current,
                        archive,
                        manifest.parent,
                        selection_mode=mode,
                        limit=1,
                        progress_callback=None,
                    )
                    self.assertEqual(play.call_count, 4)
                    self.assertEqual({row["retry_count"] for row in rows}, {1})
                    self.assertEqual({row["action_seed"] for row in rows}, {1_000_000_050})
                    self.assertEqual(
                        report(rows, "v9", mode, expected=expected)["complete_pairs"], 1
                    )
                    self.assertEqual(
                        report(rows[:1], "v9", mode, expected=expected)["complete_pairs"], 0
                    )
                    for bad_rows in (
                        [{**row, "action_seed": 10} for row in rows],
                        [{**row, "retry_count": 3, "action_seed": 1_000_000_052} for row in rows],
                        [
                            {**rows[0], "seat_ownership": '["current", "current", "v9"]'},
                            {**rows[1], "seat_ownership": '["v9", "v9", "current"]'},
                        ],
                    ):
                        with self.assertRaisesRegex(ValueError, "holdout fixture"):
                            report(bad_rows, "v9", mode, expected=expected)
                        self.assertEqual(report(bad_rows, "v9", mode)["complete_pairs"], 1)

    def test_unmatched_seed_and_duplicate_mirror_do_not_produce_metrics(self):
        first, second = self.pair("first", [12, 12, 6], [9, 21, 15])
        for rows in ([first, first], [first, {**second, "action_seed": "101"}]):
            with self.assertRaises(ValueError):
                report(rows, "v9", "T0")


if __name__ == "__main__":
    unittest.main()
