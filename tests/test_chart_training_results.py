import csv
import json
from pathlib import Path
import tempfile
import unittest

from tools.chart_training_results import (
    DASHBOARD_SCRIPT,
    NORMAL_MOVE_CAPACITY_FIELDS,
    Series,
    _chart_ceiling,
    _evaluation_dashboard,
    _evaluation_records,
    _fresh_upgrade_trend,
    _latest_complete_evaluation_summary,
    _statistics,
    _tier_player_count_charts,
    build_dashboard,
    read_results,
)


class TrainingResultsChartTests(unittest.TestCase):
    def test_fresh_upgrade_chart_separates_table_sizes_batches_and_eval(self):
        fields = (
            "game#",
            "batch#",
            "run",
            "player_count",
            "tier_to_seat_assignments",
            "completion_reason",
            "earned_upgrades_by_seat",
        )

        def row(game, batch, run, n, total, reason="normal"):
            values = [[0] * 5 for _ in range(n)]
            if total is not None:
                for i in range(total):
                    values[i % n][(i // n) % 5] += 1
            return (
                game,
                batch,
                run,
                n,
                json.dumps(list(range(1, n + 1))),
                reason,
                json.dumps(values) if total is not None else "",
            )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(fields)
                writer.writerows(
                    (
                        row(1, 1008, "training_fresh", 3, 6),
                        row(2, 1008, "training_fresh_zero_epsilon", 3, 7),
                        row(3, 1008, "training_fresh", 4, 9),
                        row(4, 1008, "training_fresh", 5, 0),
                        row(5, 1008, "training_fresh", 5, None),
                        row(6, 1008, "evaluation_fresh", 3, 12),
                        row(7, 1008, "training_early", 3, 12),
                        row(8, 1008, "training_fresh", 3, 12, "action_limit"),
                        row(9, 1009, "training_fresh", 3, 3),
                        row(10, 1011, "training_fresh", 3, 15),
                        row(11, 1011, "training_fresh", 5, 9),
                    )
                )
            count, series, counts = read_results(path, 100)
            page = build_dashboard(count, series, counts, path)
        self.assertEqual(
            counts["fresh_earned_upgrade_batches"],
            {
                (1008, 3): {"games": 2, "upgrades": 13},
                (1008, 4): {"games": 1, "upgrades": 9},
                (1008, 5): {"games": 1, "upgrades": 0},
                (1009, 3): {"games": 1, "upgrades": 3},
                (1011, 3): {"games": 1, "upgrades": 15},
                (1011, 5): {"games": 1, "upgrades": 9},
            },
        )
        self.assertEqual(page.count('id="fresh-upgrades-by-player-count"'), 1)
        self.assertIn("Batch 1008: 3P — 2.17 upgrades/player (2 games)", page)
        self.assertIn("Batch 1008: 4P — 2.25 upgrades/player (1 games)", page)
        self.assertIn("Batch 1008: 5P — 0.00 upgrades/player (1 games)", page)
        self.assertIn("Batch 1011: 5P — 1.80 upgrades/player (1 games)", page)
        self.assertIn('class="fresh-upgrade-trend" data-player-count="3"', page)
        self.assertIn('class="fresh-upgrade-trend" data-player-count="5"', page)
        self.assertNotIn('class="fresh-upgrade-trend" data-player-count="4"', page)
        self.assertEqual(page.count('class="fresh-upgrade-point"'), 6)

    def test_fresh_upgrade_trend_is_least_squares_on_actual_batch_numbers(self):
        self.assertEqual(_fresh_upgrade_trend([(1008, 2.13, 15)]), ())
        trend = _fresh_upgrade_trend([(1008, 2, 15), (1010, 4, 2), (1013, 7, 3)])
        self.assertEqual(tuple(batch for batch, _ in trend), (1008, 1013))
        self.assertAlmostEqual(trend[0][1], 2)
        self.assertAlmostEqual(trend[-1][1], 7)
        trend = _fresh_upgrade_trend([(1008, 2, 5), (1009, 5, 5), (1010, 2, 5)])
        self.assertEqual(trend, ((1008, 3), (1010, 3)))

    def test_incomplete_training_rows_do_not_count_as_learned_games(self):
        fields = (
            "game#",
            "run_type",
            "run",
            "completion_reason",
            "player_count",
            "tier_to_seat_assignments",
            "winner_tier",
            "final_player_scores",
            "latest_loss",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(fields)
                writer.writerows(
                    (
                        (1, "training", "", "", 3, "[1,3,5]", "[1]", "[20,10,8]", 0.25),
                        (2, "training_timeout", "", "", 3, "[1,3,5]", "[]", "[19,18,2]", 1),
                        (
                            3,
                            "",
                            "training_fresh",
                            "action_limit",
                            3,
                            "[1,3,5]",
                            "[]",
                            "[17,15,2]",
                            1,
                        ),
                        (
                            4,
                            "",
                            "training_fresh",
                            "20_points",
                            3,
                            "[1,3,5]",
                            "[3]",
                            "[11,20,8]",
                            0.125,
                        ),
                    )
                )
            _, series, counts = read_results(path, 12)
        self.assertEqual(counts["run_type"]["training"], 2)
        self.assertEqual(counts["completion_reason"]["action_limit"], 2)
        self.assertEqual(counts["tier_games"]["1"], 2)
        self.assertEqual(counts["tier_score_total_by_player_count"][("3", "1")], 31)
        self.assertEqual(series["latest_loss", "training"].points, [(1.0, 0.25), (2.0, 0.125)])

    def test_loss_statistics_use_whole_numbers_except_percentage_change(self):
        summary = _statistics(((1, 1000.25), (2, 2000.75)))

        self.assertIn("<span>1,500</span>", summary)
        self.assertNotIn("1,500.50", summary)
        self.assertIn("<span>100.0%</span>", summary)

    def test_loss_charts_keep_history_and_group_only_the_visible_window(self):
        series = Series(max_points=10)
        for game_number in range(1, 26):
            series.add(game_number, game_number * 2)

        self.assertEqual(len(series.points), 25)
        self.assertIn("const MAX_VISIBLE_GROUPS = 750", DASHBOARD_SCRIPT)
        self.assertIn(
            "const groupSize = Math.ceil(points.length / MAX_VISIBLE_GROUPS)", DASHBOARD_SCRIPT
        )
        self.assertIn("minimum: Math.min(...values)", DASHBOARD_SCRIPT)
        self.assertIn("maximum: Math.max(...values)", DASHBOARD_SCRIPT)
        self.assertIn("data.median.filter", DASHBOARD_SCRIPT)

    def test_chart_ceiling_adds_rounded_headroom(self):
        self.assertEqual(_chart_ceiling(31, 10, minimum=40, maximum=100), 40)
        self.assertEqual(_chart_ceiling(54, 10, minimum=40, maximum=100), 60)
        self.assertEqual(_chart_ceiling(100, 10, minimum=40, maximum=100), 100)
        self.assertEqual(_chart_ceiling(40, 5, minimum=5), 45)

    def test_latest_complete_evaluation_summary_uses_summed_window_ratios(self):
        records = []
        movement_fields = (
            "spent_action_count",
            "full_effective_capacity_moves",
            "under_effective_capacity_moves",
            *(f"normal_move_effective_capacity_{capacity}_moves" for capacity in range(2, 6)),
            *(f"normal_move_capacity_{capacity}_moved_{capacity}" for capacity in range(2, 6)),
        )
        for batch in range(1, 14):
            large_denominator = batch == 3
            movement_totals = {
                "spent_action_count": 100 if large_denominator else 10,
                "full_effective_capacity_moves": 1,
                "under_effective_capacity_moves": 9 if large_denominator else 0,
            }
            for capacity in range(2, 6):
                movement_totals[f"normal_move_effective_capacity_{capacity}_moves"] = (
                    10 if large_denominator else 1
                )
                movement_totals[f"normal_move_capacity_{capacity}_moved_{capacity}"] = (
                    9 if large_denominator else 0
                )
            records.append(
                {
                    "map": "1",
                    "players": "3",
                    "batch": batch,
                    "games": 1,
                    "expected": 2 if batch == 13 else 1,
                    "timeouts": int(batch == 3),
                    "tierGames": {"1": 1},
                    "tierWins": {"1": int(batch == 3)},
                    "movementTotals": movement_totals,
                    "movementGames": dict.fromkeys(movement_fields, 1),
                }
            )

        summary = _latest_complete_evaluation_summary(records)

        self.assertEqual(summary["batchCount"], 10)
        self.assertEqual((summary["firstBatch"], summary["lastBatch"]), (3, 12))
        self.assertAlmostEqual(summary["tierOneWinShare"], 0.1)
        self.assertAlmostEqual(summary["averagePaidActions"], 19.0)
        self.assertAlmostEqual(summary["interactionLimitRate"], 0.1)
        self.assertAlmostEqual(summary["underCapacityMoveRate"], 9 / 19)
        for capacity in range(2, 6):
            self.assertAlmostEqual(summary[f"move{capacity}FullCapacityRate"], 9 / 19)

    def test_paid_action_summary_requires_coverage_including_incomplete_games(self):
        common = {
            "run": "evaluation_fresh",
            "map": 1,
            "player_count": 3,
            "evaluation_suite_size": 2,
        }
        rows = (
            dict(
                common,
                **{"game#": 1, "batch#": 1},
                completion_reason="20_points",
                spent_action_count=30,
                move_action_count=20,
                pointless_normal_move_workflows=2,
            ),
            dict(
                common,
                **{"game#": 2, "batch#": 1},
                completion_reason="action_limit",
                move_action_count=800,
                pointless_normal_move_workflows=80,
            ),
            dict(
                common,
                **{"game#": 3, "batch#": 3},
                completion_reason="20_points",
                spent_action_count=50,
                move_action_count=40,
                pointless_normal_move_workflows=4,
                starting_turn=1,
                ending_turn=10,
                turn_count=10,
            ),
            dict(
                common,
                **{"game#": 4, "batch#": 3},
                completion_reason="action_limit",
                spent_action_count=100,
                move_action_count=80,
                pointless_normal_move_workflows=20,
                starting_turn=1,
                ending_turn=101,
                turn_count=100,
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(
                    output, fieldnames=list(dict.fromkeys(key for row in rows for key in row))
                )
                writer.writeheader()
                writer.writerows(rows)
            _, _, counts = read_results(path, 100)
        records = _evaluation_records(counts["fresh_evaluation_map_player_batches"])
        summary = _latest_complete_evaluation_summary(records)
        self.assertEqual(summary["gameCount"], 4)
        self.assertIsNone(summary["averagePaidActions"])
        self.assertAlmostEqual(summary["interactionLimitRate"], 0.5)
        latest = _latest_complete_evaluation_summary(records, limit=1)
        self.assertEqual(latest["averagePaidActions"], 75)
        first, last = records
        self.assertEqual((first["batch"], last["batch"]), (1, 3))
        self.assertEqual(first["turnGames"], 0)
        self.assertEqual((last["turnGames"], last["turnTotal"]), (1, 10))
        self.assertEqual(last["movementTotals"]["pointless_normal_move_workflows"], 24)
        self.assertEqual(last["movementTotals"]["move_action_count"], 120)
        self.assertIn(
            "Counts observed actions in all recorded games, including incomplete games.",
            DASHBOARD_SCRIPT,
        )
        self.assertIn(
            "All matching latest-batch evaluation games completed normally.", DASHBOARD_SCRIPT
        )

    def test_generated_evaluation_version_stays_separate_after_csv_append(self):
        fields = (
            "game#",
            "batch#",
            "run",
            "map",
            "player_count",
            "completed",
            "completion_reason",
            "evaluation_suite_size",
            "evaluation_suite_version",
            "spent_action_count",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(fields)
                writer.writerows(
                    (
                        (1, 1, "evaluation_mid_late_end", 1, 3, True, "normal", 2, "", 10),
                        (2, 1, "evaluation_mid_late_end", 2, 4, True, "normal", 2, 1, 20),
                    )
                )
            with path.open("a", newline="", encoding="utf-8") as output:
                csv.writer(output).writerows(
                    (
                        (3, 2, "evaluation_mid_late_end", 1, 3, True, "normal", 2, 0, 30),
                        (4, 2, "evaluation_mid_late_end", 2, 4, False, "action_limit", 2, 0, 1000),
                        (5, 3, "evaluation_mid_late_end", 2, 4, True, "normal", 2, 0, 40),
                    )
                )
            rows, _, counts = read_results(path, 100)

        self.assertEqual(rows, 5)
        self.assertEqual(counts["current_evaluation_suite_version"], 1)
        versions = counts["evaluation_versions"]
        self.assertEqual(set(versions), {0, 1})
        fixed = _latest_complete_evaluation_summary(
            _evaluation_records(versions[1]["map_player_batches"]), "2", "4"
        )
        generated = _latest_complete_evaluation_summary(
            _evaluation_records(versions[0]["map_player_batches"]), "2", "4"
        )
        self.assertEqual((fixed["firstBatch"], fixed["lastBatch"]), (1, 1))
        self.assertEqual((generated["firstBatch"], generated["lastBatch"]), (2, 2))
        self.assertEqual(fixed["averagePaidActions"], 20)
        self.assertEqual(generated["averagePaidActions"], 1000)
        self.assertEqual(generated["interactionLimitRate"], 1.0)

    def test_movement_ratios_require_matching_coverage_and_distinguish_legacy_bonus(self):
        common = {
            "batch#": 1,
            "run_type": "evaluation",
            "player_count": 3,
            "completion_reason": "20_points",
            "evaluation_suite_size": 5,
        }
        rows = (
            dict(
                common,
                map=1,
                normal_move_capacity_2_moved_2=9,
                under_effective_capacity_moves=5,
                pointless_move_workflows=7,
            ),
            dict(
                common,
                map=1,
                normal_move_effective_capacity_2_moves=3,
                full_effective_capacity_moves=2,
                move_action_count=2,
            ),
            dict(
                common,
                map=2,
                normal_move_capacity_2_moved_2=3,
                normal_move_effective_capacity_2_moves=6,
                under_effective_capacity_moves=2,
                full_effective_capacity_moves=8,
                pointless_normal_move_workflows=1,
                move_action_count=10,
            ),
            dict(
                common,
                map=3,
                pointless_move_workflows=7,
                pointless_move_any2_workflows=7,
                move_action_count=2,
            ),
            dict(
                common,
                map=3,
                pointless_move_workflows=3,
                pointless_move_any2_workflows=5,
                move_action_count=2,
            ),
        )
        columns = list(dict.fromkeys(key for row in rows for key in row)) + ["game#"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=columns)
                writer.writeheader()
                for number, row in enumerate(rows, 1):
                    writer.writerow(row | {"game#": number})
            _, _, counts = read_results(path, 100)
        chart = _evaluation_dashboard(counts)
        data = json.loads(chart.split("data-evaluation-data>", 1)[1].split("</script>", 1)[0])
        standard = data["standard"]
        for filters in ("all|all", "1|3"):
            summary = standard["latestSummaries"][filters]
            self.assertEqual(summary["batchCount"], 1)
            self.assertIsNone(summary["move2FullCapacityRate"])
            self.assertIsNone(summary["underCapacityMoveRate"])
        paired = standard["latestSummaries"]["2|3"]
        self.assertAlmostEqual(paired["move2FullCapacityRate"], 0.5)
        self.assertAlmostEqual(paired["underCapacityMoveRate"], 0.2)
        legacy = {row["map"]: row for row in standard["records"]}
        self.assertNotIn("pointless_normal_move_workflows", legacy["1"]["movementTotals"])
        self.assertEqual(legacy["3"]["movementTotals"]["pointless_normal_move_workflows"], 0)
        self.assertEqual(legacy["3"]["movementGames"]["pointless_normal_move_workflows"], 1)

    def test_training_loss_axis_ignores_evaluation_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=(
                        "game#",
                        "batch#",
                        "run_type",
                        "player_count",
                        "latest_loss",
                        "rolling_mean_loss",
                    ),
                )
                writer.writeheader()
                writer.writerows(
                    (
                        {"game#": 1, "run_type": "training", "latest_loss": 10},
                        {
                            "game#": 2,
                            "batch#": 1,
                            "run_type": "evaluation",
                            "player_count": 3,
                            "latest_loss": 20,
                        },
                        {
                            "game#": 3,
                            "batch#": 1,
                            "run_type": "evaluation",
                            "player_count": 3,
                            "latest_loss": 30,
                        },
                        {"game#": 4, "run_type": "training", "latest_loss": 40},
                    )
                )

            _rows, series, _counts = read_results(path, 100)

            self.assertEqual(series["latest_loss", "training"].points, [(1.0, 10.0), (2.0, 40.0)])

    def test_evaluation_rows_are_grouped_into_batch_performance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=(
                        "game#",
                        "batch#",
                        "run_type",
                        "player_count",
                        "winner_tier",
                        "tier_to_seat_assignments",
                        "final_player_scores",
                        "latest_loss",
                        "evaluation_suite_size",
                    ),
                )
                writer.writeheader()
                writer.writerows(
                    (
                        {
                            "game#": 1,
                            "batch#": 4,
                            "run_type": "evaluation",
                            "player_count": 3,
                            "winner_tier": "[1]",
                            "tier_to_seat_assignments": "[1, 3, 5]",
                            "final_player_scores": "[40, 30, 20]",
                            "latest_loss": "800",
                            "evaluation_suite_size": "2",
                        },
                        {
                            "game#": 2,
                            "batch#": 4,
                            "run_type": "evaluation",
                            "player_count": 5,
                            "winner_tier": "[3]",
                            "tier_to_seat_assignments": "[1, 2, 3, 4, 5]",
                            "final_player_scores": "[30, 31, 40, 29, 28]",
                            "latest_loss": "1000",
                            "evaluation_suite_size": "2",
                        },
                    )
                )

            rows, series, counts = read_results(path, 100)
            chart = _evaluation_dashboard(counts)
            dashboard = build_dashboard(rows, series, counts, path)

            self.assertIn("Evaluation — Fresh", chart)
            self.assertIn("Evaluation loss by batch", DASHBOARD_SCRIPT)
            self.assertIn("Five-batch average", DASHBOARD_SCRIPT)
            self.assertIn("Win share by tier", DASHBOARD_SCRIPT)
            self.assertIn("Average final score by tier", DASHBOARD_SCRIPT)
            self.assertIn("Average interactions per game", DASHBOARD_SCRIPT)
            self.assertIn("Average paid actions per game", DASHBOARD_SCRIPT)
            self.assertIn("All maps", chart)
            self.assertIn("Map 1", chart)
            self.assertIn("All players", chart)
            self.assertIn("3 players", chart)
            self.assertIn('"players":"3"', chart)
            self.assertIn("a higher Tier 1 share is not automatically better", DASHBOARD_SCRIPT)
            self.assertIn("Counts recorded interactions", DASHBOARD_SCRIPT)
            self.assertIn("automatic transitions, in all recorded games", DASHBOARD_SCRIPT)
            self.assertIn("Latest 10 fully recorded batches", DASHBOARD_SCRIPT)
            self.assertIn("Random-win baseline", DASHBOARD_SCRIPT)
            self.assertIn('class="svg-x-grid"', DASHBOARD_SCRIPT)
            self.assertIn(
                "All matching latest-batch evaluation games completed normally", DASHBOARD_SCRIPT
            )
            self.assertIn("full suite:", DASHBOARD_SCRIPT)
            self.assertNotIn("Completion rate", chart)
            self.assertIn("data-evaluation-type", chart)
            self.assertEqual(chart.count("data-evaluation-panel"), 1)
            self.assertNotIn("data-map=", chart)
            top_sections = (
                "Tier performance by player count",
                "Scores when each tier wins or loses",
                "Batch trends",
                "Evaluation — Fresh",
            )
            self.assertEqual(
                [dashboard.index(title) for title in top_sections],
                sorted(dashboard.index(title) for title in top_sections),
            )
            self.assertIn(
                "completed games in the selected results history, all maps and table sizes.",
                dashboard,
            )

            tier_chart = _tier_player_count_charts(counts)
            self.assertIn("Tier performance by player count", tier_chart)
            self.assertIn("T1", tier_chart)
            self.assertIn("3p", tier_chart)
            self.assertIn("4p", tier_chart)
            self.assertIn("5p", tier_chart)
            self.assertNotIn("N/A", tier_chart)
            self.assertIn("33.3%, 25%, or 20%", tier_chart)
            self.assertIn("Only tiers assigned at that player count are shown", tier_chart)
            win_chart = tier_chart.split("Average final score", 1)[0]
            self.assertNotIn("N/A", win_chart)
            self.assertEqual(
                tier_chart.count(
                    "Each result shows the average score, the lowest-to-highest range"
                ),
                1,
            )
            self.assertNotIn("data-player-count-select", tier_chart)
            self.assertIn("Scores when each tier wins or loses", tier_chart)

    def test_incomplete_evaluation_rows_do_not_enter_win_score_or_loss_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(
                    (
                        "game#",
                        "batch#",
                        "run",
                        "map",
                        "player_count",
                        "completed",
                        "completion_reason",
                        "winner_tier",
                        "tier_to_seat_assignments",
                        "final_player_scores",
                        "latest_loss",
                        "action_count",
                        "spent_action_count",
                    )
                )
                writer.writerow(
                    (
                        1,
                        1,
                        "evaluation_fresh",
                        1,
                        3,
                        "true",
                        "normal",
                        "[1]",
                        "[1, 3, 5]",
                        "[20, 10, 5]",
                        100,
                        200,
                        50,
                    )
                )
                writer.writerow(
                    (
                        2,
                        1,
                        "evaluation_fresh",
                        1,
                        3,
                        "false",
                        "action_limit",
                        "[1]",
                        "[1, 3, 5]",
                        "[99, 99, 99]",
                        900,
                        10000,
                        4000,
                    )
                )
            _, _, counts = read_results(path, 100)
            entry = counts["fresh_evaluation_map_player_batches"][("1", "3", 1)]
            self.assertEqual(entry["games"], 2)
            self.assertEqual(entry["completed"], 1)
            self.assertEqual(entry["timeouts"], 1)
            self.assertEqual(entry["tier_games"][1], 1)
            self.assertEqual(entry["tier_wins"][1], 1)
            self.assertEqual(entry["tier_score"][1], 20)
            self.assertEqual(entry["loss_total"], 100)
            self.assertEqual(entry["loss_games"], 1)
            self.assertEqual(entry["actions"], 200)
            self.assertEqual(entry["all_actions"], 10200)
            self.assertEqual(entry["movement_totals"]["spent_action_count"], 4050)
            self.assertEqual(entry["movement_games"]["spent_action_count"], 2)
            self.assertEqual(counts["tier_games"]["1"], 1)

    def test_evaluation_win_chart_handles_tiers_with_zero_wins(self):
        self.assertIn(
            "(entry.tierWins[tier] || 0) / entry.tierGames[tier] * 100",
            DASHBOARD_SCRIPT,
        )
        self.assertIn(
            "series.flatMap(item => item.values).filter(Number.isFinite)",
            DASHBOARD_SCRIPT,
        )
        self.assertIn(
            ".filter(Number.isFinite);",
            DASHBOARD_SCRIPT,
        )

    def test_fresh_tier_one_chart_keeps_zero_win_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            path.write_text(
                "game#,batch#,run,map,player_count,winner_tier,tier_to_seat_assignments\n"
                '1,2,evaluation_fresh,1,3,[3],"[1,3,5]"\n',
                encoding="utf-8",
            )
            _, _, counts = read_results(path, 100)
        entry = counts["fresh_evaluation_map_player_batches"][("1", "3", 2)]
        self.assertEqual(entry["tier_games"][1], 1)
        self.assertNotIn(1, entry["tier_wins"])
        self.assertIn(
            """return entry && entry.tierGames['1']
            ? (entry.tierWins['1'] || 0)/entry.tierGames['1']*100 : null;""",
            DASHBOARD_SCRIPT,
        )

    def test_evaluation_movement_metrics_are_aggregated_and_charted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            fieldnames = (
                "game#",
                "batch#",
                "run_type",
                "map",
                "player_count",
                "action_count",
                "move_action_count",
                "spent_action_count",
                "pointless_move_workflows",
                "pointless_normal_move_workflows",
                "pointless_move_any2_workflows",
                "immediate_one_piece_q_undos",
                "repeated_move_penalties",
                "all_move_turn_penalties",
                "moves_creating_claimable_route",
                "move_claim_conversions",
                "single_piece_moves_creating_claimable_route",
                "single_piece_move_claim_conversions",
                "move_claim_reward_awarded",
                "move_claim_reward_blocked_already_claimable",
                "consecutive_move1_pairs",
                "consecutive_move1_pairs_with_multiple_available",
                "consecutive_move1_pairs_move2_capacity",
                "consecutive_move1_pairs_move3_capacity",
                "consecutive_move1_pairs_move4_capacity",
                "consecutive_move1_pairs_move5_capacity",
                "avoidable_extra_move_actions",
                "single_piece_moves",
                "full_effective_capacity_moves",
                "under_effective_capacity_moves",
                *NORMAL_MOVE_CAPACITY_FIELDS,
            )
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(
                    (
                        {
                            "game#": 1,
                            "batch#": 1,
                            "run_type": "evaluation",
                            "map": 2,
                            "player_count": 3,
                            "action_count": 400,
                            "move_action_count": 20,
                            "spent_action_count": 100,
                            "pointless_move_workflows": 5,
                            "pointless_normal_move_workflows": 2,
                            "pointless_move_any2_workflows": 3,
                            "immediate_one_piece_q_undos": 2,
                            "repeated_move_penalties": 3,
                            "all_move_turn_penalties": 1,
                            "moves_creating_claimable_route": 4,
                            "move_claim_conversions": 2,
                            "single_piece_moves_creating_claimable_route": 3,
                            "single_piece_move_claim_conversions": 1,
                            "move_claim_reward_awarded": 2,
                            "move_claim_reward_blocked_already_claimable": 1,
                            "consecutive_move1_pairs": 5,
                            "consecutive_move1_pairs_with_multiple_available": 4,
                            "consecutive_move1_pairs_move2_capacity": 1,
                            "consecutive_move1_pairs_move3_capacity": 1,
                            "consecutive_move1_pairs_move4_capacity": 2,
                            "consecutive_move1_pairs_move5_capacity": 1,
                            "avoidable_extra_move_actions": 3,
                            "single_piece_moves": 12,
                            "full_effective_capacity_moves": 13,
                            "under_effective_capacity_moves": 7,
                            "normal_move_effective_capacity_1_moves": 8,
                            "normal_move_effective_capacity_2_moves": 4,
                            "normal_move_effective_capacity_3_moves": 3,
                            "normal_move_effective_capacity_4_moves": 3,
                            "normal_move_effective_capacity_5_moves": 2,
                            "normal_move_capacity_1_moved_1": 8,
                            "normal_move_capacity_2_moved_1": 2,
                            "normal_move_capacity_2_moved_2": 2,
                            "normal_move_capacity_3_moved_1": 1,
                            "normal_move_capacity_3_moved_2": 1,
                            "normal_move_capacity_3_moved_3": 1,
                            "normal_move_capacity_4_moved_1": 0,
                            "normal_move_capacity_4_moved_2": 1,
                            "normal_move_capacity_4_moved_3": 0,
                            "normal_move_capacity_4_moved_4": 2,
                            "normal_move_capacity_5_moved_1": 1,
                            "normal_move_capacity_5_moved_2": 0,
                            "normal_move_capacity_5_moved_3": 1,
                            "normal_move_capacity_5_moved_4": 0,
                            "normal_move_capacity_5_moved_5": 0,
                        },
                        {
                            "game#": 2,
                            "batch#": 1,
                            "run_type": "evaluation",
                            "map": 2,
                            "player_count": 3,
                            "action_count": 500,
                            "move_action_count": 10,
                            "spent_action_count": 50,
                            "pointless_move_workflows": 1,
                            "pointless_normal_move_workflows": 1,
                            "pointless_move_any2_workflows": 0,
                            "immediate_one_piece_q_undos": 1,
                            "repeated_move_penalties": 1,
                            "all_move_turn_penalties": 0,
                            "moves_creating_claimable_route": 2,
                            "move_claim_conversions": 1,
                            "single_piece_moves_creating_claimable_route": 1,
                            "single_piece_move_claim_conversions": 1,
                            "move_claim_reward_awarded": 1,
                            "move_claim_reward_blocked_already_claimable": 2,
                            "consecutive_move1_pairs": 2,
                            "consecutive_move1_pairs_with_multiple_available": 1,
                            "consecutive_move1_pairs_move2_capacity": 0,
                            "consecutive_move1_pairs_move3_capacity": 1,
                            "consecutive_move1_pairs_move4_capacity": 1,
                            "consecutive_move1_pairs_move5_capacity": 0,
                            "avoidable_extra_move_actions": 1,
                            "single_piece_moves": 7,
                            "full_effective_capacity_moves": 8,
                            "under_effective_capacity_moves": 2,
                            "normal_move_effective_capacity_1_moves": 6,
                            "normal_move_effective_capacity_2_moves": 1,
                            "normal_move_effective_capacity_3_moves": 1,
                            "normal_move_effective_capacity_4_moves": 1,
                            "normal_move_effective_capacity_5_moves": 1,
                            "normal_move_capacity_1_moved_1": 6,
                            "normal_move_capacity_2_moved_1": 0,
                            "normal_move_capacity_2_moved_2": 1,
                            "normal_move_capacity_3_moved_1": 1,
                            "normal_move_capacity_3_moved_2": 0,
                            "normal_move_capacity_3_moved_3": 0,
                            "normal_move_capacity_4_moved_1": 0,
                            "normal_move_capacity_4_moved_2": 1,
                            "normal_move_capacity_4_moved_3": 0,
                            "normal_move_capacity_4_moved_4": 0,
                            "normal_move_capacity_5_moved_1": 0,
                            "normal_move_capacity_5_moved_2": 0,
                            "normal_move_capacity_5_moved_3": 0,
                            "normal_move_capacity_5_moved_4": 0,
                            "normal_move_capacity_5_moved_5": 1,
                        },
                    )
                )

            _rows, _series, counts = read_results(path, 100)
            chart = _evaluation_dashboard(counts)
            self.assertIn("Move usage", DASHBOARD_SCRIPT)
            self.assertIn("Avoidable Move1 %", DASHBOARD_SCRIPT)
            self.assertIn("Move capacity utilization by depth", DASHBOARD_SCRIPT)
            self.assertIn("Movement pathology", DASHBOARD_SCRIPT)
            self.assertIn("Move → Claim effectiveness", DASHBOARD_SCRIPT)
            self.assertIn("Move continuation Q1 pickup by holding depth", DASHBOARD_SCRIPT)
            self.assertIn("Move continuation ranking target", DASHBOARD_SCRIPT)
            self.assertIn(
                "move_pickup_ranking_holding_${depth}_best_pickup_minus_best_placement_gap_mean",
                DASHBOARD_SCRIPT,
            )
            self.assertIn("Advanced Move diagnostics", DASHBOARD_SCRIPT)
            self.assertIn("Strict worst-pickup boundary gap", DASHBOARD_SCRIPT)
            self.assertIn("strict_worst_pickup_minus_best_placement_gap_mean", DASHBOARD_SCRIPT)
            self.assertIn("all_pickups_above_all_placements_fraction", DASHBOARD_SCRIPT)
            self.assertIn("Advanced optimization diagnostics", DASHBOARD_SCRIPT)
            self.assertIn("q_primary_grad_norm_preclip", DASHBOARD_SCRIPT)
            self.assertIn("move_ranking_grad_norm_preclip", DASHBOARD_SCRIPT)
            self.assertNotIn("evaluationLineChart('Move capacity utilization'", DASHBOARD_SCRIPT)
            self.assertNotIn("evaluationLineChart('Move → Claim reward outcomes'", DASHBOARD_SCRIPT)
            self.assertNotIn(
                "evaluationLineChart('Consecutive Move1 inefficiency'", DASHBOARD_SCRIPT
            )
            self.assertIn("Avoidable extra Move actions / 100", DASHBOARD_SCRIPT)
            self.assertNotIn("Full effective-capacity Moves", DASHBOARD_SCRIPT)
            self.assertIn("Pointless normal Moves / 100", DASHBOARD_SCRIPT)
            self.assertIn("Immediate Q-Undo / 100", DASHBOARD_SCRIPT)
            self.assertNotIn("Repeated-Move penalties/game", DASHBOARD_SCRIPT)
            self.assertNotIn("All-Move-turn penalties/game", DASHBOARD_SCRIPT)
            self.assertIn(
                "move_pickup_ranking_holding_${depth}_q1_pickup_fraction",
                DASHBOARD_SCRIPT,
            )
            self.assertIn("[1,2,3,4].map", DASHBOARD_SCRIPT)
            self.assertIn("[2,3,4,5].map", DASHBOARD_SCRIPT)
            self.assertIn("label:`Move${capacity}`", DASHBOARD_SCRIPT)
            movement_titles = (
                "Move capacity utilization by depth",
                "Avoidable Move1 %",
                "Movement pathology",
                "Move → Claim effectiveness",
                "Move usage",
                "Move continuation Q1 pickup by holding depth",
            )
            self.assertEqual(
                [DASHBOARD_SCRIPT.index(title) for title in movement_titles],
                sorted(DASHBOARD_SCRIPT.index(title) for title in movement_titles),
            )
            self.assertNotIn("Pointless Move workflows per game", chart)
            self.assertEqual(chart.count("data-evaluation-panel"), 1)
            self.assertIn('"move_action_count":30.0', chart)
            self.assertIn('"spent_action_count":150.0', chart)
            self.assertIn('"move_claim_conversions":3.0', chart)
            self.assertIn('"moves_creating_claimable_route":6.0', chart)
            self.assertIn(
                "movementRatio(entry, 'move_action_count', 'spent_action_count')",
                DASHBOARD_SCRIPT,
            )
            self.assertIn(
                "movementRatio(entry,'move_claim_conversions','moves_creating_claimable_route')",
                DASHBOARD_SCRIPT,
            )
            self.assertIn('"pointless_move_workflows":6.0', chart)
            self.assertIn('"pointless_normal_move_workflows":3.0', chart)
            self.assertIn('"immediate_one_piece_q_undos":3.0', chart)
            self.assertIn('"single_piece_moves":19.0', chart)
            self.assertIn('"single_piece_moves_creating_claimable_route":4.0', chart)
            self.assertIn('"single_piece_move_claim_conversions":2.0', chart)
            self.assertIn('"full_effective_capacity_moves":21.0', chart)
            self.assertIn('"under_effective_capacity_moves":9.0', chart)
            self.assertIn('"normal_move_effective_capacity_3_moves":4.0', chart)
            self.assertIn('"normal_move_capacity_3_moved_3":1.0', chart)
            self.assertIn('"normal_move_effective_capacity_5_moves":3.0', chart)
            self.assertIn('"normal_move_capacity_5_moved_5":1.0', chart)
            self.assertIn('"move_claim_reward_awarded":3.0', chart)
            self.assertIn('"move_claim_reward_blocked_already_claimable":3.0', chart)
            self.assertIn('"consecutive_move1_pairs":7.0', chart)
            self.assertIn('"consecutive_move1_pairs_with_multiple_available":5.0', chart)
            self.assertIn('"consecutive_move1_pairs_move4_capacity":3.0', chart)
            self.assertIn('"avoidable_extra_move_actions":4.0', chart)
            self.assertIn('"pointless_move_any2_workflows":3.0', chart)
            self.assertIn('"map":"2","players":"3"', chart)

    def test_evaluation_types_share_one_filterable_dashboard_section(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            fieldnames = (
                "game#",
                "batch#",
                "run",
                "evaluation_suite_version",
                "evaluation_suite_size",
                "map",
                "player_count",
                "winner_tier",
                "tier_to_seat_assignments",
                "final_player_scores",
                "completion_reason",
                "action_count",
                "move_action_count",
                "spent_action_count",
                "pointless_move_workflows",
                "repeated_move_penalties",
                "all_move_turn_penalties",
                "moves_creating_claimable_route",
                "move_claim_conversions",
            )
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(
                    (
                        {
                            "game#": 1,
                            "batch#": 2,
                            "run": "evaluation_mid_late_end",
                            "evaluation_suite_version": 5,
                            "evaluation_suite_size": 1,
                            "map": 1,
                            "player_count": 3,
                            "winner_tier": "[3]",
                            "tier_to_seat_assignments": "[1, 3, 5]",
                            "final_player_scores": "[20, 30, 21]",
                            "completion_reason": "20_points",
                            "action_count": 100,
                        },
                        {
                            "game#": 2,
                            "batch#": 2,
                            "run": "evaluation_fresh",
                            "evaluation_suite_version": 10,
                            "evaluation_suite_size": 1,
                            "map": 2,
                            "player_count": 5,
                            "winner_tier": "[1]",
                            "tier_to_seat_assignments": "[1, 2, 3, 4, 5]",
                            "final_player_scores": "[30, 20, 19, 18, 17]",
                            "completion_reason": "action_limit",
                            "action_count": 10000,
                            "move_action_count": 20,
                            "spent_action_count": 100,
                            "pointless_move_workflows": 2,
                            "repeated_move_penalties": 1,
                            "all_move_turn_penalties": 1,
                            "moves_creating_claimable_route": 4,
                            "move_claim_conversions": 2,
                        },
                    )
                )

            _rows, _series, counts = read_results(path, 100)
            dashboard = _evaluation_dashboard(counts)

            self.assertIn("Evaluation — Fresh", dashboard)
            self.assertEqual(dashboard.count('class="card evaluation-performance"'), 1)
            self.assertEqual(dashboard.count("data-evaluation-panel"), 1)
            self.assertEqual(dashboard.count("data-evaluation-data"), 1)
            self.assertIn('<option value="fresh" selected>Fresh</option>', dashboard)
            self.assertIn('<option value="standard">Standard</option>', dashboard)
            self.assertNotIn("Mixed Development", dashboard)
            self.assertIn("data-evaluation-map", dashboard)
            self.assertIn("data-evaluation-players", dashboard)
            self.assertIn("datasets[mode]", DASHBOARD_SCRIPT)
            self.assertIn("data-evaluation-title", DASHBOARD_SCRIPT)
            self.assertIn("Latest 10 fully recorded batches", DASHBOARD_SCRIPT)
            self.assertIn("Ratios use summed numerators and denominators", DASHBOARD_SCRIPT)
            self.assertIn('"latestSummaries":', dashboard)
            self.assertIn("Tier 1 win rate by player count", DASHBOARD_SCRIPT)
            self.assertIn("Average interactions per game", DASHBOARD_SCRIPT)
            self.assertIn("Average paid actions per game", DASHBOARD_SCRIPT)
            self.assertIn("Interactions/game", DASHBOARD_SCRIPT)
            self.assertIn("Paid actions/game", DASHBOARD_SCRIPT)
            self.assertIn("Fresh-game interaction-limit rate", DASHBOARD_SCRIPT)
            self.assertNotIn("Average game length", DASHBOARD_SCRIPT)
            self.assertIn("Move usage", DASHBOARD_SCRIPT)
            self.assertIn("Move → Claim effectiveness", DASHBOARD_SCRIPT)
            self.assertIn('"standard":', dashboard)
            self.assertIn('"fresh":', dashboard)
            self.assertIn('"map":"2","players":"5"', dashboard)

            self.assertIn("Move continuation Q1 pickup by holding depth", DASHBOARD_SCRIPT)

    def test_movement_readiness_uses_weighted_training_telemetry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            fieldnames = (
                "game#",
                "batch#",
                "run",
                "map",
                "player_count",
                "completion_reason",
                "case_a_family_ranking_samples",
                "case_a_family_ranking_q1_pickup_fraction",
                "move_continuation_family_ranking_samples",
                "move_continuation_q1_pickup_fraction",
                "move1_scaffold_mask_states",
                "move1_scaffold_best_pickup_minus_best_placement_mean",
                "move_pickup_ranking_holding_2_samples",
                "move_pickup_ranking_holding_2_q1_pickup_fraction",
                "move_pickup_ranking_holding_2_best_pickup_minus_best_placement_gap_mean",
            )
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(
                    (
                        {
                            "game#": 1,
                            "batch#": 4,
                            "run": "training_fresh",
                            "map": 2,
                            "player_count": 3,
                            "completion_reason": "20_points",
                            "case_a_family_ranking_samples": 10,
                            "case_a_family_ranking_q1_pickup_fraction": 0.5,
                            "move_continuation_family_ranking_samples": 4,
                            "move_continuation_q1_pickup_fraction": 0.25,
                            "move1_scaffold_mask_states": 2,
                            "move1_scaffold_best_pickup_minus_best_placement_mean": 1,
                            "move_pickup_ranking_holding_2_samples": 2,
                            "move_pickup_ranking_holding_2_q1_pickup_fraction": 0.5,
                            "move_pickup_ranking_holding_2_best_pickup_minus_best_placement_gap_mean": -1,
                        },
                        {
                            "game#": 2,
                            "batch#": 4,
                            "run": "training_mid",
                            "map": 2,
                            "player_count": 3,
                            "completion_reason": "20_points",
                            "case_a_family_ranking_samples": 30,
                            "case_a_family_ranking_q1_pickup_fraction": 0.75,
                            "move_continuation_family_ranking_samples": 6,
                            "move_continuation_q1_pickup_fraction": 0.5,
                            "move1_scaffold_mask_states": 3,
                            "move1_scaffold_best_pickup_minus_best_placement_mean": 3,
                            "move_pickup_ranking_holding_2_samples": 8,
                            "move_pickup_ranking_holding_2_q1_pickup_fraction": 1.0,
                            "move_pickup_ranking_holding_2_best_pickup_minus_best_placement_gap_mean": 2,
                        },
                        {
                            "game#": 3,
                            "batch#": 4,
                            "run": "evaluation_fresh",
                            "map": 2,
                            "player_count": 3,
                            "completion_reason": "20_points",
                        },
                    )
                )

            _rows, _series, counts = read_results(path, 100)
            dashboard = _evaluation_dashboard(counts)

            self.assertIn('"trainingMovementRecords":[', dashboard)
            self.assertIn('"case_a_family_ranking_q1_pickup_fraction":27.5', dashboard)
            self.assertIn('"case_a_family_ranking_q1_pickup_fraction":40.0', dashboard)
            self.assertIn('"move_continuation_q1_pickup_fraction":4.0', dashboard)
            self.assertIn('"move_continuation_q1_pickup_fraction":10.0', dashboard)
            self.assertIn(
                '"move1_scaffold_best_pickup_minus_best_placement_mean":11.0',
                dashboard,
            )
            self.assertIn(
                '"move1_scaffold_best_pickup_minus_best_placement_mean":5.0',
                dashboard,
            )
            self.assertIn(
                '"move_pickup_ranking_holding_2_q1_pickup_fraction":9.0',
                dashboard,
            )
            self.assertIn(
                '"move_pickup_ranking_holding_2_best_pickup_minus_best_placement_gap_mean":14.0',
                dashboard,
            )
            self.assertIn(
                '"move_pickup_ranking_holding_2_q1_pickup_fraction":10.0',
                dashboard,
            )

    def test_movement_charts_preserve_no_data_for_missing_or_zero_denominators(self):
        self.assertIn("denominator > 0", DASHBOARD_SCRIPT)
        self.assertIn("const movementRatioToSum", DASHBOARD_SCRIPT)
        self.assertIn("const avoidableMove1Ratio", DASHBOARD_SCRIPT)
        self.assertIn(
            "entry.movementTotals[totalNumerator] - entry.movementTotals[partNumerator]",
            DASHBOARD_SCRIPT,
        )
        self.assertIn(
            "entry.movementTotals[totalDenominator] - entry.movementTotals[partDenominator]",
            DASHBOARD_SCRIPT,
        )
        self.assertIn("No data available.", DASHBOARD_SCRIPT)
        self.assertIn("if (!Number.isFinite(value)) { continuing = false", DASHBOARD_SCRIPT)

    def test_turn_charts_keep_completed_rows_separate_by_map_players_and_phase(self):
        fields = (
            "game#",
            "run",
            "completion_reason",
            "map",
            "player_count",
            "batch#",
            "starting_turn",
            "ending_turn",
            "turn_count",
        )
        rows = (
            (1, "training_fresh", "20_points", 1, 3, 1, 1, 6, 6),
            (2, "training_fresh_zero_epsilon", "20_points", 1, 3, 1, 1, 4, 4),
            (3, "training_fresh", "20_points", 1, 3, 1, "", "", ""),
            (4, "training_fresh", "action_limit", 1, 3, 1, 1, 99, 98),
            (5, "training_mid", "full_cities", 1, 3, 1, 8, 9, 2),
            (6, "training_fresh", "20_points", 2, 4, 1, 1, 10, 10),
            (7, "training_fresh", "20_points", 3, 5, 2, 1, 3, 90),
            (8, "evaluation_fresh", "20_points", 1, 3, 1, 1, 5, 5),
            (9, "evaluation_fresh", "action_limit", 1, 3, 1, 1, 100, 99),
            (10, "evaluation_fresh", "20_points", 1, 3, 1, "", "", ""),
            (11, "evaluation_mid_late_end", "full_cities", 1, 3, 1, 8, 9, 2),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(fields)
                writer.writerows(rows)
            row_count, series, counts = read_results(path, 100)
            dashboard = build_dashboard(row_count, series, counts, path)
        training = counts["training_turn_batches"]
        self.assertEqual(
            training["1", "3", "fresh", 1],
            {"completed": 3, "turn_games": 2, "turn_total": 10},
        )
        self.assertEqual(training["1", "3", "mid", 1]["turn_total"], 2)
        self.assertEqual(training["2", "4", "fresh", 1]["turn_total"], 10)
        self.assertEqual(
            training["3", "5", "fresh", 2],
            {"completed": 1, "turn_games": 0, "turn_total": 0},
        )
        fresh = counts["fresh_evaluation_map_player_batches"]["1", "3", 1]
        self.assertEqual((fresh["games"], fresh["completed"]), (3, 2))
        self.assertEqual((fresh["turn_games"], fresh["turn_total"]), (1, 5))
        standard = counts["evaluation_map_player_batches"]["1", "3", 1]
        self.assertEqual((standard["turn_games"], standard["turn_total"]), (1, 2))
        records = json.loads(
            dashboard.split("data-training-turn-data>", 1)[1].split("</script>", 1)[0]
        )
        self.assertIn(
            {
                "map": "1",
                "players": "3",
                "phase": "fresh",
                "batch": 1,
                "completed": 3,
                "turnGames": 2,
                "turnTotal": 10,
            },
            records,
        )
        self.assertIn("data-training-turn-phase", dashboard)
        self.assertIn("older records", DASHBOARD_SCRIPT.lower())
        self.assertIn(
            "entry.turnGames ? entry.turnTotal / entry.turnGames : null", DASHBOARD_SCRIPT
        )

    def test_dashboard_uses_one_loss_chart_and_compact_game_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=(
                        "game#",
                        "run_type",
                        "completion_reason",
                        "latest_loss",
                        "retry_count",
                    ),
                )
                writer.writeheader()
                writer.writerows(
                    (
                        {
                            "game#": 1,
                            "run_type": "training",
                            "completion_reason": "20_points",
                            "latest_loss": 100,
                            "retry_count": 3,
                        },
                        {
                            "game#": 2,
                            "run_type": "training",
                            "completion_reason": "action_limit",
                            "latest_loss": 200,
                        },
                    )
                )

            rows, series, counts = read_results(path, 100)
            dashboard = build_dashboard(rows, series, counts, path)

            self.assertEqual(dashboard.count("Latest training loss"), 2)
            self.assertLess(
                dashboard.index("Optimization diagnostics"),
                dashboard.index("Latest training loss"),
            )
            self.assertNotIn("Rolling mean loss", dashboard)
            self.assertIn("Completed training games</strong><span>1", dashboard)
            self.assertIn("Recorded evaluation games</strong><span>0", dashboard)
            self.assertIn("Recorded interaction-limit terminations</strong><span>1", dashboard)
            self.assertIn("these are not totals for every attempt", dashboard)
            self.assertNotIn("Completion results", dashboard)
            self.assertNotIn("Game types", dashboard)


if __name__ == "__main__":
    unittest.main()
