"""Verify report-only metric scopes, denominators, and the simplified dashboard."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.chart_training_results import build_dashboard, read_results
from tools.training_chart_overview import overview_records


class CompactTrainingDashboardTests(unittest.TestCase):
    @staticmethod
    def row(game, batch=1008, run="training_fresh", players=3, board=1, **kwargs):
        tiers = list(range(1, players + 1))
        row = {
            "game#": game,
            "batch#": batch,
            "run": run,
            "map": board,
            "player_count": players,
            "tier_to_seat_assignments": json.dumps(tiers),
            "winner_tier": "[1]",
            "final_player_scores": json.dumps([20] + [5] * (players - 1)),
            "completion_reason": "20_points",
            "starting_turn": 1,
            "ending_turn": 10,
            "turn_count": 10,
            "spent_action_count": 30,
            "move_action_count": 12,
            "earned_upgrades_by_seat": json.dumps([[1, 0, 1, 0, 0]] * players),
            "evaluation_suite_version": 2,
            "evaluation_suite_size": 1,
            "latest_loss": 20,
            "scenario": "upgrade_demo_actions_move",
        }
        row.update(kwargs)
        return row

    def read(self, rows, representation="latest"):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            fields = sorted({key for row in rows for key in row})
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            n, series, counts = read_results(path, 100, representation)
            page = build_dashboard(n, series, counts, path)
            return counts, page

    def test_metrics_have_matching_denominators_and_distinguish_zero_from_missing(self):
        ranks = [
            {
                "action_category": "move_placement",
                "legal_group_count": 3,
                "model_rank": 2,
                "top_k_eligible": True,
            },
            {
                "action_category": "place",
                "legal_group_count": 4,
                "model_rank": 4,
                "top_k_eligible": False,
            },
            {
                "action_category": "claim",
                "legal_group_count": 2,
                "model_rank": 1,
                "is_goal_claim": True,
            },
            {
                "action_category": "claim",
                "legal_group_count": 1,
                "model_rank": 1,
                "is_goal_claim": True,
            },
            {
                "action_category": "place",
                "legal_group_count": 4,
                "model_rank": 1,
                "top_k_eligible": True,
                "route_planned": True,
            },
            {
                "action_category": "place",
                "legal_group_count": 4,
                "model_rank": 1,
                "top_k_eligible": True,
                "adaptive_goal_source": "teacher",
            },
            {
                "action_category": "claim",
                "legal_group_count": 2,
                "model_rank": 1,
                "is_goal_claim": True,
                "adaptive_goal_source": "learned",
            },
        ]
        counts, _ = self.read(
            [
                self.row(1, upgrade_demonstration_rankings=json.dumps(ranks)),
                self.row(
                    2,
                    spent_action_count=90,
                    move_action_count=60,
                    earned_upgrades_by_seat=json.dumps([[0] * 5] * 3),
                    latest_loss=8,
                ),
                self.row(
                    3,
                    spent_action_count=200,
                    move_action_count="",
                    earned_upgrades_by_seat="",
                    latest_loss="",
                ),
                self.row(
                    4,
                    completion_reason="action_limit",
                    spent_action_count=900,
                    move_action_count=900,
                ),
            ]
        )
        entry = counts["overview_batches"][
            "training", "fresh", "1", "3", 1008, 0, "unknown", "unknown"
        ]
        self.assertEqual((entry["completed"], entry["recorded"]), (3, 4))
        self.assertEqual(entry["metrics"]["finish"], [3, 4, 4])
        self.assertEqual(entry["metrics"]["move"], [72, 120, 2])
        self.assertEqual(entry["metrics"]["paid"], [320, 3, 3])
        self.assertEqual(entry["metrics"]["upgrades"], [6, 6, 2])
        self.assertEqual(entry["metrics"]["upgrade_actions"], [3, 6, 2])
        self.assertEqual(entry["metrics"]["upgrade_bank"], [0, 6, 2])
        self.assertEqual(entry["metrics"]["setup"], [1, 2, 2])
        self.assertEqual(entry["metrics"]["setup_q1"], [0, 2, 2])
        self.assertEqual(entry["metrics"]["claim"], [1, 1, 1])
        self.assertEqual(entry["losses"], [20, 8])

    def test_sources_and_stages_are_separate_and_old_suite_is_excluded(self):
        counts, page = self.read(
            [
                self.row(1),
                self.row(2, run="training_mid", players=4),
                self.row(3, run="evaluation_fresh", evaluation_suite_version=1, winner_tier="[2]"),
                self.row(
                    4, run="evaluation_fresh", evaluation_suite_version=2, winner_tier="[1,2]"
                ),
                self.row(5, run="evaluation_mid_late_end", board=3, players=5),
                self.row(6, batch=1009, run="training_fresh_zero_epsilon", board=2),
            ]
        )
        rows = overview_records(counts["overview_batches"], {"fresh": 2, "standard": 2})
        self.assertEqual(len(rows), 5)
        fresh_eval = next(
            row for row in rows if row["source"] == "evaluation" and row["stage"] == "fresh"
        )
        self.assertEqual(fresh_eval["metrics"]["tier1win"], [0.5, 1, 1])
        self.assertNotIn("setup", fresh_eval["metrics"])
        self.assertEqual(counts["tier_scopes"]["training_fresh"]["tier_games"]["1"], 2)
        self.assertEqual(counts["tier_scopes"]["training_all"]["tier_games"]["1"], 3)
        self.assertEqual(counts["tier_scopes"]["evaluation_fresh", 2]["tier_wins"]["1"], 0.5)
        self.assertIn('<div data-tier-view="training_all">', page)
        self.assertIn('<div data-tier-view="training_fresh" hidden>', page)
        self.assertIn('<select data-tier-scope><option value="training_all">', page)
        self.assertIn('<select data-overview-stage><option value="fresh">', page)
        self.assertLess(page.index("Tier performance by player count"), page.index("Batch trends"))
        self.assertLess(
            page.index("Scores when each tier wins or loses"), page.index("Batch trends")
        )
        self.assertIn('<div data-tier-view="evaluation_fresh" hidden>', page)
        self.assertIn("Scores when each tier wins or loses", page)
        self.assertIn("data-overview-metric", page)
        self.assertIn("<summary>Detailed evaluation and movement diagnostics</summary>", page)
        self.assertIn("Current results: batches 1008–1009", page)

    def test_marker_groups_and_new_telemetry_are_separate(self):
        counts, page = self.read(
            [
                self.row(
                    1,
                    bonus_marker_supply_mode="standard",
                    earned_east_west_awards=0,
                    observed_full_player_turns=8,
                    longest_claimless_player_turn_streak=5,
                    longest_all_move_player_turn_streak=3,
                ),
                self.row(
                    2,
                    bonus_marker_supply_mode="random_mix",
                    earned_east_west_awards=1,
                    observed_full_player_turns=10,
                    longest_claimless_player_turn_streak=6,
                    longest_all_move_player_turn_streak=4,
                ),
                self.row(3, bonus_marker_supply_mode="full_promo"),
                self.row(4),
                self.row(
                    5,
                    bonus_marker_supply_mode="standard",
                    completion_reason="action_limit",
                    earned_east_west_awards=3,
                    observed_full_player_turns=100,
                    longest_claimless_player_turn_streak=100,
                    longest_all_move_player_turn_streak=100,
                ),
            ]
        )
        grouped = {
            row["supply"]: row["metrics"]
            for row in overview_records(counts["overview_batches"], {"fresh": 2, "standard": 2})
        }
        self.assertEqual(set(grouped), {"standard", "mixed", "all_promos", "unknown"})
        self.assertEqual(grouped["standard"]["east_west"], [0, 1, 1])
        self.assertEqual(grouped["mixed"]["east_west"], [1, 1, 1])
        self.assertEqual(grouped["standard"]["claimless_streak"], [5, 1, 1])
        self.assertEqual(grouped["mixed"]["all_move_streak"], [4, 1, 1])
        self.assertNotIn("east_west", grouped["all_promos"])
        self.assertNotIn("claimless_streak", grouped["unknown"])
        self.assertIn("data-overview-supply", page)
        self.assertIn('"east_west"', page)

    def test_latest_includes_training_and_evaluation_coach_modes(self):
        protocol = "move-claim-v1+adaptive-goal-policy-v1+strategic-coach-v2"
        counts, page = self.read(
            [
                self.row(1, adaptive_goal_mode="teacher", route_planning_protocol=protocol),
                self.row(2, adaptive_goal_mode="off", route_planning_protocol=protocol),
                self.row(
                    3,
                    run="evaluation_fresh",
                    adaptive_goal_mode="learned",
                    route_planning_protocol=protocol,
                ),
                self.row(
                    4,
                    run="evaluation_mid_late_end",
                    adaptive_goal_mode="off",
                    route_planning_protocol=protocol,
                ),
            ]
        )
        self.assertEqual(counts["representation"]["selected_rows"], 4)
        self.assertEqual(counts["run_type"]["training"], 2)
        self.assertEqual(counts["run_type"]["evaluation"], 2)
        rows = overview_records(counts["overview_batches"], {"fresh": 2, "standard": 2})
        self.assertEqual({r["mode"] for r in rows}, {"teacher", "learned", "off"})
        self.assertIn("data-overview-mode", page)

    def test_current_model_filter_does_not_mix_older_rewards(self):
        counts, page = self.read(
            [
                self.row(1, batch=1007, reward_attribution_protocol="legacy-reward-to-go"),
                self.row(2, batch=1008, reward_attribution_protocol="immediate-linked-setup-v2"),
            ]
        )
        self.assertEqual(len(counts["overview_batches"]), 1)
        self.assertIn("Current results: batch #1008", page)
        self.assertIn('"mixed":false', page)
        counts, page = self.read(
            [
                self.row(1, batch=1007, reward_attribution_protocol="legacy-reward-to-go"),
                self.row(2, batch=1008, reward_attribution_protocol="immediate-linked-setup-v2"),
            ],
            "all",
        )
        self.assertEqual(len(counts["overview_batches"]), 2)
        self.assertIn('"mixed":true', page)
        self.assertIn("Mixed historical results", page)
