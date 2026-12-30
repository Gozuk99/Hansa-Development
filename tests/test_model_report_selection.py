"""Isolated model choice and historical reporting cannot masquerade as current."""

import csv
import hashlib
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pygame
import torch

import hansa_game
from ai.ai_model import HansaNN
from ai.owner_input import EXPANDED
from ai.post_symmetry import CANONICAL_POSTS
from drawing.htn_review import HTNReview, ReviewWindow
from game.game_config import (
    AI_MODEL_PATH,
    GameConfiguration,
    PlayerControl,
    selected_ai_model_path,
    use_ai_model,
)
from game.persistence import load_game, save_game
from tests.test_htn import HEADER
from tools import validate_pr
from tools.chart_training_results import (
    _evaluation_dashboard,
    _evaluation_records,
    _latest_complete_evaluation_summary,
    build_dashboard,
    read_results,
)
from tools.review_evaluation import summarize_archive


class DesktopTrialModelTests(unittest.TestCase):
    def test_explicit_invalid_model_never_opens_menu_or_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.pth"
            invalid = Path(directory) / "invalid.pth"
            invalid.write_bytes(b"not a model")
            for path in (missing, invalid):
                with (
                    self.subTest(path=path),
                    patch("drawing.new_game_menu.run_new_game_menu") as menu,
                    redirect_stderr(io.StringIO()) as error,
                    self.assertRaises(SystemExit),
                ):
                    hansa_game.main(["--model", str(path)])
                self.assertIn(path.name, error.getvalue())
                menu.assert_not_called()
                self.assertEqual(selected_ai_model_path(), AI_MODEL_PATH)

    def test_real_canonical_model_selected_for_game_save_and_htn_review(self):
        pygame.font.init()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "trial" / "hansa_nn_model.pth"
            model = HansaNN(owner_input_version=EXPANDED)
            model.enable_post_symmetry()
            model.save_model(path)
            del model
            digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
            config = GameConfiguration(
                map_num=1,
                player_count=3,
                player_controls=(PlayerControl.HUMAN, PlayerControl.EASY, PlayerControl.HUMAN),
                seed=124,
            )
            display = Mock()
            display.canvas = pygame.Surface((3180, 1255))
            review = HTNReview.open(HEADER)

            def menu():
                self.assertEqual(selected_ai_model_path(), path.resolve())
                game = config.create_game()
                self.assertEqual(game.ai_model.owner_input_version, EXPANDED)
                self.assertEqual(game.ai_model.post_symmetry_version, CANONICAL_POSTS)
                saved = save_game(game, root / "game.hansa")
                restored = load_game(saved)
                self.assertEqual(restored.ai_model.post_symmetry_version, CANONICAL_POSTS)
                with patch("drawing.htn_review.ScaledDisplay", return_value=display) as create:
                    window = ReviewWindow(review)
                self.assertEqual(window.model.owner_input_version, EXPANDED)
                self.assertEqual(window.model.post_symmetry_version, CANONICAL_POSTS)
                self.assertTrue(window.choices)
                self.assertIn(str(path), create.call_args.args[1])
                return None

            with (
                patch("pygame.init"),
                patch("pygame.quit"),
                patch("drawing.new_game_menu.run_new_game_menu", side_effect=menu),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(hansa_game.main(["--model", str(path)]), 0)
            self.assertIn(str(path), output.getvalue())
            self.assertEqual(selected_ai_model_path(), AI_MODEL_PATH)
            self.assertEqual(hashlib.file_digest(path.open("rb"), "sha256").hexdigest(), digest)

    def test_scoped_selection_restores_after_exception(self):
        with self.assertRaises(RuntimeError), use_ai_model("chosen.pth"):
            self.assertEqual(selected_ai_model_path().name, "chosen.pth")
            raise RuntimeError("stop")
        self.assertEqual(selected_ai_model_path(), AI_MODEL_PATH)


class RepresentationReportTests(unittest.TestCase):
    def test_reward_attribution_is_an_independent_report_cohort(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            common = {
                "run": "training_end",
                "map": 1,
                "player_count": 3,
                "model_layout_version": 2,
                "owner_input_version": 2,
                "post_symmetry_version": 0,
                "action_selection_protocol": "exact-pickup-aliases-v1",
                "spent_action_count": 100,
            }
            rows = [
                dict(common, **{"game#": 1, "batch#": 1}, reward_attribution_protocol=""),
                dict(
                    common,
                    **{"game#": 2, "batch#": 2},
                    reward_attribution_protocol="immediate-linked-setup-v1",
                ),
            ]
            rows.append(dict(rows[1], **{"game#": 3, "batch#": 3}, hidden_width_version=1))
            rows.append(
                dict(
                    rows[2],
                    **{"game#": 4, "batch#": 4},
                    reward_attribution_protocol="immediate-linked-setup-v2",
                )
            )
            rows = [
                dict(row, hidden_width_version=row.get("hidden_width_version", 0)) for row in rows
            ]
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            _, _, counts = read_results(path, 12)
            self.assertEqual(
                counts["representation"]["selected"],
                "2:2:0:exact-pickup-aliases-v1:wide:immediate-linked-setup-v2",
            )
            self.assertEqual(counts["representation"]["selected_rows"], 1)
            _, _, old = read_results(path, 12, "2:2:0:exact-pickup-aliases-v1")
            self.assertEqual(old["representation"]["selected_rows"], 1)
            _, _, previous = read_results(
                path, 12, "2:2:0:exact-pickup-aliases-v1:wide:immediate-linked-setup-v1"
            )
            self.assertEqual(previous["representation"]["selected_rows"], 1)

    def test_current_only_metrics_keep_historical_coordinates_and_old_views(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            common = {
                "run": "evaluation_fresh",
                "map": 1,
                "player_count": 3,
                "evaluation_suite_size": 1,
                "evaluation_suite_version": 11,
                "completion_reason": "20_points",
                "tier_to_seat_assignments": "[1,3,5]",
                "winner_tier": "[1]",
                "final_player_scores": "[20,10,5]",
                "model_layout_version": 2,
                "owner_input_version": 2,
                "post_symmetry_version": 0,
                "action_selection_protocol": "",
                "spent_action_count": 1000,
                "latest_loss": 10,
            }
            rows = []
            for batch in range(1, 11):
                values = dict(common)
                if batch == 10:
                    values.update(
                        post_symmetry_version=1,
                        action_selection_protocol="exact-pickup-aliases-v1",
                        winner_tier="[3]",
                        spent_action_count=100,
                    )
                rows.append(
                    dict(values, **{"game#": batch * 2 - 1, "batch#": batch}, run="training_end")
                )
                rows.append(dict(values, **{"game#": batch * 2, "batch#": batch}))
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            before = path.read_bytes()
            count, series, counts = read_results(path, 12)
            records = _evaluation_records(counts["fresh_evaluation_map_player_batches"])
            summary = _latest_complete_evaluation_summary(records)
            self.assertEqual(count, 20)
            self.assertEqual(counts["representation"]["selected_rows"], 2)
            self.assertEqual(summary["batchCount"], 1)
            self.assertEqual(summary["firstBatch"], 10)
            self.assertEqual(summary["tierOneWinShare"], 0)
            self.assertEqual(summary["averagePaidActions"], 100)
            self.assertEqual(series["latest_loss", "training"].points, [(10, 10)])
            output = build_dashboard(count, series, counts, path)
            self.assertIn("2:2:1:exact-pickup-aliases-v1", output)
            self.assertIn("2:2:0:legacy", output)
            old_count, old_series, old = read_results(path, 12, "2:2:0:legacy")
            self.assertEqual(old_count, 20)
            self.assertEqual(old["representation"]["selected_rows"], 18)
            self.assertEqual(len(old_series["latest_loss", "training"].points), 9)
            _, all_series, all_counts = read_results(path, 12, "all")
            self.assertEqual(len(all_series["latest_loss", "training"].points), 10)
            self.assertTrue(all_counts["representation"]["mixed"])
            dashboard = _evaluation_dashboard(all_counts)
            payload = json.loads(dashboard.split("data-evaluation-data>")[1].split("</script>")[0])
            self.assertEqual(payload["fresh"]["latestSummaries"], {})
            self.assertTrue(payload["mixedRepresentations"])
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, "Unknown representation"):
                read_results(path, 12, "invented")
            # An old row appended out of order is not the newest model.
            with path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writerow(rows[1])
                writer.writerow(
                    dict(
                        rows[1], **{"batch#": "nan", "game#": "inf"}, action_selection_protocol="  "
                    )
                )
            _, _, reordered = read_results(path, 12)
            self.assertEqual(
                reordered["representation"]["selected"], "2:2:1:exact-pickup-aliases-v1"
            )
            self.assertEqual(
                set(reordered["representation"]["inventory"]),
                {"2:2:0:legacy", "2:2:1:exact-pickup-aliases-v1"},
            )

    def test_archive_aggregation_does_not_mix_input_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / f"game-{index}.json.gz" for index in range(2)]
            for path in paths:
                path.touch()
            common = {
                "batch": 1,
                "suite_version": 11,
                "model_layout_version": 2,
                "owner_input_version": 2,
                "run": "evaluation_fresh",
                "map": 1,
                "player_count": 3,
                "censored": False,
                "claim_opportunities_by_seat": [],
                "actions_upgrade_by_seat": [],
                "turns_with_interactions": 100,
                "longest_claimless_run_player_turns": 10,
                "longest_run_without_progress": 10,
                "same_seat_layout_recurrences_without_progress": 0,
                "nonconsecutive_same_seat_layout_recurrences_without_progress": 0,
            }
            rows = [
                dict(common, post_symmetry_version=0, action_selection_protocol="legacy"),
                dict(
                    common,
                    post_symmetry_version=1,
                    action_selection_protocol="exact-pickup-aliases-v1",
                ),
            ]
            with patch("tools.review_evaluation.summarize", side_effect=rows):
                result = summarize_archive(root)
            groups = result["groups"]
            self.assertEqual(len(groups), 2)
            self.assertEqual({g["post_symmetry_version"] for g in groups}, {0, 1})


class CompleteValidationTests(unittest.TestCase):
    def test_local_validation_uses_actual_complete_test_runner(self):
        with (
            patch("sys.argv", ["validate_pr.py"]),
            patch.object(validate_pr, "check_syntax"),
            patch.object(validate_pr, "check_format"),
            patch.object(validate_pr, "run") as run,
        ):
            self.assertEqual(validate_pr.main(), 0)
        self.assertEqual(run.call_args_list[-1].args[0][-1], "tools/run_complete_tests.py")
