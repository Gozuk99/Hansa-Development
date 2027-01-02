"""Planner provenance is explicit, and ordinary historical results keep their identity."""

import csv
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from tests import test_curriculum_training as fixtures
from tools import run_curriculum_training as cli
from tools.chart_training_results import _representation, build_dashboard, read_results
from training.curriculum import (
    CurriculumConfig,
    StateDescriptor,
    _game_length_summary,
    _route_plan_summary,
)
from training.evaluation_records import load_evaluation_record, save_evaluation_record
from training.results_schema import (
    ADAPTIVE_GOAL_COUNT_FIELDS,
    ADAPTIVE_GOAL_PROGRESS_FIELDS,
    LEGACY_ROUTE_PLANNING_PROTOCOL,
    ROUTE_PLANNING_PROTOCOL,
    ROUTE_PLAN_COUNT_FIELDS,
    STRATEGIC_COACH_COUNT_FIELDS,
)
from training.self_play import TrainingConfig


class RoutePlanningReportingTests(unittest.TestCase):
    def test_summary_omits_redundant_goal_counters(self):
        t = SimpleNamespace(
            route_planning_enabled=True,
            route_plans_committed=11,
            route_plans_converted=11,
            route_plans_aborted=0,
            route_plan_attempts=61,
            route_plan_interactions=66,
            route_plan_seconds=1.50,
            adaptive_goal_mode="teacher",
            adaptive_goal_attempts=90,
            adaptive_teacher_choices=80,
            adaptive_learned_choices=0,
            adaptive_goal_fallbacks=10,
            adaptive_teacher_labels=70,
            adaptive_goal_seconds=1.20,
        )
        self.assertEqual(_route_plan_summary(t), "; plans 11/61 completed")
        summary = _route_plan_summary(t, detailed=True)
        self.assertIn("plans 11/61 completed", summary)
        self.assertIn("goals (teacher): 80/90 selected, 10 fallbacks, 70 labels", summary)
        self.assertNotIn("committed,", summary)
        self.assertNotIn("learned choices", summary)
        t.adaptive_goal_mode = "learned"
        t.adaptive_teacher_choices, t.adaptive_learned_choices = 0, 80
        t.adaptive_teacher_labels = 0
        t.route_plans_converted, t.route_plans_aborted = 10, 1
        self.assertEqual(_route_plan_summary(t), "; plans 11/61 committed, 10 completed, 1 aborted")
        summary = _route_plan_summary(t, detailed=True)
        self.assertIn("plans 11/61 committed, 10 completed, 1 aborted", summary)
        self.assertIn("goals (learned): 80/90 selected, 10 fallbacks", summary)
        self.assertNotIn("labels", summary)

    def test_turn_count_is_used_in_normal_log_and_details_remain_opt_in(self):
        t = SimpleNamespace(
            turn_numbers=(12, 20),
            terminal_turn=True,
            action_trace=tuple(range(75)),
            spent_action_count=22,
        )
        self.assertEqual(_game_length_summary(t), "9 turns")
        self.assertEqual(
            _game_length_summary(t, detailed=True), "9 turns; 75 interactions; 22 paid actions"
        )
        t.terminal_turn = False
        self.assertEqual(_game_length_summary(t), "8 turns")
        self.assertEqual(_game_length_summary(SimpleNamespace()), "turns unavailable")

    def test_cli_has_explicit_opt_in_and_explicit_disable(self):
        self.assertFalse(TrainingConfig().route_planning)
        self.assertIsNone(cli.parse_args([]).route_planning)
        self.assertIs(cli.parse_args(["--route-planning"]).route_planning, True)
        self.assertIs(cli.parse_args(["--no-route-planning"]).route_planning, False)
        with self.assertRaises(SystemExit):
            cli.parse_args(["--route-planning", "--no-route-planning"])

    def test_cli_resume_requires_an_explicit_choice_from_enabled_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "training_checkpoint.pth"
            checkpoint.touch()
            csv_path = root / "results.csv"
            history = b"game#,batch#,run\n1,1,training_fresh\n"
            csv_path.write_bytes(history)
            args = ["--checkpoint", str(checkpoint), "--csv", str(csv_path)]
            trainer = fixtures.FakeTrainer()
            with (
                patch.object(cli, "SelfPlayTrainer") as load,
                patch.object(cli, "BalancedCurriculumRunner") as runner,
                patch("builtins.print"),
            ):
                load.from_checkpoint.return_value = trainer
                runner.return_value.stopped_after_evaluation = False

                self.assertEqual(cli.main(args), 0)
                self.assertFalse(trainer.config.route_planning)
                self.assertEqual(cli.main([*args, "--route-planning"]), 0)
                self.assertTrue(trainer.config.route_planning)
                with self.assertRaisesRegex(SystemExit, "pass --route-planning"):
                    cli.main(args)
                self.assertEqual(runner.call_count, 2)
                self.assertTrue(trainer.config.route_planning)
                self.assertEqual(cli.main([*args, "--route-planning"]), 0)
                self.assertTrue(trainer.config.route_planning)
                self.assertEqual(cli.main([*args, "--no-route-planning"]), 0)
                self.assertFalse(trainer.config.route_planning)
                self.assertEqual(runner.call_count, 4)

            # Policy selection neither replaces checkpoint history nor skips an
            # explicit request to switch; real runner appends separate cohorts.
            self.assertEqual(csv_path.read_bytes(), history)

    def test_cli_enables_planning_without_discarding_existing_income_green_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "training_checkpoint.pth"
            checkpoint.touch()
            trainer = fixtures.FakeTrainer()
            trainer.config = replace(trainer.config, full_income_square_green_city=True)
            playable = root / "playable.pth"
            playable.touch()
            args = [
                "--checkpoint",
                str(checkpoint),
                "--playable-model",
                str(playable),
                "--csv",
                str(root / "results.csv"),
                "--upgrade-demonstration",
                "--iterations",
                "10",
                "--route-planning",
            ]
            with (
                patch.object(cli, "SelfPlayTrainer") as load,
                patch.object(cli, "UpgradeDemonstrationCurriculumRunner") as runner,
                patch("builtins.print"),
            ):
                load.from_checkpoint.return_value = trainer
                runner.return_value.stopped_after_evaluation = False
                self.assertEqual(cli.main(args), 0)
                self.assertTrue(trainer.config.route_planning)
                self.assertTrue(trainer.config.full_income_square_green_city)
                runner.assert_called_once()

    def test_policy_switch_is_rejected_during_partial_or_unverified_batches(self):
        for previous in (False, True):
            config = TrainingConfig(route_planning=previous)
            for saved in ({"batch_complete": False}, {"batch_number": 42}):
                with self.subTest(previous=previous, saved=saved):
                    with self.assertRaisesRegex(SystemExit, "verified completed batch"):
                        cli._route_planning_choice(
                            not previous, checkpoint_config=config, curriculum_state=saved
                        )
                    self.assertEqual(
                        cli._route_planning_choice(
                            previous, checkpoint_config=config, curriculum_state=saved
                        ),
                        previous,
                    )
            for saved in (None, {}, {"batch_complete": True}):
                self.assertEqual(
                    cli._route_planning_choice(
                        not previous, checkpoint_config=config, curriculum_state=saved
                    ),
                    not previous,
                )

    def test_planner_csv_metrics_preserve_legacy_identity_and_filter_policy_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "results.csv"
            trainer = fixtures.FakeTrainer()
            trainer.config = replace(trainer.config, route_planning=True)
            runner = fixtures.TestRunner(
                trainer,
                CurriculumConfig(training_games_per_batch=1, update_batch_size=1),
                checkpoint_path=root / "checkpoint.pth",
                playable_model_path=root / "playable.pth",
                csv_path=path,
                temporary_directory=root / "states",
                failure_directory=root / "failures",
                evaluation_suite_directory=root / "evaluation",
                backup_directory=root / "backups",
            )
            descriptor = StateDescriptor(fixtures.VALIDATION_STATE, None, 1, 3, 1, "fresh")
            ordinary = fixtures.completed_trajectory()
            baseline = runner._trajectory_row(
                ordinary, descriptor, runner.config.stages[0], "training", 0, 123.0, 1
            )
            self.assertFalse(baseline["route_planning_enabled"])
            self.assertEqual(baseline["route_planning_protocol"], "off")
            self.assertEqual(baseline["adaptive_goal_mode"], "off")
            self.assertEqual(tuple(baseline[field] for field in ROUTE_PLAN_COUNT_FIELDS), (0,) * 5)
            adaptive_fields = (
                "adaptive_goal_mode",
                *ADAPTIVE_GOAL_COUNT_FIELDS,
                "adaptive_goal_seconds",
                *ADAPTIVE_GOAL_PROGRESS_FIELDS,
            )
            # Construct the original ordinary CSV schema. Migration must not
            # turn it into a planner-enabled or adaptive-policy result.
            legacy = dict(baseline)
            for field in (
                "route_planning_enabled",
                "route_planning_protocol",
                *ROUTE_PLAN_COUNT_FIELDS,
                "route_plan_seconds",
                *adaptive_fields,
                *STRATEGIC_COACH_COUNT_FIELDS,
            ):
                legacy.pop(field)
            self.assertEqual(_representation(legacy), _representation(baseline))
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=legacy)
                writer.writeheader()
                writer.writerow(legacy)

            # The original experimental planner may have its own results
            # before the adaptive goal extension. Its label stays unchanged.
            old_planner = dict(
                baseline,
                route_planning_enabled=True,
                route_planning_protocol=LEGACY_ROUTE_PLANNING_PROTOCOL,
            )
            old_planner["game#"] = 2
            for field in adaptive_fields:
                old_planner.pop(field)
            self.assertTrue(_representation(old_planner).endswith(":route-planning-move-claim-v1"))

            trainer.progress.adaptive_teacher_updates = 7
            trainer.progress.adaptive_teacher_samples = 22
            trainer.progress.last_adaptive_teacher_loss = 0.456
            planned = fixtures.completed_trajectory()
            planned.route_planning_enabled = True
            for field, value in zip(ROUTE_PLAN_COUNT_FIELDS, (5, 3, 2, 1, 13), strict=True):
                setattr(planned, field, value)
            planned.route_plan_seconds = 1.2345
            for field, value in zip(STRATEGIC_COACH_COUNT_FIELDS, (4, 2, 1), strict=True):
                setattr(planned, field, value)

            rows = []
            for game, run_type, mode, counts in (
                (3, "training", "teacher", (8, 5, 0, 3, 4)),
                (4, "evaluation", "learned", (8, 0, 6, 2, 0)),
                (5, "evaluation", "fallback", (0, 0, 0, 0, 0)),
                (6, "evaluation", "off", (0, 0, 0, 0, 0)),
            ):
                planned.adaptive_goal_mode = mode
                for field, value in zip(ADAPTIVE_GOAL_COUNT_FIELDS, counts, strict=True):
                    setattr(planned, field, value)
                planned.adaptive_goal_seconds = 0.567 if counts[0] else 0.0
                row = runner._trajectory_row(
                    planned, descriptor, runner.config.stages[0], run_type, 0, 111.0, game
                )
                self.assertTrue(row["route_planning_enabled"])
                self.assertEqual(row["route_planning_protocol"], ROUTE_PLANNING_PROTOCOL)
                self.assertEqual(
                    tuple(row[field] for field in ROUTE_PLAN_COUNT_FIELDS), (5, 3, 2, 1, 13)
                )
                self.assertEqual(row["route_plan_seconds"], 1.23)
                self.assertEqual(
                    tuple(row[field] for field in STRATEGIC_COACH_COUNT_FIELDS), (4, 2, 1)
                )
                self.assertEqual(row["adaptive_goal_mode"], mode)
                self.assertEqual(tuple(row[field] for field in ADAPTIVE_GOAL_COUNT_FIELDS), counts)
                self.assertEqual(row["adaptive_goal_seconds"], 0.57 if counts[0] else 0.0)
                expected_progress = (7, 22, 0.456) if run_type == "training" else (None,) * 3
                self.assertEqual(
                    tuple(row[field] for field in ADAPTIVE_GOAL_PROGRESS_FIELDS),
                    expected_progress,
                )
                self.assertEqual(
                    row["action_selection_protocol"], baseline["action_selection_protocol"]
                )
                self.assertEqual(
                    row["reward_attribution_protocol"], baseline["reward_attribution_protocol"]
                )
                self.assertNotEqual(_representation(row), _representation(baseline))
                self.assertNotEqual(_representation(row), _representation(old_planner))
                rows.append(row)
            teacher, learned, fallback, planner_only = rows
            self.assertEqual(len({_representation(row) for row in rows}), 1)

            no_plan = fixtures.completed_trajectory()
            no_plan.route_planning_enabled = True
            no_plan.adaptive_goal_mode = "teacher"
            empty = runner._trajectory_row(
                no_plan, descriptor, runner.config.stages[0], "training", 0, 100.0, 7
            )
            self.assertEqual(empty["route_plans_committed"], 0)
            self.assertEqual(empty["adaptive_teacher_choices"], 0)
            self.assertEqual(_representation(empty), _representation(teacher))

            runner._append_csv([old_planner, *rows, empty])
            with path.open(newline="", encoding="utf-8") as stream:
                migrated, old, train, evaluation, fallback_row, off_row, no_commits = list(
                    csv.DictReader(stream)
                )
            self.assertEqual(no_commits["route_plans_committed"], "0")
            self.assertEqual(no_commits["adaptive_teacher_choices"], "0")
            self.assertEqual(_representation(no_commits), _representation(train))
            self.assertEqual(float(migrated["latest_loss"]), 123.0)
            self.assertEqual(migrated["route_planning_protocol"], "")
            self.assertEqual(migrated["route_plan_attempts"], "")
            self.assertEqual(migrated["adaptive_goal_mode"], "")
            self.assertEqual(_representation(migrated), _representation(baseline))
            self.assertEqual(old["adaptive_goal_mode"], "")
            self.assertEqual(_representation(old), _representation(old_planner))
            self.assertEqual(_representation(train), _representation(evaluation))
            self.assertEqual(_representation(fallback_row), _representation(fallback))
            self.assertEqual(_representation(off_row), _representation(planner_only))
            row_count, series, counts = read_results(path, 100)
            self.assertIn(
                "not pure Q-only tier results", build_dashboard(row_count, series, counts, path)
            )
            self.assertEqual(counts["representation"]["selected_rows"], 5)
            self.assertEqual(len(counts["representation"]["inventory"]), 3)
            for row in (learned, fallback, planner_only):
                legacy_mode_key = (
                    _representation(row) + ":adaptive-goal-" + row["adaptive_goal_mode"]
                )
                _, _, selected = read_results(path, 100, representation=legacy_mode_key)
                self.assertEqual(selected["representation"]["selected_rows"], 1)
            for row in (old_planner, baseline):
                _, _, selected = read_results(path, 100, representation=_representation(row))
                self.assertEqual(selected["representation"]["selected_rows"], 1)

            # Teacher benchmark records must be distinguishable from actual
            # learned evaluation; the archive never rewrites recorded actions.
            teacher_benchmark = dict(
                teacher,
                run="evaluation_fresh",
                adaptive_teacher_labels=0,
                **{field: None for field in ADAPTIVE_GOAL_PROGRESS_FIELDS},
            )
            for row in (learned, fallback, teacher_benchmark):
                record_path = save_evaluation_record(
                    root / "archive", descriptor.path, planned, row
                )
                record, _ = load_evaluation_record(record_path, restore_ai_model=False)
                self.assertTrue(record["route_planning_enabled"])
                self.assertEqual(record["route_planning_protocol"], ROUTE_PLANNING_PROTOCOL)
                self.assertEqual(
                    tuple(record[field] for field in ROUTE_PLAN_COUNT_FIELDS), (5, 3, 2, 1, 13)
                )
                self.assertEqual(record["adaptive_goal_mode"], row["adaptive_goal_mode"])
                self.assertEqual(
                    tuple(record[field] for field in STRATEGIC_COACH_COUNT_FIELDS), (4, 2, 1)
                )
                self.assertEqual(
                    tuple(record[field] for field in ADAPTIVE_GOAL_COUNT_FIELDS),
                    tuple(row[field] for field in ADAPTIVE_GOAL_COUNT_FIELDS),
                )
                self.assertEqual(record["adaptive_goal_seconds"], row["adaptive_goal_seconds"])
                self.assertNotIn("adaptive_teacher_updates", record)
                self.assertEqual(record["action_trace"], list(planned.action_trace))
