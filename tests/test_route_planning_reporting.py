"""Planner provenance is explicit, and ordinary historical results keep their identity."""

import csv
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests import test_curriculum_training as fixtures
from tools import run_curriculum_training as cli
from tools.chart_training_results import _representation, read_results
from training.curriculum import CurriculumConfig, StateDescriptor
from training.evaluation_records import load_evaluation_record, save_evaluation_record
from training.results_schema import ROUTE_PLANNING_PROTOCOL, ROUTE_PLAN_COUNT_FIELDS
from training.self_play import TrainingConfig


class RoutePlanningReportingTests(unittest.TestCase):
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

    def test_planner_csv_metrics_preserve_legacy_identity_and_split_policy_cohorts(self):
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
            self.assertEqual(tuple(baseline[field] for field in ROUTE_PLAN_COUNT_FIELDS), (0,) * 5)
            # Construct exactly the pre-change CSV schema; migrating it must
            # not identify these actual ordinary results as planner-enabled.
            legacy = dict(baseline)
            for field in (
                "route_planning_enabled",
                "route_planning_protocol",
                *ROUTE_PLAN_COUNT_FIELDS,
                "route_plan_seconds",
            ):
                legacy.pop(field)
            self.assertEqual(_representation(legacy), _representation(baseline))
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=legacy)
                writer.writeheader()
                writer.writerow(legacy)

            planned = fixtures.completed_trajectory()
            planned.route_planning_enabled = True
            for field, value in zip(ROUTE_PLAN_COUNT_FIELDS, (5, 3, 2, 1, 13), strict=True):
                setattr(planned, field, value)
            planned.route_plan_seconds = 1.2345
            rows = []
            for game, run_type in ((2, "training"), (3, "evaluation")):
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
                    row["action_selection_protocol"], baseline["action_selection_protocol"]
                )
                self.assertEqual(
                    row["reward_attribution_protocol"], baseline["reward_attribution_protocol"]
                )
                self.assertNotEqual(_representation(row), _representation(baseline))
                rows.append(row)
            no_plan = fixtures.completed_trajectory()
            no_plan.route_planning_enabled = True
            empty = runner._trajectory_row(
                no_plan, descriptor, runner.config.stages[0], "training", 0, 100.0, 4
            )
            self.assertEqual(empty["route_plans_committed"], 0)
            self.assertEqual(_representation(empty), _representation(rows[-1]))
            runner._append_csv([*rows, empty])
            with path.open(newline="", encoding="utf-8") as stream:
                migrated, train, evaluation, no_commits = list(csv.DictReader(stream))
            self.assertEqual(no_commits["route_plans_committed"], "0")
            self.assertEqual(_representation(no_commits), _representation(train))
            self.assertEqual(float(migrated["latest_loss"]), 123.0)
            self.assertEqual(migrated["route_planning_protocol"], "")
            self.assertEqual(migrated["route_plan_attempts"], "")
            self.assertEqual(_representation(migrated), _representation(baseline))
            self.assertEqual(_representation(train), _representation(evaluation))
            _, _, counts = read_results(path, 100)
            self.assertEqual(counts["representation"]["selected_rows"], 3)
            self.assertEqual(len(counts["representation"]["inventory"]), 2)

            # Optional new replay metadata does not affect action records.
            record_path = save_evaluation_record(
                root / "archive", descriptor.path, planned, rows[-1]
            )
            record, _ = load_evaluation_record(record_path, restore_ai_model=False)
            self.assertTrue(record["route_planning_enabled"])
            self.assertEqual(record["route_planning_protocol"], ROUTE_PLANNING_PROTOCOL)
            self.assertEqual(
                tuple(record[field] for field in ROUTE_PLAN_COUNT_FIELDS), (5, 3, 2, 1, 13)
            )
            self.assertEqual(record["action_trace"], list(planned.action_trace))
