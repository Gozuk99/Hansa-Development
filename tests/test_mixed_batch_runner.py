"""Test experiment bookkeeping without running training."""

import hashlib
import random
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

from training.balanced_curriculum import BalancedCurriculumRunner
from training.curriculum import CurriculumConfig, CurriculumRunError
from training.mixed_batch_plan import MixedBatchPlan, SavedStart
from training.mixed_batch_runner import MixedBatchRunner, collect_saved_pair
from training.self_play import TrainingConfig


def arm(move, *, completed=True):
    return SimpleNamespace(
        action_trace=(move,),
        decisions=(object(),),
        completed=completed,
        completion_reason="normal" if completed else "action_limit",
    )


class PairTests(TestCase):
    def test_complete_retry_replays_both_arms_with_same_new_seed_before_learning(self):
        trainer = Mock()
        trainer.rng = Mock(wraps=random.Random())
        trainer.progress = SimpleNamespace(completed_games=10, tier_games={1: 10})
        board = SimpleNamespace(ai_action_mask=lambda: [True, True, True])
        winner_first, winner_second = arm(0), arm(2)
        attempts = iter((arm(0), arm(2, completed=False), winner_first, winner_second))

        def collect(*args, **kwargs):
            result = next(attempts)
            if result.completed:
                trainer.progress.completed_games += 1
                trainer.progress.tier_games[1] += 1
            return result

        trainer.collect_game.side_effect = collect
        with (
            patch("training.mixed_batch_runner.configure_simulation_rules"),
            patch(
                "training.mixed_batch_runner.unmasked_action_groups", return_value=((0, 1), (2,))
            ),
        ):
            pair, retry = collect_saved_pair(trainer, board, seed=124, retry_limit=1)
        self.assertEqual(pair, (winner_first, winner_second))
        self.assertEqual(retry, 1)
        self.assertEqual(trainer.progress.completed_games, 12)
        self.assertEqual(trainer.progress.tier_games, {1: 12})
        self.assertEqual(
            trainer.rng.seed.call_args_list, [call(124), call(124), call(125), call(125)]
        )
        self.assertEqual(
            [c.kwargs["saved_practice_rank"] for c in trainer.collect_game.call_args_list],
            [1, 2, 1, 2],
        )
        self.assertTrue(all(c.args[0] is board for c in trainer.collect_game.call_args_list))
        trainer.update_model.assert_not_called()

    def test_different_clicks_in_same_semantic_group_do_not_train(self):
        trainer = Mock()
        trainer.collect_game.side_effect = [arm(0), arm(1)]
        board = SimpleNamespace(ai_action_mask=lambda: [True, True, True])
        with (
            patch("training.mixed_batch_runner.configure_simulation_rules"),
            patch(
                "training.mixed_batch_runner.unmasked_action_groups", return_value=((0, 1), (2,))
            ),
        ):
            with self.assertRaisesRegex(CurriculumRunError, "distinct legal"):
                collect_saved_pair(trainer, board, seed=124, retry_limit=0)
        trainer.update_model.assert_not_called()


class RunnerTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        (self.root / "hansa_nn_model.pth").write_bytes(b"synthetic playable")
        self.checkpoint = self.root / "training_checkpoint.pth"
        self.csv = self.root / "results.csv"
        self.checkpoint.write_bytes(b"synthetic checkpoint")
        self.csv.write_bytes(b"game#,batch#,run\n12,1,evaluation_fresh\n")
        self.history_digest = hashlib.sha256(self.csv.read_bytes()).hexdigest()
        self.trainer = Mock()
        self.trainer.config = TrainingConfig()
        self.trainer.curriculum_state = {
            "batch_number": 12,
            "training_generation_number": 7,
            "batch_complete": True,
            "results_sha256": self.history_digest,
        }
        self.config = CurriculumConfig(training_games_per_batch=500)
        self.stage = self.config.stages[0]
        self.start = SavedStart(self.root / "test.hansa", "known-digest", "known-board", 2, 3, 984)
        self.plan = MixedBatchPlan(124, (self.start,), "fixed-id", frozenset())
        self.loader = self.enterContext(
            patch(
                "training.mixed_batch_runner.SelfPlayTrainer.from_checkpoint",
                return_value=self.trainer,
            )
        )
        self.attest = self.enterContext(
            patch(
                "training.mixed_batch_runner._attest_experiment",
                side_effect=lambda root, source: {
                    "batch_number": self.trainer.curriculum_state["batch_number"]
                },
            )
        )
        self.fixture = self.enterContext(
            patch("training.mixed_batch_runner.build_mixed_batch_plan", return_value=self.plan)
        )

    def runner(self):
        runner = MixedBatchRunner(
            self.config,
            experiment_root=self.root,
            positions=(self.start.path,),
            completed_backup=None
            if self.trainer.curriculum_state.get("mixed_plan_id")
            else self.root / "original",
            evaluation_suite_directory=self.root / "eval",
        )
        runner.batch_number += 1
        return runner

    def test_repository_root_cannot_be_the_mixed_experiment(self):
        with patch("training.mixed_batch_runner._REPOSITORY", self.root):
            with self.assertRaisesRegex(ValueError, "separate folder"):
                self.runner()
        self.fixture.assert_not_called()

    def test_matching_completed_pair_required_for_resume(self):
        runner = self.runner()
        self.assertEqual(runner.mixed_origin_batch, 12)
        self.trainer.curriculum_state = runner._curriculum_state() | {
            "results_sha256": self.history_digest
        }
        second = self.runner()
        self.assertEqual(second.mixed_origin_batch, 12)
        self.assertEqual(second.batch_number, 14)
        with self.assertRaisesRegex(ValueError, "original mixed"):
            BalancedCurriculumRunner(
                self.trainer,
                self.config,
                checkpoint_path=self.checkpoint,
                csv_path=self.csv,
                playable_model_path=self.root / "hansa_nn_model.pth",
                temporary_directory=self.root / "states",
                failure_directory=self.root / "failures",
            )
        self.fixture.return_value = MixedBatchPlan(125, (self.start,), "fixed-id", frozenset())
        with self.assertRaisesRegex(ValueError, "same saved positions"):
            self.runner()
        self.csv.write_bytes(b"wrong bytes")
        self.fixture.reset_mock()
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.runner()
        self.fixture.assert_not_called()

    def test_refuses_fresh_holdout_collision_and_changed_evaluation_before_play(self):
        board, seats = self.plan.fresh_configurations()[0]
        self.fixture.return_value = replace(
            self.plan, holdout_origins=frozenset({(board, seats, 44)})
        )
        runner = self.runner()
        runner._mixed_generation_start = runner.training_generation_number
        runner._mixed_fresh = runner.mixed_plan.fresh_configurations()
        with patch.object(BalancedCurriculumRunner, "_generate_state") as generate:
            with self.assertRaisesRegex(CurriculumRunError, "held-out evaluation"):
                runner._generate_state(self.stage, 44, self.root)
            generate.assert_not_called()
        with (
            patch(
                "training.mixed_batch_runner.verified_holdout",
                return_value=(frozenset(), "changed"),
            ),
            patch.object(BalancedCurriculumRunner, "_collect_evaluation") as evaluate,
        ):
            with self.assertRaisesRegex(CurriculumRunError, "suite changed"):
                runner._collect_evaluation(self.stage, self.root)
            evaluate.assert_not_called()

    def test_same_fresh_slot_for_retry_and_saved_pair_counts_only_when_complete(self):
        runner = self.runner()
        board = SimpleNamespace(players=[SimpleNamespace(score=0)] * 3)
        expected_arms = (arm(0), arm(2))

        def fresh(stage, directory, *, total_games):
            self.assertEqual(total_games, 250)
            runner._generate_state(stage, 5, directory)
            runner._generate_state(stage, 6, directory)
            self.assertEqual(generate.call_args_list[0].kwargs, generate.call_args_list[1].kwargs)
            self.assertTrue(generate.call_args.kwargs["fresh_only"])
            runner.training_generation_number += 250
            return [{"fresh": True}] * 250, [], 0

        with (
            patch.object(BalancedCurriculumRunner, "_collect_training", side_effect=fresh),
            patch.object(BalancedCurriculumRunner, "_generate_state") as generate,
            patch("training.mixed_batch_runner._file_sha256", return_value="known-digest"),
            patch(
                "training.mixed_batch_runner.message_neutral_position_key",
                return_value="known-board",
            ),
            patch(
                "training.mixed_batch_runner.load_practice_position",
                return_value=(board, {"stage": "mid"}),
            ),
            patch(
                "training.mixed_batch_runner.collect_saved_pair",
                side_effect=CurriculumRunError("unfinished pair"),
            ) as play,
            patch.object(runner, "_trajectory_row", side_effect=[{}, {}]),
            patch.object(runner, "_append_csv") as append,
        ):
            with self.assertRaisesRegex(CurriculumRunError, "unfinished pair"):
                runner._collect_training(self.stage, self.root)
            self.trainer.update_model.assert_not_called()
            self.trainer.save_checkpoint.assert_not_called()
            append.assert_not_called()
            self.assertEqual(runner._mixed_fresh, ())
            play.side_effect = None
            play.return_value = (expected_arms, 1)
            before = runner.training_generation_number
            rows, _, failed_attempts = runner._collect_training(self.stage, self.root)
        self.assertEqual(runner.training_generation_number, before + 250)
        self.trainer.update_model.assert_called_once_with(
            expected_arms, curriculum_maturities=("mid", "mid")
        )
        self.assertEqual(len(rows), 252)
        self.assertEqual(failed_attempts, 1)
        self.assertEqual(
            [r["scenario"] for r in append.call_args.args[0]],
            ["saved_pair_1_rank_1", "saved_pair_1_rank_2"],
        )
        self.assertFalse(
            self.trainer.save_checkpoint.call_args.kwargs["curriculum_state"]["batch_complete"]
        )

    def test_full_internal_batch_records_250_fresh_and_125_matched_pairs(self):
        self.fixture.return_value = MixedBatchPlan(
            124,
            tuple(replace(self.start, setup_seed=i) for i in range(125)),
            "fixed-id",
            frozenset(),
        )
        runner = self.runner()
        board = SimpleNamespace(players=[SimpleNamespace(score=0)] * 3)
        arms = (arm(0), arm(2))
        with (
            patch.object(
                BalancedCurriculumRunner, "_collect_training", return_value=([{}] * 250, [], 0)
            ),
            patch("training.mixed_batch_runner._file_sha256", return_value="known-digest"),
            patch(
                "training.mixed_batch_runner.message_neutral_position_key",
                return_value="known-board",
            ),
            patch(
                "training.mixed_batch_runner.load_practice_position",
                return_value=(board, {"stage": "mid"}),
            ),
            patch(
                "training.mixed_batch_runner.collect_saved_pair", return_value=(arms, 0)
            ) as collect,
            patch.object(
                runner,
                "_trajectory_row",
                side_effect=lambda *args, **kwargs: {"action_seed": kwargs["action_seed"]},
            ),
            patch.object(runner, "_append_csv") as append,
        ):
            rows, _, failed_attempts = runner._collect_training(self.stage, self.root)
        self.assertEqual(len(rows), 500)
        self.assertEqual(failed_attempts, 0)
        self.assertEqual(collect.call_count, 125)
        self.assertEqual(self.trainer.update_model.call_count, 125)
        saved_rows = append.call_args.args[0]
        self.assertEqual(len(saved_rows), 250)
        for slot, (first, second) in enumerate(zip(saved_rows[::2], saved_rows[1::2]), 1):
            self.assertEqual(first["action_seed"], second["action_seed"])
            self.assertEqual(first["scenario"], f"saved_pair_{slot}_rank_1")
            self.assertEqual(second["scenario"], f"saved_pair_{slot}_rank_2")
        self.assertEqual(len({row["action_seed"] for row in saved_rows}), 125)
