import csv
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import random
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock
from weakref import ref

import torch

from ai.observation_schema import observation_schema_metadata

from ai.ai_model import MODEL_CHECKPOINT_FORMAT, MODEL_CHECKPOINT_VERSION
from training.curriculum import (
    CSV_FIELDS,
    DEFAULT_ZERO_EPSILON_TRAINING_FRACTIONS,
    DETAILED_PROFILING_FIELDS,
    MOVE_PICKUP_RANKING_CSV_FIELDS,
    SHADOW_FILTER_CSV_FIELDS,
    CurriculumConfig,
    CurriculumRunner,
    CurriculumRunError,
    CurriculumStage,
    PromotionCriteria,
    Q_RETURN_LOSS_PROTOCOL,
    StateDescriptor,
    ZERO_EPSILON_EXPLORATION_MODE,
    _format_game_numbers,
    _pointless_move_attribution_lines,
    csv_fields,
)
from training.evaluation_records import save_evaluation_record
from training.self_play import (
    ActionLimitExceeded,
    IncompleteGameError,
    NORMAL_MOVE_CAPACITY_TELEMETRY_FIELDS,
    POINTLESS_MOVE_ATTRIBUTION_FIELDS,
    TrainingConfig,
    TRAINING_CHECKPOINT_FORMAT,
    TRAINING_CHECKPOINT_VERSION,
    TrainingProgress,
)
from training.targeted_state_generator import StateGenerationError
from tests.action_helpers import evaluation_state
from tools.run_curriculum_training import (
    training_schedule,
    main as run_curriculum_main,
    parse_args as parse_curriculum_args,
    sleep_computer,
)


VALIDATION_STATE = evaluation_state("map1_3p_near_score")


def completed_trajectory():
    decision = SimpleNamespace(policy_tier=1)
    return SimpleNamespace(
        completed=True,
        completion_reason="normal",
        decisions=(decision,),
        winner_indices=(0,),
        seat_tiers=(1, 3, 5),
        final_scores=(30, 20, 10),
        action_trace=(285,),
        play_seconds=1.0,
        inference_seconds=0.2,
        scoring_seconds=0.3,
        execution_seconds=0.1,
        validation_seconds=0.05,
        observation_seconds=0.1,
        legality_seconds=0.05,
        selection_seconds=0.05,
        context_seconds=0.01,
        reward_seconds=0.05,
        move_action_count=2,
        spent_action_count=5,
        move_ratio=0.4,
        pointless_move_workflows=1,
        pointless_normal_move_workflows=1,
        pointless_move_any2_workflows=0,
        immediate_one_piece_q_undos=2,
        immediate_q_undo_epsilon_pickups=1,
        immediate_q_undo_ranked_pickups=1,
        immediate_q_undo_q1_pickups=1,
        immediate_q1_restores=2,
        immediate_q1_pickup_q1_restores=1,
        immediate_valuable_q1_pickup_q1_restores=1,
        full_multi_piece_q_undos=3,
        full_multi_piece_q_undo_any_exploration=1,
        full_multi_piece_q_undo_entirely_ranked=2,
        normal_move_nominal_capacity_total=8,
        normal_move_movable_pieces_available_total=5,
        normal_move_effective_capacity_total=5,
        normal_move_pieces_moved_total=3,
        normal_move_unused_capacity_total=2,
        single_piece_moves=1,
        single_piece_moves_with_multiple_available=1,
        single_piece_moves_creating_claimable_route=1,
        single_piece_move_claim_conversions=1,
        full_effective_capacity_moves=1,
        under_effective_capacity_moves=1,
        move1_utilization_penalties_applied=4,
        move1_penalties_on_placement=3,
        move1_penalties_on_single_available_initiation=1,
        move_claim_reward_awarded=2,
        move_claim_reward_blocked_already_claimable=1,
        consecutive_move1_pairs=9,
        consecutive_move1_pairs_with_multiple_available=8,
        consecutive_move1_pairs_move2_capacity=1,
        consecutive_move1_pairs_move3_capacity=2,
        consecutive_move1_pairs_move4_capacity=3,
        consecutive_move1_pairs_move5_capacity=3,
        avoidable_extra_move_actions=7,
        move1_scaffold_mask_states=10,
        move1_scaffold_masked_placement_semantic_actions=80,
        move1_scaffold_legal_pickup_semantic_actions=25,
        move1_scaffold_unmasked_q1_pickups=6,
        move1_scaffold_unmasked_q1_placements=4,
        move1_scaffold_unmasked_q1_pickup_fraction=0.6,
        move1_scaffold_unmasked_q1_placement_fraction=0.4,
        move1_scaffold_all_pickups_above_all_placements_fraction=0.2,
        move1_scaffold_margin_satisfied_pair_fraction=0.4,
        move1_scaffold_family_ranking_loss=2.5,
        move1_scaffold_best_pickup_minus_best_placement_mean=-1.5,
        move1_scaffold_best_pickup_minus_best_placement_median=-1.0,
        move1_scaffold_best_pickup_minus_best_placement_p10=-4.0,
        move1_scaffold_best_pickup_minus_best_placement_p90=2.0,
        move1_scaffold_unmasked_top_k_pickup_fraction=0.35,
        move1_scaffold_unmasked_top_k_has_pickup_fraction=0.9,
        repeated_move_penalties=2,
        all_move_turn_penalties=1,
        moves_creating_claimable_route=2,
        move_claim_conversions=1,
        move_claim_conversion_rate=0.5,
    )


def deadlocked_trajectory():
    trajectory = completed_trajectory()
    trajectory.completed = False
    trajectory.completion_reason = "no_replacement_route"
    trajectory.winner_indices = ()
    return trajectory


def action_limited_trajectory():
    trajectory = completed_trajectory()
    trajectory.completed = False
    trajectory.completion_reason = "action_limit"
    trajectory.winner_indices = ()
    return trajectory


class FakeTrainer:
    def __init__(self, *, detailed_profiling=False):
        self.model = FakeModel()
        self.config = TrainingConfig(
            max_actions=10,
            detailed_profiling=detailed_profiling,
        )
        self.progress = TrainingProgress()
        self.progress.last_loss = None
        self.progress.mean_loss = None
        self.curriculum_state = None
        self.rng = random.Random(124)
        self.collect_calls = 0
        self.update_calls = 0
        self.saved_curriculum_state = None
        self.measured_losses = 0
        self.checkpoint_calls = 0

    def collect_game(self, _path, *, failure_callback=None, evaluation=False, **_kwargs):
        self.collect_calls += 1
        self.evaluation_calls = getattr(self, "evaluation_calls", []) + [evaluation]
        if evaluation:
            self.evaluation_rotations = getattr(self, "evaluation_rotations", []) + [
                _kwargs.get("evaluation_tier_rotation")
            ]
            self.capture_action_limits = getattr(self, "capture_action_limits", []) + [
                _kwargs.get("capture_action_limit")
            ]
        self.rng.random()
        self.progress.completed_games += 1
        self.zero_epsilon_calls = getattr(self, "zero_epsilon_calls", []) + [
            _kwargs.get("zero_epsilon", False)
        ]
        trajectory = completed_trajectory()
        trajectory.training_exploration_mode = (
            ZERO_EPSILON_EXPLORATION_MODE
            if _kwargs.get("zero_epsilon", False) and not evaluation
            else "normal"
        )
        return trajectory

    def update_model(self, trajectories, *, curriculum_maturities=None):
        self.update_calls += 1
        self.curriculum_maturities = getattr(self, "curriculum_maturities", []) + list(
            curriculum_maturities or ()
        )
        decision_count = len(trajectories[0].decisions)
        self.last_training_sample_coverage = (
            SimpleNamespace(
                total_decisions=decision_count,
                sampled_decisions=decision_count,
                sampled_fraction=1.0,
            ),
        )
        self.progress.training_updates += 1
        self.progress.last_loss = 12.5
        self.progress.mean_loss = 12.5
        return 12.5

    def trajectory_loss(self, _trajectory):
        self.measured_losses += 1
        return float(self.measured_losses * 10)

    def save_checkpoint(self, path, _states, *, curriculum_state=None):
        self.checkpoint_calls += 1
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "training_checkpoint_format": TRAINING_CHECKPOINT_FORMAT,
                "training_checkpoint_version": TRAINING_CHECKPOINT_VERSION,
                "state_dict": {"test_weight": torch.tensor([1.0])},
                **observation_schema_metadata(),
                "curriculum_state": curriculum_state,
            },
            target,
        )
        self.curriculum_state = curriculum_state
        self.saved_curriculum_state = curriculum_state


class FakeModel:
    def __init__(self):
        self.save_calls = 0

    def save_model(self, path):
        self.save_calls += 1
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_checkpoint_format": MODEL_CHECKPOINT_FORMAT,
                "model_checkpoint_version": MODEL_CHECKPOINT_VERSION,
                "state_dict": {"test_weight": torch.tensor([1.0])},
                **observation_schema_metadata(),
            },
            target,
        )
        return target


class TestRunner(CurriculumRunner):
    __test__ = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.generated_seeds = []
        self.generated_configurations = []

    def _generate_state(self, _stage, seed, _directory, *, map_num=None, player_count=None):
        self.generated_seeds.append(seed)
        self.generated_configurations.append((map_num, player_count))
        return StateDescriptor(
            VALIDATION_STATE,
            None,
            2 if map_num is None else map_num,
            5 if player_count is None else player_count,
            seed,
        )


class CurriculumTrainingTests(unittest.TestCase):
    def test_default_csv_schema_is_compact_and_keeps_raw_counters(self):
        for field in (
            "early_training_action_limit_outcome",
            "sampled_training_fraction",
            *(f"sampled_octile_{index}" for index in range(1, 9)),
            "move_ratio",
            "move_claim_conversion_rate",
            "rolling_mean_loss",
            "starting_position",
            "training_exploration_mode",
            "evaluation_set",
        ):
            self.assertNotIn(field, CSV_FIELDS)
        for field in (
            "curriculum_stage",
            "training_stage",
            "run_type",
            "run_mode",
            "trajectory_decision_count",
            "sampled_training_decision_count",
        ):
            self.assertNotIn(field, CSV_FIELDS)
        self.assertIn("run", CSV_FIELDS)
        self.assertIn("scenario", CSV_FIELDS)
        for field in (
            "total_training_decisions",
            "sampled_training_decisions",
            "move_action_count",
            "spent_action_count",
            "pointless_normal_move_workflows",
            "pointless_move_any2_workflows",
            "immediate_one_piece_q_undos",
            "immediate_q_undo_epsilon_pickups",
            "immediate_q_undo_ranked_pickups",
            "immediate_q_undo_q1_pickups",
            "immediate_q1_restores",
            "immediate_q1_pickup_q1_restores",
            "immediate_valuable_q1_pickup_q1_restores",
            "full_multi_piece_q_undos",
            "full_multi_piece_q_undo_any_exploration",
            "full_multi_piece_q_undo_entirely_ranked",
            "normal_move_nominal_capacity_total",
            "normal_move_movable_pieces_available_total",
            "normal_move_effective_capacity_total",
            "normal_move_pieces_moved_total",
            "normal_move_unused_capacity_total",
            "single_piece_moves",
            "single_piece_moves_with_multiple_available",
            "single_piece_moves_creating_claimable_route",
            "single_piece_move_claim_conversions",
            "full_effective_capacity_moves",
            "under_effective_capacity_moves",
            *NORMAL_MOVE_CAPACITY_TELEMETRY_FIELDS,
            *POINTLESS_MOVE_ATTRIBUTION_FIELDS,
            "move1_utilization_penalties_applied",
            "move1_penalties_on_placement",
            "move1_penalties_on_single_available_initiation",
            "move_claim_reward_awarded",
            "move_claim_reward_blocked_already_claimable",
            "consecutive_move1_pairs",
            "consecutive_move1_pairs_with_multiple_available",
            "consecutive_move1_pairs_move2_capacity",
            "consecutive_move1_pairs_move3_capacity",
            "consecutive_move1_pairs_move4_capacity",
            "consecutive_move1_pairs_move5_capacity",
            "avoidable_extra_move_actions",
            "move1_scaffold_mask_states",
            "move1_scaffold_masked_placement_semantic_actions",
            "move1_scaffold_legal_pickup_semantic_actions",
            "move1_scaffold_unmasked_q1_pickups",
            "move1_scaffold_unmasked_q1_placements",
            "move1_scaffold_unmasked_q1_pickup_fraction",
            "move1_scaffold_unmasked_q1_placement_fraction",
            "move1_scaffold_all_pickups_above_all_placements_fraction",
            "move1_scaffold_margin_satisfied_pair_fraction",
            "move1_scaffold_family_ranking_loss",
            "move1_scaffold_best_pickup_minus_best_placement_mean",
            "move1_scaffold_best_pickup_minus_best_placement_median",
            "move1_scaffold_best_pickup_minus_best_placement_p10",
            "move1_scaffold_best_pickup_minus_best_placement_p90",
            "move1_scaffold_unmasked_top_k_pickup_fraction",
            "move1_scaffold_unmasked_top_k_has_pickup_fraction",
            "moves_creating_claimable_route",
            "move_claim_conversions",
            "shadow_filter_selected_count",
            "shadow_filter_epsilon_selected_count",
            "generation_seconds",
            "play_seconds",
            "learning_seconds",
            "q_loss",
            "policy_loss",
            "total_loss",
            "case_a_family_ranking_samples",
            "case_a_family_ranking_loss",
            "case_a_family_ranking_violating_samples",
            "case_a_family_ranking_violation_fraction",
            "case_a_family_ranking_mean_violating_placements",
            "case_a_family_ranking_mean_violating_pairs",
            "case_a_family_ranking_mean_violating_pair_fraction",
            "case_a_family_ranking_all_pickups_above_all_placements_fraction",
            "case_a_family_ranking_q1_pickup_fraction",
            "case_a_family_ranking_worst_pickup_q_mean",
            "case_a_family_ranking_best_placement_q_mean",
            "case_a_family_ranking_worst_pickup_minus_best_placement_gap_mean",
            "case_a_family_ranking_margin_satisfied_fraction",
            "move_continuation_family_ranking_samples",
            "move_continuation_family_ranking_after_2_pickups",
            "move_continuation_family_ranking_after_3_pickups",
            "move_continuation_family_ranking_after_4_pickups",
            "move_continuation_family_ranking_loss",
            "move_continuation_best_pickup_ranking_loss",
            "move_continuation_family_ranking_violating_samples",
            "move_continuation_family_ranking_violation_fraction",
            "move_continuation_best_pickup_above_all_placements_fraction",
            "move_continuation_q1_pickup_fraction",
            "move_continuation_best_pickup_minus_best_placement_gap_mean",
            "move_continuation_best_pickup_margin_satisfied_fraction",
            "move_continuation_strict_worst_pickup_minus_best_placement_gap_mean",
            "move_continuation_strict_margin_satisfied_fraction",
            *MOVE_PICKUP_RANKING_CSV_FIELDS,
            "policy_q_top1_agreement",
            "policy_top1_q_rank",
            "policy_entropy",
            "policy_top2_mass",
            "policy_top5_mass",
            "policy_top10_mass",
            "policy_trunk_gradient_scale",
        ):
            self.assertIn(field, CSV_FIELDS)
        for field in DETAILED_PROFILING_FIELDS:
            self.assertNotIn(field, CSV_FIELDS)
            self.assertIn(field, csv_fields(detailed_profiling=True))
        for field in (
            "mission_cards_enabled",
            "emperors_favour_enabled",
            "emperors_favour_tiles",
            "bonus_marker_supply_mode",
            "bonus_marker_draw_supply",
            "starting_bonus_marker_routes",
        ):
            self.assertIn(field, CSV_FIELDS)

    def test_shadow_filter_audit_csv_contains_only_flagged_training_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = self.runner(root)
            record = SimpleNamespace(
                decision_index=6,
                action_index=321,
                action_type="PostInteraction",
                semantic_action_indices=(321, 322, 323),
                semantic_q_rank=24,
                q_value=-4.5,
                q_gap_from_best=7.25,
                semantic_policy_rank=13,
                policy_probability=0.01,
                immediate_reward=-5.0,
                local_training_target=-1000.0,
                local_training_adjustment=-200.0,
                reward_to_go=-900.0,
                final_training_target=-1200.0,
                receives_terminal_credit=False,
                terminal_credit_value=0.0,
                acting_player_index=1,
                acting_player_final_score=12,
                acting_player_won=False,
                policy_tier=2,
                used_epsilon=True,
            )
            trajectory = completed_trajectory()
            trajectory.shadow_filter_records = (record,)
            trajectory.shadow_filter_selected_count = 1
            trajectory.shadow_filter_epsilon_selected_count = 1
            trajectory.training_exploration_mode = "normal"
            trajectory.completion_reason = "20_points"
            descriptor = StateDescriptor(
                VALIDATION_STATE,
                None,
                2,
                5,
                123,
                scenario="late+near_score",
            )

            rows = runner._shadow_filter_rows(
                trajectory,
                descriptor,
                runner.config.stages[0],
                retry_count=2,
                game_number=17,
            )
            runner._append_shadow_filter_csv(rows)

            with (root / "filter_shadow.csv").open(newline="", encoding="utf-8") as source:
                written = list(csv.DictReader(source))
            self.assertEqual(tuple(written[0]), SHADOW_FILTER_CSV_FIELDS)
            self.assertEqual(len(written), 1)
            self.assertEqual(written[0]["game#"], "17")
            self.assertEqual(written[0]["run"], "training_late")
            self.assertEqual(written[0]["game_maturity"], "late")
            self.assertEqual(written[0]["decision_number"], "7")
            self.assertEqual(json.loads(written[0]["semantic_action_indices"]), [321, 322, 323])
            self.assertEqual(written[0]["would_filter"], "True")
            self.assertEqual(written[0]["final_training_target"], "-1200.0")
            self.assertEqual(written[0]["used_epsilon"], "True")

    def test_zero_epsilon_training_schedule_is_configurable_and_validated(self):
        self.assertEqual(
            dict(CurriculumConfig().zero_epsilon_training_fractions),
            {"fresh": 0.05, "early": 0.05, "mid": 0.05, "late": 0.50, "end": 1.00},
        )
        self.assertEqual(
            parse_curriculum_args(
                ["--zero-epsilon-training-percentage", "12.5"]
            ).zero_epsilon_training_percentage,
            12.5,
        )
        maturity_args = parse_curriculum_args(
            [
                "--fresh-zero-epsilon-training-percentage",
                "6",
                "--early-zero-epsilon-training-percentage",
                "7",
                "--mid-zero-epsilon-training-percentage",
                "8",
                "--late-zero-epsilon-training-percentage",
                "40",
                "--end-zero-epsilon-training-percentage",
                "100",
            ]
        )
        self.assertEqual(
            (
                maturity_args.fresh_zero_epsilon_training_percentage,
                maturity_args.early_zero_epsilon_training_percentage,
                maturity_args.mid_zero_epsilon_training_percentage,
                maturity_args.late_zero_epsilon_training_percentage,
                maturity_args.end_zero_epsilon_training_percentage,
            ),
            (6.0, 7.0, 8.0, 40.0, 100.0),
        )
        with self.assertRaises(ValueError):
            CurriculumConfig(
                zero_epsilon_training_fractions=(("fresh", -0.01),)
                + DEFAULT_ZERO_EPSILON_TRAINING_FRACTIONS[1:]
            )
        with self.assertRaises(ValueError):
            CurriculumConfig(
                zero_epsilon_training_fractions=(("fresh", 1.01),)
                + DEFAULT_ZERO_EPSILON_TRAINING_FRACTIONS[1:]
            )

    def test_detailed_profiling_cli_is_disabled_by_default_and_opt_in(self):
        self.assertFalse(parse_curriculum_args([]).detailed_profiling)
        self.assertTrue(parse_curriculum_args(["--detailed-profiling"]).detailed_profiling)

    def test_shadow_filter_audit_cli_is_disabled_by_default_and_opt_in(self):
        self.assertFalse(parse_curriculum_args([]).shadow_filter_audit)
        self.assertTrue(parse_curriculum_args(["--shadow-filter-audit"]).shadow_filter_audit)

    def test_evaluation_sleep_schedule_is_enabled_by_default_and_can_be_disabled(self):
        self.assertFalse(parse_curriculum_args([]).disable_evaluation_sleep)
        self.assertTrue(
            parse_curriculum_args(["--disable-evaluation-sleep"]).disable_evaluation_sleep
        )

    def test_schedule_only_enabled_on_windows_unless_disabled(self):
        with mock.patch("tools.run_curriculum_training.sys.platform", "linux"):
            self.assertIsNone(training_schedule(False))
        with mock.patch("tools.run_curriculum_training.sys.platform", "win32"):
            self.assertIsNone(training_schedule(True))
            self.assertIsNotNone(training_schedule(False))

    @mock.patch("tools.run_curriculum_training.sys.platform", "win32")
    @mock.patch("tools.run_curriculum_training.ctypes.WinDLL", create=True)
    def test_scheduled_sleep_requests_suspend_not_hibernate_or_shutdown(self, win_dll):
        set_suspend_state = win_dll.return_value.SetSuspendState
        set_suspend_state.return_value = True

        sleep_computer()

        win_dll.assert_called_once_with("PowrProf.dll", use_last_error=True)
        set_suspend_state.assert_called_once_with(False, False, False)

    def test_saved_game_numbers_are_compact_but_preserve_gaps(self):
        self.assertEqual(_format_game_numbers([16, 17, 18, 19, 20]), "16-20")
        self.assertEqual(_format_game_numbers([2, 3, 5]), "2, 3, and 5")

    def test_pointless_move_attribution_summary_uses_consistent_source_denominators(self):
        trajectory = SimpleNamespace(
            move_action_count=10,
            pointless_normal_move_workflows=3,
            pointless_move_attribution={
                "pointless_audit_all_ranked_top_k_moves": 8,
                "pointless_audit_all_epsilon_random_moves": 2,
                "pointless_audit_ranked_top_k_moves": 2,
                "pointless_audit_epsilon_random_moves": 1,
                "pointless_audit_q1_moves": 2,
                "pointless_audit_exploration_unranked_moves": 1,
                "pointless_audit_exact_restoration_moves": 2,
                "pointless_audit_equivalent_rearrangement_moves": 1,
                "pointless_audit_move1_moves": 3,
            },
        )

        rendered = "\n".join(_pointless_move_attribution_lines((("fresh", trajectory),)))

        self.assertIn("pointless rate / 100 normal Moves: 30.0%", rendered)
        self.assertIn("ranked Top-K: 2 / 8 pointless (25.0%)", rendered)
        self.assertIn("epsilon/random: 1 / 2 pointless (50.0%)", rendered)
        self.assertIn("fresh 3/10 (30.0%)", rendered)

    def test_evaluation_tier_rotation_advances_each_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = FakeTrainer()
            runner = self.runner(Path(directory), trainer, iterations=2)
            messages = []
            runner.progress_callback = messages.append

            runner.run()

            self.assertEqual(trainer.evaluation_rotations, [0, 1])
            warnings = [line for line in messages if "no fixed evaluation manifest" in line]
            self.assertEqual(len(warnings), 1)
            self.assertIn("suite version 0", warnings[0])

    def test_evaluation_restores_trainer_config_progress_and_rng(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            trainer.config = replace(trainer.config, max_actions=12_345)
            runner = self.runner(root, trainer)
            original_config = trainer.config
            original_progress = deepcopy(trainer.progress)
            original_rng_state = trainer.rng.getstate()

            runner._collect_evaluation(runner.config.stages[0], root / "evaluation-run")

            self.assertIs(trainer.config, original_config)
            self.assertEqual(trainer.progress, original_progress)
            self.assertEqual(trainer.rng.getstate(), original_rng_state)

    def test_evaluation_releases_prior_decisions_after_loss_metrics_and_archive(self):
        class Decision:
            policy_tier = 1

        test = self
        references = []
        expected = []

        class TrackingTrainer(FakeTrainer):
            def collect_game(self, path, *, evaluation=False, **kwargs):
                test.assertTrue(all(reference() is None for reference in references))
                trajectory = super().collect_game(path, evaluation=evaluation, **kwargs)
                if self.collect_calls == 1:
                    trajectory = deadlocked_trajectory()
                else:
                    trajectory.explicit_bonus_end_turn = True
                    trajectory.britannia_rules_version = 1
                decision = Decision()
                trajectory.decisions = (decision,)
                references.append(ref(decision))
                if trajectory.completed:
                    expected.append({**vars(trajectory), "decisions": ()})
                return trajectory

            def trajectory_loss(self, trajectory):
                test.assertEqual(len(trajectory.decisions), 1)
                test.assertIs(references[-1](), trajectory.decisions[0])
                return super().trajectory_loss(trajectory)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = TrackingTrainer()
            runner = self.runner(root, trainer, evaluation_games_per_batch=3)
            runner.batch_number = 1
            runner.evaluation_record_directory = root / "records"

            rows, summaries, incomplete = runner._collect_evaluation(
                runner.config.stages[0], root / "evaluation-run"
            )
            self.assertEqual(incomplete, 1)
            self.assertEqual(trainer.collect_calls, 4)
            self.assertEqual(trainer.measured_losses, 3)
            self.assertEqual(trainer.update_calls, 0)
            self.assertEqual([vars(summary) for summary in summaries], expected)
            self.assertTrue(all(reference() is None for reference in references))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["retry_count"], 1)
            self.assertEqual([row["action_count"] for row in rows], [1, 1, 1])
            for row, summary in zip(rows, summaries):
                duplicate = save_evaluation_record(
                    root / "comparison", VALIDATION_STATE, summary, row
                )
                original = runner.evaluation_record_directory / duplicate.relative_to(
                    root / "comparison"
                )
                self.assertEqual(original.read_bytes(), duplicate.read_bytes())
            expected_summaries = tuple(SimpleNamespace(**values) for values in expected)
            self.assertEqual(
                runner._should_promote([], rows, summaries, 0),
                runner._should_promote([], rows, expected_summaries, 0),
            )

    def test_fresh_fixed_evaluation_is_distinct_and_never_updates_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation = root / "evaluation"
            evaluation.mkdir()
            manifest = [
                {
                    "save_file": "standard.hansa",
                    "metadata_file": "standard.json",
                    "map_num": 1,
                    "player_count": 3,
                    "seed": 100,
                    "scenario": "near_score",
                    "suite_version": 5,
                    "evaluation_set": "mid_late_end",
                    "mission_cards": True,
                    "emperors_favour": False,
                    "promo_markers": True,
                    "bonus_marker_setup": None,
                },
                {
                    "save_file": "fresh.hansa",
                    "metadata_file": "fresh.json",
                    "map_num": 2,
                    "player_count": 5,
                    "seed": 200,
                    "scenario": "fresh_game",
                    "suite_version": 10,
                    "evaluation_set": "fresh",
                    "mission_cards": False,
                    "emperors_favour": True,
                    "promo_markers": True,
                    "bonus_marker_setup": "all_promos",
                },
                {
                    "save_file": "removed-mixed.hansa",
                    "metadata_file": "removed-mixed.json",
                    "map_num": 3,
                    "player_count": 4,
                    "seed": 300,
                    "scenario": "mixed_development",
                    "suite_version": 8,
                    "evaluation_set": "mixed_development",
                },
            ]
            (evaluation / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            trainer = FakeTrainer()
            runner = self.runner(root, trainer)
            messages = []
            runner.progress_callback = messages.append

            runner.run()

            self.assertFalse(any("no fixed evaluation manifest" in line for line in messages))
            self.assertEqual(trainer.update_calls, 1)
            self.assertEqual(trainer.evaluation_calls, [False, True, True])
            self.assertEqual(trainer.capture_action_limits, [False, True])
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            evaluation_rows = [row for row in rows if row["run"].startswith("evaluation_")]
            self.assertEqual(
                [row["run"] for row in evaluation_rows],
                ["evaluation_mid_late_end", "evaluation_fresh"],
            )
            self.assertEqual([row["evaluation_suite_size"] for row in evaluation_rows], ["1", "1"])
            self.assertEqual(
                [
                    (
                        row["mission_cards_enabled"],
                        row["emperors_favour_enabled"],
                        row["bonus_marker_supply_mode"],
                    )
                    for row in evaluation_rows
                ],
                [("True", "False", "mixed"), ("False", "True", "all_promos")],
            )

    def test_fresh_evaluation_timeout_is_recorded_without_training(self):
        class FreshTimeoutTrainer(FakeTrainer):
            def collect_game(self, path, *, failure_callback=None, evaluation=False, **kwargs):
                trajectory = super().collect_game(
                    path,
                    failure_callback=failure_callback,
                    evaluation=evaluation,
                    **kwargs,
                )
                return action_limited_trajectory() if evaluation else trajectory

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation = root / "evaluation"
            evaluation.mkdir()
            manifest = [
                {
                    "save_file": "fresh.hansa",
                    "metadata_file": "fresh.json",
                    "map_num": 3,
                    "player_count": 4,
                    "seed": 300,
                    "scenario": "fresh_game",
                    "suite_version": 10,
                    "evaluation_set": "fresh",
                }
            ]
            (evaluation / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            trainer = FreshTimeoutTrainer()
            self.runner(root, trainer).run()

            self.assertEqual(trainer.update_calls, 1)
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            fresh = next(row for row in rows if row["run"] == "evaluation_fresh")
            self.assertEqual(fresh["completion_reason"], "action_limit")
            self.assertNotIn("timeout", fresh)
            self.assertEqual(fresh["mission_cards_enabled"], "")
            self.assertEqual(fresh["emperors_favour_enabled"], "")
            self.assertEqual(fresh["bonus_marker_supply_mode"], "")

    def test_existing_windows_utf8_csv_header_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "results.csv"
            csv_path.write_text("game#,batch#\n7,3\n", encoding="utf-8-sig")

            runner = self.runner(root)

            self.assertEqual(runner.report_game_number, 7)
            self.assertEqual(runner.report_batch_number, 3)

    def test_streamed_history_preserves_modern_and_legacy_resume_counters(self):
        histories = (
            (
                "game#,batch#,run\n99,2,training_fresh\n5,7,evaluation_fresh\n22,1,training_fresh\n",
                (99, 7),
            ),
            ("game#,batch#,run\n", (0, 0)),
            ("", (0, 0)),
        )
        for history, expected in histories:
            for legacy in (False, True):
                with self.subTest(history=history, legacy=legacy):
                    with tempfile.TemporaryDirectory() as directory:
                        root = Path(directory)
                        path = root / "results.csv"
                        path.write_text(history, encoding="utf-8-sig")
                        trainer = FakeTrainer()
                        trainer.curriculum_state = {"batch_number": 4}
                        if not legacy:
                            trainer.curriculum_state["batch_complete"] = True
                        runner = self.runner(root, trainer)
                        self.assertEqual(
                            (runner.report_game_number, runner.report_batch_number),
                            expected,
                        )
                        self.assertEqual(path.read_text(encoding="utf-8-sig"), history)

    def test_missing_results_restarts_log_from_completed_checkpoint(self):
        for keep_backup in (False, True):
            with self.subTest(keep_backup=keep_backup):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    trainer = FakeTrainer()
                    self.runner(root, trainer).run()
                    csv_path = root / "results.csv"
                    old_results = csv_path.read_bytes()
                    old_backup = root / "backups/batch_0001"
                    if not keep_backup:
                        shutil.rmtree(old_backup)
                    csv_path.unlink()
                    model, rng_state = trainer.model, trainer.rng.getstate()
                    trainer.optimizer = optimizer = object()
                    progress = deepcopy(trainer.progress)
                    saved_game_number = trainer.curriculum_state["game_number"]

                    runner = self.runner(root, trainer)

                    self.assertEqual(
                        (runner.game_number, runner.batch_number), (saved_game_number, 1)
                    )
                    self.assertEqual(
                        (runner.report_game_number, runner.report_batch_number),
                        (saved_game_number, 1),
                    )
                    self.assertFalse(csv_path.exists())
                    self.assertIs(trainer.model, model)
                    self.assertIs(trainer.optimizer, optimizer)
                    self.assertEqual(trainer.rng.getstate(), rng_state)
                    self.assertEqual(trainer.progress, progress)
                    runner.run()
                    with csv_path.open(newline="", encoding="utf-8") as source:
                        rows = list(csv.DictReader(source))
                    self.assertTrue(rows[0]["run"].startswith("training_"))
                    self.assertEqual(
                        (rows[0]["game#"], rows[0]["batch#"]), (str(saved_game_number + 1), "2")
                    )
                    self.assertEqual({row["batch#"] for row in rows}, {"2"})
                    self.assertEqual(
                        (root / "backups/batch_0002/results.csv").read_bytes(),
                        csv_path.read_bytes(),
                    )
                    self.assertEqual(
                        trainer.curriculum_state["results_sha256"],
                        hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                    )
                    if keep_backup:
                        self.assertEqual((old_backup / "results.csv").read_bytes(), old_results)
                    else:
                        self.assertFalse(old_backup.exists())

    def test_results_appearing_during_resume_cannot_overwrite_completed_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            prior = self.runner(root, trainer)
            prior.run()
            files = (prior.checkpoint_path, prior.playable_model_path)
            previous_bytes = [path.read_bytes() for path in files]
            writes = (trainer.checkpoint_calls, trainer.model.save_calls)
            prior.csv_path.unlink()

            resumed = self.runner(root, trainer)
            prior.csv_path.write_text("results from another process")
            with self.assertRaises(FileExistsError):
                resumed.run()

            self.assertEqual([path.read_bytes() for path in files], previous_bytes)
            self.assertEqual((trainer.checkpoint_calls, trainer.model.save_calls), writes)
            self.assertEqual(prior.csv_path.read_text(), "results from another process")

    def test_missing_results_change_does_not_accept_mismatch_partial_or_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            original = self.runner(root, trainer)
            self.write_backup_sources(original)
            path = original.csv_path
            trainer.curriculum_state = {"batch_complete": True, "results_sha256": "0" * 64}
            path.write_text("wrong CSV")
            with self.assertRaisesRegex(ValueError, "Checkpoint and results CSV do not match"):
                self.runner(root, trainer)
            self.assertEqual(path.read_text(), "wrong CSV")
            path.unlink()
            path.mkdir()
            with self.assertRaisesRegex(ValueError, "Checkpoint and results CSV do not match"):
                self.runner(root, trainer)
            path.rmdir()
            trainer.curriculum_state["batch_complete"] = False
            with self.assertRaisesRegex(ValueError, "unfinished curriculum batch"):
                self.runner(root, trainer)
            trainer.curriculum_state["batch_complete"] = True
            for digest in (None, "", "g" * 64):
                with self.subTest(digest=digest):
                    trainer.curriculum_state["results_sha256"] = digest
                    with self.assertRaisesRegex(
                        ValueError, "Checkpoint and results CSV do not match"
                    ):
                        self.runner(root, trainer)
            trainer.curriculum_state["results_sha256"] = "0" * 64
            original.playable_model_path.unlink()
            with self.assertRaisesRegex(ValueError, "playable model"):
                self.runner(root, trainer)
            self.assertFalse(path.exists())
            self.assertEqual(trainer.checkpoint_calls, 0)
            self.assertEqual(trainer.update_calls, 0)

    def test_streamed_history_rejects_legacy_incomplete_and_malformed_rows(self):
        cases = (
            (
                "game#,batch#,run\n1,1,evaluation_fresh\n2,2,training_fresh\n",
                ValueError,
                "Legacy checkpoint has no evaluation",
            ),
            ("game#,batch#\ninvalid,1\n", ValueError, "invalid literal"),
            ("game#,batch#\n1,invalid\n", ValueError, "invalid literal"),
            ("game#\n1\n", KeyError, "batch#"),
        )
        for history, exception, match in cases:
            with self.subTest(history=history):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    path = root / "results.csv"
                    path.write_text(history, encoding="utf-8")
                    trainer = FakeTrainer()
                    trainer.curriculum_state = {"batch_number": 4}
                    with self.assertRaisesRegex(exception, match):
                        self.runner(root, trainer)
                    self.assertEqual(path.read_text(encoding="utf-8"), history)

    def test_default_near_end_action_limit_is_ten_thousand(self):
        self.assertEqual(CurriculumConfig().stages[0].action_limit, 10_000)
        self.assertEqual(CurriculumConfig().stages[1].action_limit, 10_000)
        self.assertEqual(CurriculumConfig().stages[0].score_range, (10, 17))

    def test_fresh_training_option_is_not_available(self):
        self.assertFalse(hasattr(parse_curriculum_args([]), "fresh"))
        with self.assertRaises(SystemExit):
            parse_curriculum_args(["--fresh"])

    def test_existing_csv_is_migrated_to_compact_schema_and_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "results.csv"
            runner = self.runner(root)
            csv_path.write_text(
                "game#,curriculum_stage,training_stage,run_type,run_mode,"
                "training_exploration_mode,evaluation_set,trajectory_decision_count,"
                "sampled_training_decision_count\n"
                "1,early+score_focus,early,training,training_zero_epsilon,"
                "zero_epsilon,,4096,1024\n"
                "2,near_score,end,training_timeout,training_normal,,,2048,1024\n",
                encoding="utf-8",
            )

            runner._append_csv(
                (
                    {
                        "game#": 3,
                        "run": "training_end",
                        "starting_turn": 8,
                        "ending_turn": 10,
                        "turn_count": 3,
                    },
                )
            )

            with csv_path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([row["game#"] for row in rows], ["1", "2", "3"])
            self.assertIn("play_seconds", rows[0])
            self.assertEqual([row["earned_upgrades_by_seat"] for row in rows], ["", "", ""])
            self.assertEqual(rows[0]["run"], "training_early_zero_epsilon")
            self.assertEqual(rows[0]["scenario"], "score_focus")
            self.assertEqual(rows[0]["total_training_decisions"], "4096")
            self.assertEqual(rows[0]["sampled_training_decisions"], "1024")
            self.assertEqual(rows[1]["run"], "training_end")
            self.assertEqual(rows[1]["completion_reason"], "action_limit")
            self.assertNotIn("training_exploration_mode", rows[0])
            turn_fields = ("starting_turn", "ending_turn", "turn_count")
            for row in rows[:2]:
                self.assertEqual(tuple(row[field] for field in turn_fields), ("", "", ""))
            self.assertEqual(tuple(rows[2][field] for field in turn_fields), ("8", "10", "3"))

    def test_csv_timing_values_are_rounded_to_hundredths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = self.runner(root)
            runner.trainer.progress.last_case_a_family_ranking_samples = 12
            runner.trainer.progress.last_case_a_family_ranking_loss = 3.5
            runner.trainer.progress.last_case_a_family_ranking_violating_samples = 9
            runner.trainer.progress.last_case_a_family_ranking_violation_fraction = 0.75
            runner.trainer.progress.last_case_a_family_ranking_mean_violating_placements = 2.25
            runner.trainer.progress.last_case_a_family_ranking_mean_violating_pairs = 5.5
            runner.trainer.progress.last_case_a_family_ranking_mean_violating_pair_fraction = 0.625
            runner.trainer.progress.last_case_a_family_ranking_all_pickups_above_all_placements_fraction = 0.2
            runner.trainer.progress.last_case_a_family_ranking_q1_pickup_fraction = 0.7
            runner.trainer.progress.last_case_a_family_ranking_worst_pickup_q_mean = 4.25
            runner.trainer.progress.last_case_a_family_ranking_best_placement_q_mean = 3.5
            runner.trainer.progress.last_case_a_family_ranking_worst_pickup_minus_best_placement_gap_mean = 0.75
            runner.trainer.progress.last_case_a_family_ranking_margin_satisfied_fraction = 0.6
            runner.trainer.progress.last_move_continuation_family_ranking_samples = 8
            runner.trainer.progress.last_move_continuation_family_ranking_after_2_pickups = 4
            runner.trainer.progress.last_move_continuation_family_ranking_after_3_pickups = 3
            runner.trainer.progress.last_move_continuation_family_ranking_after_4_pickups = 1
            runner.trainer.progress.last_move_continuation_family_ranking_loss = 2.75
            runner.trainer.progress.last_move_continuation_best_pickup_ranking_loss = 2.75
            runner.trainer.progress.last_move_continuation_family_ranking_violating_samples = 6
            runner.trainer.progress.last_move_continuation_family_ranking_violation_fraction = 0.75
            runner.trainer.progress.last_move_continuation_best_pickup_above_all_placements_fraction = 0.25
            runner.trainer.progress.last_move_continuation_q1_pickup_fraction = 0.375
            runner.trainer.progress.last_move_continuation_best_pickup_minus_best_placement_gap_mean = 0.5
            runner.trainer.progress.last_move_continuation_best_pickup_margin_satisfied_fraction = (
                0.4
            )
            runner.trainer.progress.last_move_continuation_strict_worst_pickup_minus_best_placement_gap_mean = -1.25
            runner.trainer.progress.last_move_continuation_strict_margin_satisfied_fraction = 0.15
            runner.trainer.progress.last_move_pickup_ranking_samples = 20
            runner.trainer.progress.last_move_pickup_ranking_loss = 1.5
            runner.trainer.progress.last_move_pickup_ranking_eligible_effective_batches = 3
            runner.trainer.progress.last_move_pickup_ranking_mean_present_depth_count = 2.5
            runner.trainer.progress.last_move_pickup_ranking_margin_satisfied_fraction = 0.55
            runner.trainer.progress.last_base_q_samples = 20
            runner.trainer.progress.last_move_continuation_base_q_samples = 3
            runner.trainer.progress.last_move_continuation_base_q_h2_samples = 1
            runner.trainer.progress.last_move_continuation_base_q_h3_samples = 1
            runner.trainer.progress.last_move_continuation_base_q_h4_samples = 1
            runner.trainer.progress.last_q_primary_grad_norm_preclip = 2644.0
            runner.trainer.progress.last_q_primary_grad_clip_scale = 0.00038
            runner.trainer.progress.last_q_primary_grad_norm_postclip = 1.0
            runner.trainer.progress.last_move_ranking_grad_norm_preclip = 134.0
            runner.trainer.progress.last_move_ranking_grad_clip_scale = 0.00746
            runner.trainer.progress.last_move_ranking_grad_norm_postclip = 1.0
            runner.trainer.progress.last_q_primary_move_ranking_grad_cosine = -0.125
            runner.trainer.progress.last_q_combined_grad_norm_after_independent_clip = 1.32
            runner.trainer.progress.last_move_pickup_ranking_holding_4_samples = 2
            runner.trainer.progress.last_move_pickup_ranking_holding_4_loss = 1.25
            runner.trainer.progress.last_move_pickup_ranking_holding_4_best_pickup_ranking_loss = (
                1.25
            )
            runner.trainer.progress.last_move_pickup_ranking_holding_4_best_pickup_minus_best_placement_gap_mean = 0.75
            runner.trainer.progress.last_move_pickup_ranking_holding_4_best_pickup_margin_satisfied_fraction = 0.5
            runner.trainer.progress.last_move_pickup_ranking_holding_4_strict_worst_pickup_minus_best_placement_gap_mean = -2.0
            runner.trainer.progress.last_move_pickup_ranking_holding_4_strict_margin_satisfied_fraction = 0.25
            runner.trainer.progress.last_move_pickup_ranking_holding_4_weighted_contribution = 0.2
            runner.trainer.progress.last_move_pickup_ranking_holding_4_best_pickup_q_mean = 3.0
            runner.trainer.progress.last_move_pickup_ranking_holding_4_ordinary_target_mean = -500.0
            runner.trainer.progress.last_pointless_final_placement_ranking_samples = 7
            runner.trainer.progress.last_pointless_final_placement_ranking_loss = 1.75
            runner.trainer.progress.last_pointless_final_placement_restorative_q1_fraction = 0.5
            runner.trainer.progress.last_pointless_final_placement_margin_satisfied_fraction = 0.25
            runner.trainer.progress.last_pointless_final_placement_q_gap_mean = 0.125
            runner.trainer.progress.last_pointless_final_placement_immediate_q_undo_samples = 3
            runner.trainer.progress.last_pointless_final_placement_multi_piece_samples = 4
            runner.trainer.progress.last_pointless_final_placement_exact_restoration_samples = 5
            runner.trainer.progress.last_pointless_final_placement_equivalent_rearrangement_samples = 2
            trajectory = completed_trajectory()
            trajectory.pointless_move_attribution = {
                "pointless_audit_all_ranked_top_k_moves": 5,
                "pointless_audit_ranked_top_k_moves": 2,
                "pointless_audit_q1_moves": 1,
                "pointless_audit_exact_restoration_moves": 2,
                "pointless_audit_move1_moves": 2,
            }
            for index, field in enumerate(NORMAL_MOVE_CAPACITY_TELEMETRY_FIELDS, start=1):
                setattr(trajectory, field, index)
            row = runner._trajectory_row(
                trajectory,
                StateDescriptor(VALIDATION_STATE, None, 2, 5, 1, "near_bonus_markers"),
                runner.config.stages[0],
                "training",
                0,
                None,
                1,
                generation_seconds=0.123456,
                learning_seconds=0.987654,
            )

            self.assertEqual(row["generation_seconds"], 0.12)
            self.assertEqual(row["learning_seconds"], 0.99)
            self.assertEqual(row["run"], "training_end")
            self.assertEqual(row["scenario"], "near_bonus_markers")
            self.assertEqual(row["move_action_count"], 2)
            self.assertEqual(row["spent_action_count"], 5)
            self.assertEqual(row["pointless_move_workflows"], 1)
            self.assertEqual(row["pointless_normal_move_workflows"], 1)
            self.assertEqual(row["pointless_move_any2_workflows"], 0)
            self.assertEqual(row["immediate_one_piece_q_undos"], 2)
            self.assertEqual(row["immediate_q1_pickup_q1_restores"], 1)
            self.assertEqual(row["immediate_valuable_q1_pickup_q1_restores"], 1)
            self.assertEqual(row["full_multi_piece_q_undos"], 3)
            self.assertEqual(row["full_multi_piece_q_undo_any_exploration"], 1)
            self.assertEqual(row["full_multi_piece_q_undo_entirely_ranked"], 2)
            self.assertEqual(row["normal_move_nominal_capacity_total"], 8)
            self.assertEqual(row["normal_move_movable_pieces_available_total"], 5)
            self.assertEqual(row["normal_move_effective_capacity_total"], 5)
            self.assertEqual(row["normal_move_pieces_moved_total"], 3)
            self.assertEqual(row["normal_move_unused_capacity_total"], 2)
            self.assertEqual(row["single_piece_moves"], 1)
            self.assertEqual(row["single_piece_moves_with_multiple_available"], 1)
            self.assertEqual(row["single_piece_moves_creating_claimable_route"], 1)
            self.assertEqual(row["single_piece_move_claim_conversions"], 1)
            self.assertEqual(row["full_effective_capacity_moves"], 1)
            self.assertEqual(row["under_effective_capacity_moves"], 1)
            for index, field in enumerate(NORMAL_MOVE_CAPACITY_TELEMETRY_FIELDS, start=1):
                self.assertEqual(row[field], index)
            self.assertEqual(row["pointless_audit_all_ranked_top_k_moves"], 5)
            self.assertEqual(row["pointless_audit_ranked_top_k_moves"], 2)
            self.assertEqual(row["pointless_audit_q1_moves"], 1)
            self.assertEqual(row["pointless_audit_exact_restoration_moves"], 2)
            self.assertEqual(row["pointless_audit_move1_moves"], 2)
            self.assertEqual(row["move1_utilization_penalties_applied"], 4)
            self.assertEqual(row["move1_penalties_on_placement"], 3)
            self.assertEqual(row["move1_penalties_on_single_available_initiation"], 1)
            self.assertEqual(row["move_claim_reward_awarded"], 2)
            self.assertEqual(row["move_claim_reward_blocked_already_claimable"], 1)
            self.assertEqual(row["consecutive_move1_pairs"], 9)
            self.assertEqual(row["consecutive_move1_pairs_with_multiple_available"], 8)
            self.assertEqual(row["consecutive_move1_pairs_move2_capacity"], 1)
            self.assertEqual(row["consecutive_move1_pairs_move3_capacity"], 2)
            self.assertEqual(row["consecutive_move1_pairs_move4_capacity"], 3)
            self.assertEqual(row["consecutive_move1_pairs_move5_capacity"], 3)
            self.assertEqual(row["avoidable_extra_move_actions"], 7)
            self.assertEqual(row["move1_scaffold_mask_states"], 10)
            self.assertEqual(row["move1_scaffold_masked_placement_semantic_actions"], 80)
            self.assertEqual(row["move1_scaffold_legal_pickup_semantic_actions"], 25)
            self.assertEqual(row["move1_scaffold_unmasked_q1_pickups"], 6)
            self.assertEqual(row["move1_scaffold_unmasked_q1_placements"], 4)
            self.assertEqual(row["move1_scaffold_unmasked_q1_pickup_fraction"], 0.6)
            self.assertEqual(row["move1_scaffold_unmasked_q1_placement_fraction"], 0.4)
            self.assertEqual(
                row["move1_scaffold_all_pickups_above_all_placements_fraction"],
                0.2,
            )
            self.assertEqual(row["move1_scaffold_margin_satisfied_pair_fraction"], 0.4)
            self.assertEqual(row["move1_scaffold_family_ranking_loss"], 2.5)
            self.assertEqual(
                row["move1_scaffold_best_pickup_minus_best_placement_mean"],
                -1.5,
            )
            self.assertEqual(
                row["move1_scaffold_best_pickup_minus_best_placement_median"],
                -1.0,
            )
            self.assertEqual(row["move1_scaffold_best_pickup_minus_best_placement_p10"], -4.0)
            self.assertEqual(row["move1_scaffold_best_pickup_minus_best_placement_p90"], 2.0)
            self.assertEqual(row["move1_scaffold_unmasked_top_k_pickup_fraction"], 0.35)
            self.assertEqual(
                row["move1_scaffold_unmasked_top_k_has_pickup_fraction"],
                0.9,
            )
            self.assertEqual(row["repeated_move_penalties"], 2)
            self.assertEqual(row["all_move_turn_penalties"], 1)
            self.assertEqual(row["moves_creating_claimable_route"], 2)
            self.assertEqual(row["move_claim_conversions"], 1)
            self.assertEqual(row["case_a_family_ranking_samples"], 12)
            self.assertEqual(row["case_a_family_ranking_loss"], 3.5)
            self.assertEqual(row["case_a_family_ranking_violating_samples"], 9)
            self.assertEqual(row["case_a_family_ranking_violation_fraction"], 0.75)
            self.assertEqual(
                row["case_a_family_ranking_mean_violating_placements"],
                2.25,
            )
            self.assertEqual(row["case_a_family_ranking_mean_violating_pairs"], 5.5)
            self.assertEqual(
                row["case_a_family_ranking_mean_violating_pair_fraction"],
                0.625,
            )
            self.assertEqual(
                row["case_a_family_ranking_all_pickups_above_all_placements_fraction"],
                0.2,
            )
            self.assertEqual(row["case_a_family_ranking_q1_pickup_fraction"], 0.7)
            self.assertEqual(row["case_a_family_ranking_worst_pickup_q_mean"], 4.25)
            self.assertEqual(row["case_a_family_ranking_best_placement_q_mean"], 3.5)
            self.assertEqual(
                row["case_a_family_ranking_worst_pickup_minus_best_placement_gap_mean"],
                0.75,
            )
            self.assertEqual(
                row["case_a_family_ranking_margin_satisfied_fraction"],
                0.6,
            )
            self.assertEqual(row["move_continuation_family_ranking_samples"], 8)
            self.assertEqual(row["move_continuation_family_ranking_after_2_pickups"], 4)
            self.assertEqual(row["move_continuation_family_ranking_after_3_pickups"], 3)
            self.assertEqual(row["move_continuation_family_ranking_after_4_pickups"], 1)
            self.assertEqual(row["move_continuation_family_ranking_loss"], 2.75)
            self.assertEqual(row["move_continuation_best_pickup_ranking_loss"], 2.75)
            self.assertEqual(row["move_continuation_family_ranking_violating_samples"], 6)
            self.assertEqual(row["move_continuation_family_ranking_violation_fraction"], 0.75)
            self.assertEqual(
                row["move_continuation_best_pickup_above_all_placements_fraction"],
                0.25,
            )
            self.assertEqual(row["move_continuation_q1_pickup_fraction"], 0.375)
            self.assertEqual(
                row["move_continuation_best_pickup_minus_best_placement_gap_mean"],
                0.5,
            )
            self.assertEqual(
                row["move_continuation_best_pickup_margin_satisfied_fraction"],
                0.4,
            )
            self.assertEqual(
                row["move_continuation_strict_worst_pickup_minus_best_placement_gap_mean"],
                -1.25,
            )
            self.assertEqual(
                row["move_continuation_strict_margin_satisfied_fraction"],
                0.15,
            )
            self.assertEqual(row["move_pickup_ranking_samples"], 20)
            self.assertNotIn("move_pickup_ranking_sample_weighted_loss", row)
            self.assertNotIn("move_pickup_ranking_raw_weighted_loss", row)
            self.assertEqual(row["move_pickup_ranking_loss"], 1.5)
            self.assertEqual(row["move_pickup_ranking_eligible_effective_batches"], 3)
            self.assertEqual(row["move_pickup_ranking_mean_present_depth_count"], 2.5)
            self.assertEqual(row["move_pickup_ranking_margin_satisfied_fraction"], 0.55)
            self.assertEqual(row["base_q_samples"], 20)
            self.assertEqual(row["move_continuation_base_q_samples"], 3)
            self.assertEqual(row["move_continuation_base_q_h4_samples"], 1)
            self.assertEqual(row["q_primary_grad_norm_preclip"], 2644.0)
            self.assertEqual(row["q_primary_grad_clip_scale"], 0.00038)
            self.assertEqual(row["q_primary_grad_norm_postclip"], 1.0)
            self.assertEqual(row["move_ranking_grad_norm_preclip"], 134.0)
            self.assertEqual(row["move_ranking_grad_clip_scale"], 0.00746)
            self.assertEqual(row["move_ranking_grad_norm_postclip"], 1.0)
            self.assertEqual(row["q_primary_move_ranking_grad_cosine"], -0.125)
            self.assertEqual(row["q_combined_grad_norm_after_independent_clip"], 1.32)
            self.assertEqual(row["move_pickup_ranking_holding_4_samples"], 2)
            self.assertEqual(row["move_pickup_ranking_holding_4_loss"], 1.25)
            self.assertEqual(
                row["move_pickup_ranking_holding_4_best_pickup_ranking_loss"],
                1.25,
            )
            self.assertEqual(
                row["move_pickup_ranking_holding_4_best_pickup_minus_best_placement_gap_mean"],
                0.75,
            )
            self.assertEqual(
                row["move_pickup_ranking_holding_4_best_pickup_margin_satisfied_fraction"],
                0.5,
            )
            self.assertEqual(
                row[
                    "move_pickup_ranking_holding_4_strict_worst_pickup_minus_best_placement_gap_mean"
                ],
                -2.0,
            )
            self.assertEqual(
                row["move_pickup_ranking_holding_4_strict_margin_satisfied_fraction"],
                0.25,
            )
            self.assertEqual(row["move_pickup_ranking_holding_4_weighted_contribution"], 0.2)
            self.assertEqual(row["move_pickup_ranking_holding_4_best_pickup_q_mean"], 3.0)
            self.assertEqual(row["move_pickup_ranking_holding_4_ordinary_target_mean"], -500.0)
            self.assertEqual(row["pointless_final_placement_ranking_samples"], 7)
            self.assertEqual(row["pointless_final_placement_ranking_loss"], 1.75)
            self.assertEqual(
                row["pointless_final_placement_restorative_q1_fraction"],
                0.5,
            )
            self.assertEqual(
                row["pointless_final_placement_margin_satisfied_fraction"],
                0.25,
            )
            self.assertEqual(row["pointless_final_placement_q_gap_mean"], 0.125)
            self.assertEqual(
                row["pointless_final_placement_immediate_q_undo_samples"],
                3,
            )
            self.assertEqual(row["pointless_final_placement_multi_piece_samples"], 4)
            self.assertEqual(
                row["pointless_final_placement_exact_restoration_samples"],
                5,
            )
            self.assertEqual(
                row["pointless_final_placement_equivalent_rearrangement_samples"],
                2,
            )

    def test_prepared_opening_choices_are_persisted_separately(self):
        from training.prepared_opening import PreparedOpeningGoal
        from game.action_codec import DEFAULT_ACTION_CODEC
        from game.structured_actions import RouteInteraction

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = self.runner(root)
            trajectory = completed_trajectory()
            action = DEFAULT_ACTION_CODEC.encode(RouteInteraction(0, 0))
            goal = PreparedOpeningGoal(0, 0, action, "BonusMarker")
            trajectory.decisions = (
                SimpleNamespace(
                    prepared_opening_first_choice=True,
                    prepared_opening_forced_claim=True,
                    prepared_opening_designated_claim=True,
                    acting_player_index=0,
                    action_index=action,
                    legal_action_mask={action: True},
                    model_rank=8,
                ),
            )
            descriptor = StateDescriptor(
                VALIDATION_STATE,
                None,
                1,
                3,
                1,
                "fresh+prepared_opening_forced",
                prepared_opening_goals=(goal,),
                prepared_opening_force=True,
            )
            row = runner._trajectory_row(
                trajectory, descriptor, runner.config.stages[0], "training", 0, None, 1
            )
            runner._append_csv((row,))
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                saved = next(csv.DictReader(source))
            self.assertEqual(saved["run"], "training_fresh")
            self.assertIn("prepared_opening_forced", saved["scenario"])
            first = json.loads(saved["prepared_opening_choices"])[0]
            self.assertTrue(first["forced"])
            self.assertTrue(first["beneficial_designated_claim"])
            self.assertEqual(first["rank"], 8)
            trajectory.completed = False
            row = runner._trajectory_row(
                trajectory, descriptor, runner.config.stages[0], "training_timeout", 0, None, 2
            )
            self.assertIsNone(row["prepared_opening_choices"])

    def test_earned_upgrade_counts_are_persisted_only_for_completed_trajectories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = self.runner(root)
            trajectory = completed_trajectory()
            trajectory.earned_upgrades_by_seat = ((1, 0, 0, 2, 0), (0, 0, 0, 0, 0), (0, 1, 0, 0, 1))
            descriptor = StateDescriptor(VALIDATION_STATE, None, 1, 3, 1, "fresh")
            row = runner._trajectory_row(
                trajectory, descriptor, runner.config.stages[0], "training", 0, None, 1
            )
            runner._append_csv((row,))
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                saved = next(csv.DictReader(source))
            self.assertEqual(
                json.loads(saved["earned_upgrades_by_seat"]),
                [[1, 0, 0, 2, 0], [0, 0, 0, 0, 0], [0, 1, 0, 0, 1]],
            )
            trajectory.completed = False
            row = runner._trajectory_row(
                trajectory, descriptor, runner.config.stages[0], "training_timeout", 0, None, 2
            )
            self.assertIsNone(row["earned_upgrades_by_seat"])

    def test_run_labels_cover_training_evaluation_and_timeout_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory))
            expected = {
                "fresh": "training_fresh",
                "early": "training_early",
                "mid+score_focus": "training_mid",
                "late+near_score": "training_late",
                "end+near_bonus_markers": "training_end",
            }
            for scenario, expected_run in expected.items():
                row = runner._trajectory_row(
                    completed_trajectory(),
                    StateDescriptor(VALIDATION_STATE, None, 1, 3, 1, scenario),
                    runner.config.stages[0],
                    "training",
                    0,
                    None,
                    1,
                )
                self.assertEqual(row["run"], expected_run)
                self.assertIsNone(row["starting_turn"])
                self.assertIsNone(row["ending_turn"])
                self.assertIsNone(row["turn_count"])

            zero_epsilon = completed_trajectory()
            zero_epsilon.turn_numbers = (1, 1)
            zero_epsilon.terminal_turn = True
            zero_epsilon.training_exploration_mode = ZERO_EPSILON_EXPLORATION_MODE
            fresh = runner._trajectory_row(
                zero_epsilon,
                StateDescriptor(VALIDATION_STATE, None, 1, 3, 1, "fresh"),
                runner.config.stages[0],
                "training",
                0,
                None,
                1,
            )
            self.assertEqual(fresh["run"], "training_fresh_zero_epsilon")
            self.assertEqual(fresh["starting_turn"], 1)
            self.assertEqual(fresh["ending_turn"], 1)
            self.assertEqual(fresh["turn_count"], 1)

            for evaluation_set in ("fresh", "mid_late_end"):
                trajectory = completed_trajectory()
                trajectory.action_trace = (285, 286, 287)
                start = 1 if evaluation_set == "fresh" else 8
                trajectory.turn_numbers = (start, start + 2)
                trajectory.terminal_turn = True
                evaluation = runner._trajectory_row(
                    trajectory,
                    StateDescriptor(
                        VALIDATION_STATE,
                        None,
                        1,
                        3,
                        1,
                        "fresh" if evaluation_set == "fresh" else "near_score",
                        evaluation_set=evaluation_set,
                    ),
                    runner.config.stages[0],
                    "evaluation",
                    0,
                    None,
                    1,
                )
                self.assertEqual(evaluation["run"], f"evaluation_{evaluation_set}")
                self.assertEqual(evaluation["starting_turn"], start)
                self.assertEqual(evaluation["ending_turn"], start + 2)
                self.assertEqual(evaluation["turn_count"], 3)

            trajectory = action_limited_trajectory()
            trajectory.turn_numbers = (8, 8)
            trajectory.terminal_turn = False
            timeout = runner._trajectory_row(
                trajectory,
                StateDescriptor(VALIDATION_STATE, None, 1, 3, 1, "early"),
                runner.config.stages[0],
                "training_timeout",
                0,
                None,
                1,
            )
            self.assertEqual(timeout["run"], "training_early")
            self.assertEqual(timeout["completion_reason"], "action_limit")
            self.assertEqual(timeout["starting_turn"], 8)
            self.assertEqual(timeout["ending_turn"], 8)
            self.assertEqual(timeout["turn_count"], 0)

    def test_avoidable_move_undo_coverage_is_known_only_for_opt_in_training(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory), FakeTrainer())
            trajectory = completed_trajectory()
            trajectory.decisions = (
                SimpleNamespace(undo_initial_alternative_groups=((1,),)),
                SimpleNamespace(),
            )
            descriptor = StateDescriptor(VALIDATION_STATE, None, 1, 3, 1, "late")

            def row(run_type):
                return runner._trajectory_row(
                    trajectory, descriptor, runner.config.stages[0], run_type, 0, None, 1
                )["avoidable_move_undo_candidates"]

            self.assertIsNone(row("training"))
            runner.trainer.config = replace(runner.trainer.config, learn_avoidable_move_undos=True)
            self.assertEqual(row("training"), 1)
            self.assertIsNone(row("evaluation"))
            trajectory.decisions = (SimpleNamespace(),)
            self.assertEqual(row("training"), 0)
            trajectory.completed = False
            self.assertIsNone(row("training_timeout"))

    def test_detailed_profiling_fields_are_written_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(
                Path(directory),
                FakeTrainer(detailed_profiling=True),
            )
            row = runner._trajectory_row(
                completed_trajectory(),
                StateDescriptor(VALIDATION_STATE, None, 2, 5, 1, "late"),
                runner.config.stages[0],
                "training",
                0,
                None,
                1,
            )

            self.assertEqual(row["inference_seconds"], 0.2)
            self.assertEqual(row["reward_seconds"], 0.05)
            self.assertEqual(
                tuple(field for field in row if field in DETAILED_PROFILING_FIELDS),
                DETAILED_PROFILING_FIELDS,
            )

    def test_reward_protocol_migration_retains_legacy_rows_and_new_link_totals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "results.csv"
            path.write_text(
                "game#,batch#,run_type,latest_loss\n1,1,training,123\n", encoding="utf-8"
            )
            runner = self.runner(root, FakeTrainer())
            runner._append_csv(
                (
                    {
                        "game#": 2,
                        "batch#": 2,
                        "run": "training_end",
                        "reward_attribution_protocol": "immediate-linked-setup-v1",
                        "linked_setup_claim_count": 3,
                        "linked_setup_credit_total": 75,
                    },
                )
            )
            # The previous label is historical, whereas new rows must use the
            # actual production protocol and preserve the linked totals.
            trajectory = completed_trajectory()
            trajectory.linked_setup_claim_count = 2
            trajectory.linked_setup_credit_total = 50
            current = runner._trajectory_row(
                trajectory,
                StateDescriptor(VALIDATION_STATE, None, 1, 3, 1, "end"),
                runner.config.stages[0],
                "training",
                0,
                None,
                3,
            )
            self.assertEqual(
                current["reward_attribution_protocol"],
                "immediate-linked-setup-v2+protected-development-move3-v1+q-smoothl1-beta1000-v1",
            )
            runner._append_csv((current,))
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["latest_loss"], "123")
            self.assertEqual(rows[0]["reward_attribution_protocol"], "legacy-reward-to-go")
            self.assertEqual(rows[0]["linked_setup_credit_total"], "")
            self.assertEqual(rows[1]["reward_attribution_protocol"], "immediate-linked-setup-v1")
            self.assertEqual(rows[1]["linked_setup_claim_count"], "3")
            self.assertEqual(rows[1]["linked_setup_credit_total"], "75")
            self.assertEqual(
                rows[2]["reward_attribution_protocol"],
                "immediate-linked-setup-v2+protected-development-move3-v1+q-smoothl1-beta1000-v1",
            )
            self.assertEqual(rows[2]["linked_setup_claim_count"], "2")
            self.assertEqual(float(rows[2]["linked_setup_credit_total"]), 50.0)

    def test_appending_unprofiled_rows_preserves_historical_detailed_timings(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                csv_path = root / "results.csv"
                if legacy:
                    csv_path.write_text("game#,batch#,run_type\n1,1,training\n", encoding="utf-8")
                runner = self.runner(root, FakeTrainer())
                timing = {field: "1.20" for field in DETAILED_PROFILING_FIELDS}

                def append(game_number, *, profiled):
                    config = runner.trainer.config
                    runner.trainer.config = replace(config, detailed_profiling=profiled)
                    row = {"game#": game_number, "run": "training_end", "play_seconds": "9.5"}
                    if profiled:
                        row.update(timing)
                    if game_number == 2:
                        row.update(starting_turn=8, ending_turn=9, turn_count=2)
                    runner._append_csv((row,))

                append(2, profiled=False)
                with csv_path.open(newline="", encoding="utf-8") as source:
                    self.assertEqual(tuple(csv.DictReader(source).fieldnames), CSV_FIELDS)
                append(3, profiled=True)
                with mock.patch(
                    "training.curriculum.tempfile.NamedTemporaryFile",
                    side_effect=AssertionError("unchanged CSV header should not be rewritten"),
                ):
                    append(4, profiled=False)
                    append(5, profiled=True)

                with csv_path.open(newline="", encoding="utf-8") as source:
                    reader = csv.DictReader(source)
                    expected_fields = csv_fields(detailed_profiling=True)
                    self.assertEqual(tuple(reader.fieldnames), expected_fields)
                    rows = {row["game#"]: row for row in reader}
                self.assertEqual(list(rows), list("12345" if legacy else "2345"))
                for game_number, row in rows.items():
                    expected = timing if game_number in {"3", "5"} else dict.fromkeys(timing, "")
                    self.assertEqual({field: row[field] for field in timing}, expected)
                for game_number in "2345":
                    self.assertEqual(rows[game_number]["play_seconds"], "9.5")
                self.assertEqual(rows["2"]["starting_turn"], "8")
                self.assertEqual(rows["2"]["ending_turn"], "9")
                self.assertEqual(rows["2"]["turn_count"], "2")
                self.assertEqual(rows["3"]["turn_count"], "")

    def test_loop_control_timing_is_printed_only_with_detailed_profiling(self):
        class ZeroSubtimingTrainer(FakeTrainer):
            def collect_game(self, *args, **kwargs):
                trajectory = super().collect_game(*args, **kwargs)
                trajectory.play_seconds = 2.0
                for field in DETAILED_PROFILING_FIELDS:
                    setattr(trajectory, field, 0.0)
                return trajectory

        messages_by_mode = {}
        for detailed_profiling in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                runner = self.runner(
                    Path(directory),
                    ZeroSubtimingTrainer(detailed_profiling=detailed_profiling),
                )
                messages = []
                runner.progress_callback = messages.append
                runner.run()
                messages_by_mode[detailed_profiling] = messages

        self.assertFalse(any("loop/control" in message for message in messages_by_mode[False]))
        self.assertTrue(any("loop/control 2.00s" in message for message in messages_by_mode[True]))

    def config(self, **changes):
        values = {
            "iterations": 1,
            "training_games_per_batch": 1,
            "evaluation_games_per_batch": 1,
            "update_batch_size": 1,
            "retry_limit": 1,
            "stages": (CurriculumStage("test", 10, (18, 19)),),
            "promotion": PromotionCriteria(require_tier_one_advantage=True),
        }
        values.update(changes)
        return CurriculumConfig(**values)

    def test_early_training_keeps_only_total_sample_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory))
            coverage = SimpleNamespace(
                total_decisions=5_000,
                sampled_decisions=4_096,
                sampled_fraction=4_096 / 5_000,
                sampled_octiles=(512,) * 8,
            )

            row = runner._trajectory_row(
                completed_trajectory(),
                StateDescriptor(VALIDATION_STATE, None, 1, 3, 1, "early", ""),
                runner.config.stages[0],
                "training",
                0,
                None,
                1,
                training_sample_coverage=coverage,
            )

            self.assertEqual(row["sampled_training_decisions"], 4_096)
            self.assertEqual(row["total_training_decisions"], 5_000)
            self.assertEqual(row["run"], "training_early")
            self.assertNotIn("sampled_training_fraction", row)
            self.assertFalse(any(field.startswith("sampled_octile_") for field in row))

    def test_fresh_setup_diagnostics_are_written_compactly(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory))
            descriptor = StateDescriptor(
                path=VALIDATION_STATE,
                metadata_path=None,
                map_num=1,
                player_count=3,
                seed=1,
                scenario="fresh",
                starting_position="",
                mission_cards_enabled=True,
                emperors_favour_enabled=True,
                emperors_favour_tiles=("+1Action", "DisplaceAnywhere", "+1DisplacedPiece"),
                bonus_marker_supply_mode="random_mix",
                bonus_marker_draw_supply=("Move3", "BlockTradeRoute"),
                starting_bonus_marker_routes=(
                    ("Move3", "A", "B"),
                    ("SwapOffice", "C", "D"),
                    ("PlaceAdjacent", "E", "F"),
                ),
            )

            row = runner._trajectory_row(
                completed_trajectory(),
                descriptor,
                runner.config.stages[0],
                "training",
                0,
                None,
                1,
            )

            self.assertEqual(row["run"], "training_fresh")
            self.assertTrue(row["mission_cards_enabled"])
            self.assertTrue(row["emperors_favour_enabled"])
            self.assertEqual(row["bonus_marker_supply_mode"], "random_mix")
            self.assertEqual(json.loads(row["emperors_favour_tiles"])[0], "+1Action")
            self.assertEqual(
                json.loads(row["bonus_marker_draw_supply"]), ["Move3", "BlockTradeRoute"]
            )
            self.assertEqual(len(json.loads(row["starting_bonus_marker_routes"])), 3)

    def runner(self, root, trainer=None, **config_changes):
        return TestRunner(
            trainer or FakeTrainer(),
            self.config(**config_changes),
            checkpoint_path=root / "model.pth",
            playable_model_path=root / "playable.pth",
            csv_path=root / "results.csv",
            temporary_directory=root / "states",
            failure_directory=root / "failures",
            evaluation_suite_directory=root / "evaluation",
            backup_directory=root / "backups",
        )

    @staticmethod
    def write_backup_sources(runner):
        runner.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "training_checkpoint_format": TRAINING_CHECKPOINT_FORMAT,
                "training_checkpoint_version": TRAINING_CHECKPOINT_VERSION,
                "state_dict": {"test_weight": torch.tensor([1.0])},
                **observation_schema_metadata(),
            },
            runner.checkpoint_path,
        )
        torch.save(
            {
                "model_checkpoint_format": MODEL_CHECKPOINT_FORMAT,
                "model_checkpoint_version": MODEL_CHECKPOINT_VERSION,
                "state_dict": {"test_weight": torch.tensor([1.0])},
                **observation_schema_metadata(),
            },
            runner.playable_model_path,
        )

    def test_rolling_backup_is_created_at_exact_hundred_game_milestones(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            runner = self.runner(root, trainer)
            self.write_backup_sources(runner)

            trainer.progress.completed_games = 99
            self.assertIsNone(runner._create_rolling_backup())
            trainer.progress.completed_games = 100
            first = runner._create_rolling_backup()
            trainer.progress.completed_games = 199
            self.assertIsNone(runner._create_rolling_backup())
            trainer.progress.completed_games = 200
            second = runner._create_rolling_backup()

            self.assertEqual(first.name, "game_0100")
            self.assertEqual(second.name, "game_0200")
            for backup in (first, second):
                self.assertTrue((backup / "hansa_nn_model.pth").is_file())
                self.assertTrue((backup / "training_checkpoint.pth").is_file())
                self.assertTrue((backup / "metadata.json").is_file())

    def test_rolling_backup_metadata_records_training_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory), FakeTrainer())
            self.write_backup_sources(runner)
            runner.batch_number = 7
            runner.trainer.progress.completed_games = 300
            runner.trainer.progress.training_updates = 1_234

            backup = runner._create_rolling_backup()
            metadata = json.loads((backup / "metadata.json").read_text(encoding="utf-8"))

            self.assertEqual(metadata["completed_training_games"], 300)
            self.assertEqual(metadata["batch_number"], 7)
            self.assertEqual(metadata["training_updates"], 1_234)
            self.assertEqual(metadata["training_checkpoint_format"], TRAINING_CHECKPOINT_FORMAT)
            self.assertEqual(metadata["training_checkpoint_version"], TRAINING_CHECKPOINT_VERSION)
            self.assertTrue(metadata["timestamp"].endswith("+00:00"))

    def test_rolling_backup_retains_only_ten_after_new_snapshot_succeeds(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory), FakeTrainer())
            self.write_backup_sources(runner)
            runner.backup_directory.mkdir(parents=True)
            for completed_games in range(100, 1_001, 100):
                (runner.backup_directory / f"game_{completed_games:04d}").mkdir()
            runner.trainer.progress.completed_games = 1_100

            runner._create_rolling_backup()

            backups = sorted(path.name for path in runner.backup_directory.glob("game_*"))
            self.assertEqual(len(backups), 10)
            self.assertNotIn("game_0100", backups)
            self.assertIn("game_1100", backups)

    def test_failed_rolling_backup_preserves_every_previous_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory), FakeTrainer())
            self.write_backup_sources(runner)
            runner.backup_directory.mkdir(parents=True)
            expected = {f"game_{completed_games:04d}" for completed_games in range(100, 1_001, 100)}
            for name in expected:
                (runner.backup_directory / name).mkdir()
            runner.trainer.progress.completed_games = 1_100

            copy_file = shutil.copy2

            def copy_until_checkpoint(source, destination):
                if Path(destination).name == "training_checkpoint.pth":
                    self.assertTrue(Path(destination).with_name("hansa_nn_model.pth").is_file())
                    raise OSError("simulated interrupted backup")
                return copy_file(source, destination)

            with mock.patch("training.curriculum.shutil.copy2", side_effect=copy_until_checkpoint):
                with self.assertRaisesRegex(OSError, "simulated interrupted backup"):
                    runner._create_rolling_backup()

            self.assertEqual({path.name for path in runner.backup_directory.iterdir()}, expected)

    def test_training_milestone_publishes_backup_after_normal_active_save(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            trainer.progress.completed_games = 99
            runner = self.runner(root, trainer)

            runner.run()

            backup = root / "backups" / "game_0100"
            self.assertTrue((backup / "hansa_nn_model.pth").is_file())
            self.assertTrue((backup / "training_checkpoint.pth").is_file())
            self.assertEqual(trainer.checkpoint_calls, 2)

    def test_obsolete_mixed_evaluation_entries_are_not_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation = root / "evaluation"
            evaluation.mkdir()
            (evaluation / "manifest.json").write_text(
                json.dumps(
                    [
                        {
                            "save_file": "standard.hansa",
                            "metadata_file": "standard.json",
                            "map_num": 1,
                            "player_count": 3,
                            "seed": 100,
                        },
                        {
                            "save_file": "fresh.hansa",
                            "metadata_file": "fresh.json",
                            "map_num": 2,
                            "player_count": 5,
                            "seed": 200,
                            "evaluation_set": "fresh",
                            "suite_version": "10",
                        },
                        {"evaluation_set": "mixed_development"},
                    ]
                ),
                encoding="utf-8",
            )

            self.assertEqual(self.runner(root)._evaluation_game_count(), 2)

    def test_present_manifest_without_active_entries_stops_before_training(self):
        for entries in ([], [{"evaluation_set": "mixed_development"}]):
            with self.subTest(entries=entries), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                evaluation = root / "evaluation"
                evaluation.mkdir()
                (evaluation / "manifest.json").write_text(json.dumps(entries), encoding="utf-8")
                trainer = FakeTrainer()
                runner = self.runner(root, trainer)

                with self.assertRaisesRegex(CurriculumRunError, "No active evaluation positions"):
                    runner.run()
                self.assertEqual(trainer.collect_calls, 0)
                self.assertEqual(trainer.update_calls, 0)
                self.assertEqual(trainer.checkpoint_calls, 0)
                self.assertEqual(runner.batch_number, 0)

                # Recheck rather than treating a suite changed after the initial
                # preflight as a successfully completed zero-game evaluation.
                with self.assertRaisesRegex(CurriculumRunError, "No active evaluation positions"):
                    runner._collect_evaluation(runner.config.stages[0], root)
                self.assertEqual(trainer.collect_calls, 0)

    def test_malformed_active_manifest_stops_before_training(self):
        valid = {
            "save_file": "standard.hansa",
            "metadata_file": "standard.json",
            "map_num": 1,
            "player_count": 3,
            "seed": 100,
        }
        for entry in (
            {},
            {**valid, "seed": "100"},
            {**valid, "suite_version": "not-a-version"},
            {**valid, "starting_score_by_seat": None},
            {**valid, "promo_markers": []},
        ):
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                evaluation = root / "evaluation"
                evaluation.mkdir()
                (evaluation / "manifest.json").write_text(json.dumps([entry]), encoding="utf-8")
                trainer = FakeTrainer()
                runner = self.runner(root, trainer)
                with self.assertRaisesRegex(CurriculumRunError, "Invalid active evaluation entry"):
                    runner.run()
                self.assertEqual(trainer.collect_calls, 0)
                self.assertEqual(trainer.update_calls, 0)
                self.assertEqual(trainer.checkpoint_calls, 0)
                self.assertEqual(runner.batch_number, 0)
                with self.assertRaisesRegex(CurriculumRunError, "Invalid active evaluation entry"):
                    runner._collect_evaluation(runner.config.stages[0], root)
                self.assertEqual(trainer.collect_calls, 0)

    def test_training_progress_shows_aligned_actual_board_maturity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = self.runner(root, training_games_per_batch=10, update_batch_size=10)
            messages = []
            runner.progress_callback = messages.append
            original_generate = runner._generate_state
            maturities = ("fresh", "early", "mid", "late", "end") * 2

            def generate(stage, seed, directory, **kwargs):
                descriptor = original_generate(stage, seed, directory, **kwargs)
                if not kwargs:
                    return replace(
                        descriptor,
                        scenario=f"{maturities[runner.game_number]}+upgrade_demo_actions_place",
                    )
                return descriptor

            with mock.patch.object(runner, "_generate_state", side_effect=generate):
                runner.run()

            for index, maturity in enumerate(maturities, 1):
                label = f"[Batch 1/1] Training {maturity.title():<5} {index:>2}/10"
                self.assertIn(f"{label}...", messages)
                self.assertTrue(
                    any(message.startswith(f"{label}: normal;") for message in messages)
                )

    def test_one_iteration_trains_evaluates_checkpoints_and_logs_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            runner = self.runner(root, trainer)
            messages = []
            runner.progress_callback = messages.append

            state = runner.run()

            self.assertEqual(trainer.collect_calls, 2)
            self.assertEqual(trainer.update_calls, 1)
            self.assertEqual(trainer.measured_losses, 1)
            self.assertEqual(trainer.progress.completed_games, 1)
            self.assertEqual(trainer.evaluation_calls, [False, True])
            self.assertEqual(runner.generated_seeds, [124, 10000])
            self.assertTrue((root / "model.pth").is_file())
            self.assertEqual(
                torch.load(root / "playable.pth", weights_only=True)["model_checkpoint_format"],
                MODEL_CHECKPOINT_FORMAT,
            )
            self.assertEqual(list((root / "states").iterdir()), [])
            self.assertEqual(state, trainer.saved_curriculum_state)
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(
                [row["run"] for row in rows],
                ["training_end_zero_epsilon", "evaluation_mid_late_end"],
            )
            self.assertEqual([row["game#"] for row in rows], ["1", "2"])
            self.assertEqual(rows[0]["latest_loss"], "12.5")
            self.assertEqual(rows[0]["total_training_decisions"], "1")
            self.assertEqual(rows[0]["sampled_training_decisions"], "1")
            self.assertEqual(trainer.curriculum_maturities, ["test"])
            self.assertEqual(rows[1]["latest_loss"], "10.0")
            self.assertEqual(rows[1]["evaluation_suite_size"], "1")
            self.assertEqual(rows[1]["evaluation_suite_version"], "0")
            self.assertEqual(rows[0]["state_seed"], "124")
            self.assertEqual(rows[0]["action_seed"], "1000000131")
            self.assertEqual(rows[0]["play_seconds"], "1.0")
            self.assertNotIn("inference_seconds", rows[0])
            self.assertNotEqual(rows[0]["generation_seconds"], "")
            self.assertNotEqual(rows[0]["learning_seconds"], "")
            prefix = "[Batch 1/1] "
            self.assertIn(f"{prefix}Training End   1/1...", messages)
            self.assertIn(
                f"{prefix}Starting stage 'mixed_end_game': 1 training games and 1 evaluation game(s)",
                messages,
            )
            self.assertTrue(
                any(
                    message.startswith(f"{prefix}Evaluation game 1/1: normal;")
                    for message in messages
                )
            )
            self.assertTrue(
                any(
                    "Training End   1/1: normal; 1 interactions; 5 paid actions;" in message
                    for message in messages
                )
            )
            self.assertTrue(
                any(
                    "Evaluation game 1/1: normal; 1 interactions; 5 paid actions;" in message
                    for message in messages
                )
            )
            self.assertIn(f"{prefix}Saved training games 1", messages)

    def test_zero_epsilon_and_evaluation_run_modes_are_written(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            runner = self.runner(
                root,
                trainer,
                zero_epsilon_training_fractions=tuple(
                    (maturity, 1.0)
                    for maturity, _fraction in DEFAULT_ZERO_EPSILON_TRAINING_FRACTIONS
                ),
            )

            runner.run()

            self.assertEqual(trainer.update_calls, 1)
            self.assertEqual(trainer.zero_epsilon_calls, [True, False])
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            training, evaluation = rows
            self.assertEqual(training["run"], "training_end_zero_epsilon")
            self.assertEqual(evaluation["run"], "evaluation_mid_late_end")

    def test_fresh_zero_epsilon_game_uses_the_normal_training_update(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            runner = self.runner(
                root,
                trainer,
                zero_epsilon_training_fractions=tuple(
                    (maturity, 1.0)
                    for maturity, _fraction in DEFAULT_ZERO_EPSILON_TRAINING_FRACTIONS
                ),
            )
            runner._generate_state = lambda *_args, **_kwargs: StateDescriptor(
                VALIDATION_STATE,
                None,
                1,
                3,
                124,
                "fresh",
                "",
            )

            runner.run()

            self.assertEqual(trainer.update_calls, 1)
            self.assertEqual(trainer.curriculum_maturities, ["fresh"])
            self.assertEqual(trainer.zero_epsilon_calls, [True, False])
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                training = next(csv.DictReader(source))
            self.assertEqual(training["run"], "training_fresh_zero_epsilon")

    def test_evaluation_retries_replacement_route_deadlock(self):
        class RetryEvaluationTrainer(FakeTrainer):
            def __init__(self):
                super().__init__()
                self.evaluation_attempts = 0

            def collect_game(self, path, *, failure_callback=None, evaluation=False, **_kwargs):
                if evaluation:
                    self.evaluation_attempts += 1
                    if self.evaluation_attempts == 1:
                        self.collect_calls += 1
                        return deadlocked_trajectory()
                return super().collect_game(
                    path, failure_callback=failure_callback, evaluation=evaluation
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = RetryEvaluationTrainer()
            runner = self.runner(root, trainer)
            messages = []
            runner.progress_callback = messages.append

            runner.run()

            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            evaluation = rows[1]
            self.assertEqual(trainer.evaluation_attempts, 2)
            self.assertEqual(evaluation["completion_reason"], "normal")
            self.assertEqual(evaluation["retry_count"], "1")
            self.assertEqual(evaluation["action_seed"], "1000010008")
            self.assertIn(
                "[Batch 1/1] Evaluation game 1/1: no_replacement_route; retrying",
                messages,
            )

    def test_evaluation_retries_action_limit_without_recording_failure(self):
        class RetryEvaluationTrainer(FakeTrainer):
            def __init__(self):
                super().__init__()
                self.evaluation_attempts = 0

            def collect_game(self, path, *, failure_callback=None, evaluation=False, **_kwargs):
                if evaluation:
                    self.evaluation_attempts += 1
                    if self.evaluation_attempts == 1:
                        self.collect_calls += 1
                        raise ActionLimitExceeded("limit")
                return super().collect_game(
                    path, failure_callback=failure_callback, evaluation=evaluation
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = RetryEvaluationTrainer()
            runner = self.runner(root, trainer)
            messages = []
            runner.progress_callback = messages.append

            runner.run()

            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(trainer.evaluation_attempts, 2)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["run"], "evaluation_mid_late_end")
            self.assertEqual(rows[1]["completion_reason"], "normal")
            self.assertEqual(rows[1]["retry_count"], "1")
            self.assertTrue(
                any("interaction_limit reached; retrying" in message for message in messages)
            )

    def test_exhausted_evaluation_is_not_recorded_and_does_not_stop_training(self):
        class DeadlockedEvaluationTrainer(FakeTrainer):
            def collect_game(self, path, *, failure_callback=None, evaluation=False, **_kwargs):
                if evaluation:
                    self.collect_calls += 1
                    return deadlocked_trajectory()
                return super().collect_game(
                    path, failure_callback=failure_callback, evaluation=evaluation
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = DeadlockedEvaluationTrainer()
            runner = self.runner(root, trainer, retry_limit=5)
            messages = []
            runner.progress_callback = messages.append

            runner.run()

            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([row["run"] for row in rows], ["training_end"])
            self.assertEqual(trainer.collect_calls, 4)
            self.assertIn("keeping the fixed state for the next batch", messages[-2])

    def test_multiple_iterations_append_rows_instead_of_replacing_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = self.runner(root, iterations=2)

            runner.run()

            self.assertEqual(runner.generated_seeds, [124, 10000, 20138, 10001])
            self.assertEqual(
                runner.generated_configurations,
                [(None, None), (1, 3), (None, None), (1, 4)],
            )
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 4)
            self.assertEqual([row["batch#"] for row in rows], ["1", "1", "2", "2"])

    def test_scheduled_stop_waits_for_evaluation_and_final_batch_save(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            runner = self.runner(root, trainer, iterations=3)
            runner.stop_after_evaluation_callback = lambda: True
            messages = []
            runner.progress_callback = messages.append

            state = runner.run()

            self.assertTrue(runner.stopped_after_evaluation)
            self.assertEqual(trainer.evaluation_calls, [False, True])
            self.assertEqual(trainer.update_calls, 1)
            self.assertEqual(trainer.checkpoint_calls, 2)
            self.assertEqual(state, trainer.saved_curriculum_state)
            self.assertEqual(state["batch_number"], 1)
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(
                [row["run"] for row in rows],
                ["training_end_zero_epsilon", "evaluation_mid_late_end"],
            )
            self.assertEqual(list((root / "states").iterdir()), [])
            self.assertTrue(
                any("no additional training batch will start" in message for message in messages)
            )

    def test_tou_morning_pause_only_after_saved_batch_and_final_sleep_after_save(self):
        from contextlib import nullcontext
        from training.tou_schedule import TrainingSchedule, use_training_schedule

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            runner = self.runner(root, trainer, iterations=3)
            wall = datetime(2026, 12, 28, 5, 0)  # Monday
            waits = []
            messages = []
            original_collect = trainer.collect_game
            evaluations = 0

            def collect(*args, **kwargs):
                nonlocal wall, evaluations
                result = original_collect(*args, **kwargs)
                if kwargs.get("evaluation"):
                    evaluations += 1
                    wall = (
                        datetime(2026, 12, 28, 5, 45)
                        if evaluations == 1
                        else datetime(2026, 12, 28, 14, 1)
                    )
                return result

            def wait(seconds):
                nonlocal wall
                # No new batch can start until the first batch is complete
                # and durable, including both CSV rows and final checkpoint.
                self.assertLessEqual(seconds, 60)
                self.assertEqual(trainer.saved_curriculum_state["batch_number"], 1)
                self.assertTrue(trainer.saved_curriculum_state["batch_complete"])
                with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                    self.assertEqual(len(list(csv.DictReader(source))), 2)
                waits.append(seconds)
                wall += timedelta(seconds=seconds)

            schedule = TrainingSchedule(
                clock=lambda: wall, wait=wait, keep_awake=nullcontext, report=messages.append
            )
            runner.stop_after_evaluation_callback = schedule.stop_after_batch
            with mock.patch.object(trainer, "collect_game", side_effect=collect):
                with use_training_schedule(schedule):
                    state = runner.run()
            self.assertTrue(waits)
            self.assertTrue(runner.stopped_after_evaluation)
            self.assertEqual(evaluations, 2)
            self.assertEqual(trainer.update_calls, 2)
            self.assertEqual(state["batch_number"], 2)
            self.assertTrue(state["batch_complete"])
            self.assertTrue(any("stays awake" in message for message in messages))
            self.assertEqual(list((root / "states").iterdir()), [])
            # The completed backup remains verifiable and canonical.
            backup = root / "backups" / "batch_0002"
            self.assertTrue(backup.is_dir())

    def test_long_batch_saves_after_each_model_update_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            runner = self.runner(
                root,
                trainer,
                training_games_per_batch=5,
                update_batch_size=2,
            )

            runner.run()

            self.assertEqual(trainer.update_calls, 5)
            self.assertEqual(trainer.checkpoint_calls, 4)
            self.assertEqual(trainer.model.save_calls, 3)
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 6)

    def test_new_csv_starts_reporting_at_one_without_resetting_training_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            first = self.runner(root, trainer)
            trainer.curriculum_state = {
                "configuration_version": 4,
                "configuration_signature": first._configuration_signature(),
                "stage_index": 0,
                "batch_number": 7,
                "game_number": 70,
            }

            self.runner(root, trainer).run()

            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([row["game#"] for row in rows], ["1", "2"])
            self.assertEqual([row["batch#"] for row in rows], ["1", "1"])

    def test_cli_retries_cap_and_updates_only_completed_training_game(self):
        class LimitedTrainer(FakeTrainer):
            def collect_game(self, path, *, evaluation=False, **kwargs):
                if not evaluation and not self.collect_calls:
                    self.collect_calls += 1
                    return action_limited_trajectory()
                return super().collect_game(path, evaluation=evaluation, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = LimitedTrainer()
            results = root / "results.csv"
            checkpoint = root / "test-checkpoint.pth"

            def generate(_stage, seed, _directory, **_kwargs):
                return StateDescriptor(VALIDATION_STATE, None, 1, 3, seed)

            with (
                mock.patch("tools.run_curriculum_training.HansaNN"),
                mock.patch("tools.run_curriculum_training.SelfPlayTrainer", return_value=trainer),
                mock.patch(
                    "training.balanced_curriculum.BalancedCurriculumRunner._generate_state",
                    side_effect=generate,
                ),
                mock.patch("builtins.print") as messages,
            ):
                status = run_curriculum_main(
                    [
                        "--iterations",
                        "1",
                        "--retry-limit",
                        "1",
                        "--checkpoint",
                        str(checkpoint),
                        "--csv",
                        str(results),
                        "--evaluation-suite",
                        str(root / "empty-suite"),
                        "--no-evaluation-records",
                        "--disable-evaluation-sleep",
                    ]
                )

            self.assertEqual(status, 0)
            self.assertEqual(trainer.update_calls, 1)
            self.assertEqual(trainer.progress.training_updates, 1)
            self.assertEqual(trainer.progress.completed_games, 1)
            self.assertEqual(trainer.collect_calls, 3)
            self.assertEqual(trainer.saved_curriculum_state["training_generation_number"], 1)
            with results.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([row["completion_reason"] for row in rows], ["normal", "normal"])
            self.assertEqual([row["retry_count"] for row in rows], ["1", "0"])
            self.assertTrue(
                any("not used for training" in str(call) for call in messages.call_args_list)
            )

    def test_dead_end_saves_failure_and_retries_with_new_seed(self):
        class RetryTrainer(FakeTrainer):
            def __init__(self):
                super().__init__()
                self.exploration_modes = []

            def collect_game(self, path, *, failure_callback=None, evaluation=False, **_kwargs):
                self.exploration_modes.append(_kwargs.get("zero_epsilon", False))
                if self.collect_calls == 0:
                    self.collect_calls += 1
                    error = IncompleteGameError("no legal interaction")
                    failure_callback(None, (7, 8), (), error)
                    raise error
                return super().collect_game(
                    path, failure_callback=failure_callback, evaluation=evaluation
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = RetryTrainer()
            runner = self.runner(
                root,
                trainer,
                zero_epsilon_training_fractions=tuple(
                    (maturity, 1.0)
                    for maturity, _fraction in DEFAULT_ZERO_EPSILON_TRAINING_FRACTIONS
                ),
            )

            runner.run()

            self.assertEqual(len(set(runner.generated_seeds)), 3)
            self.assertEqual(len(list((root / "failures").iterdir())), 1)
            self.assertEqual(trainer.exploration_modes, [True, True, False])

    def test_replacement_deadlock_is_not_trained_and_is_retried(self):
        class RetryTrainer(FakeTrainer):
            def collect_game(self, path, *, failure_callback=None, evaluation=False, **_kwargs):
                if not evaluation and self.collect_calls == 0:
                    self.collect_calls += 1
                    return deadlocked_trajectory()
                return super().collect_game(
                    path, failure_callback=failure_callback, evaluation=evaluation
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = RetryTrainer()
            runner = self.runner(root, trainer)

            runner.run()

            self.assertEqual(trainer.update_calls, 1)
            with (root / "results.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertNotIn("completed", rows[0])
            self.assertEqual(
                [row["completion_reason"] for row in rows],
                ["normal", "normal"],
            )
            self.assertEqual([row["retry_count"] for row in rows], ["1", "0"])

    def test_exhausted_retries_stop_without_saving_or_counting_unfinished_games(self):
        class StuckTrainer(FakeTrainer):
            def collect_game(self, _path, **_kwargs):
                self.collect_calls += 1
                return deadlocked_trajectory()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = StuckTrainer()
            runner = self.runner(root, trainer, retry_limit=1)
            runner.checkpoint_path.write_bytes(b"existing checkpoint")
            existing_csv = b"kind,batch,game_index\ntraining,0,1\n"
            runner.csv_path.write_bytes(existing_csv)

            with self.assertRaisesRegex(CurriculumRunError, "did not complete after 2 attempts"):
                runner.run()

            self.assertEqual(trainer.collect_calls, 2)
            self.assertEqual(trainer.update_calls, 0)
            self.assertEqual(trainer.checkpoint_calls, 0)
            self.assertEqual(trainer.progress.completed_games, 0)
            self.assertEqual(runner.game_number, 0)
            self.assertEqual(runner.generated_seeds, [124, 125])
            self.assertEqual(runner.checkpoint_path.read_bytes(), b"existing checkpoint")
            self.assertEqual(runner.csv_path.read_bytes(), existing_csv)

    def test_generation_failure_retries_with_a_new_seed(self):
        class GenerationRetryRunner(TestRunner):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.generation_attempts = 0

            def _generate_state(self, *args, **kwargs):
                self.generation_attempts += 1
                if self.generation_attempts == 1:
                    raise StateGenerationError("constraints not satisfied")
                return super()._generate_state(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = GenerationRetryRunner(
                FakeTrainer(),
                self.config(),
                checkpoint_path=root / "model.pth",
                playable_model_path=root / "playable.pth",
                csv_path=root / "results.csv",
                temporary_directory=root / "states",
                failure_directory=root / "failures",
                evaluation_suite_directory=root / "evaluation",
                backup_directory=root / "backups",
            )
            messages = []
            runner.progress_callback = messages.append

            runner.run()

            self.assertEqual(runner.generation_attempts, 3)
            self.assertEqual(runner.generated_seeds, [125, 10000])
            self.assertTrue(
                any(
                    "Training End   1/1 (retry 1: generation constraints:" in message
                    for message in messages
                )
            )

    def test_checkpoint_rejects_changed_curriculum_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            first = self.runner(root, trainer)
            trainer.curriculum_state = {
                "configuration_version": 4,
                "configuration_signature": first._configuration_signature(),
                "stage_index": 0,
            }

            changed_stage = (CurriculumStage("different", 10, (18, 19)),)
            with self.assertRaisesRegex(ValueError, "configuration is incompatible"):
                self.runner(root, trainer, stages=changed_stage)

    def test_checkpoint_allows_changing_evaluation_game_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            first = self.runner(root, trainer)
            trainer.curriculum_state = {
                "configuration_version": 4,
                "configuration_signature": first._configuration_signature(),
                "stage_index": 0,
            }

            self.runner(root, trainer, evaluation_games_per_batch=2)

    def test_checkpoint_with_legacy_global_zero_epsilon_setting_preserves_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            trainer.optimizer = object()
            trainer.progress.completed_games = 12_345
            trainer.progress.training_updates = 6_789
            trainer.progress.policy_training_updates = 432
            first = self.runner(root, trainer)
            trainer.curriculum_state = {
                "configuration_version": 4,
                "configuration_signature": first._configuration_signature(
                    legacy_zero_epsilon_training_fraction=0.05
                ),
                "stage_index": 0,
                "batch_number": 27,
                "game_number": 99,
                "rolling_losses": [10.0, 9.0],
                "q_return_loss_protocol": Q_RETURN_LOSS_PROTOCOL,
            }
            model = trainer.model
            optimizer = trainer.optimizer
            progress = deepcopy(trainer.progress)

            resumed = self.runner(root, trainer)

            self.assertIs(trainer.model, model)
            self.assertIs(trainer.optimizer, optimizer)
            self.assertEqual(trainer.progress, progress)
            self.assertEqual(resumed.batch_number, 27)
            self.assertEqual(resumed.game_number, 99)
            self.assertEqual(resumed.rolling_losses, [10.0, 9.0])

    def test_q_loss_migration_resets_only_incomparable_rolling_losses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            trainer.optimizer = object()
            trainer.progress.completed_games = 12_345
            trainer.progress.training_updates = 6_789
            first = self.runner(root, trainer)
            old_state = {
                **first._curriculum_state(),
                "batch_number": 27,
                "game_number": 99,
                "rolling_losses": [800.0, 900.0],
            }
            old_state.pop("q_return_loss_protocol")
            rng = trainer.rng.getstate()
            model, optimizer, progress = (
                trainer.model,
                trainer.optimizer,
                deepcopy(trainer.progress),
            )
            for legacy_state in (old_state, {**old_state, "q_return_loss_protocol": "beta1"}):
                trainer.curriculum_state = legacy_state
                migrated = self.runner(root, trainer)
                self.assertEqual(migrated.rolling_losses, [])
                self.assertEqual(trainer.curriculum_state["rolling_losses"], [800.0, 900.0])
                self.assertEqual((migrated.batch_number, migrated.game_number), (27, 99))
                self.assertIs(trainer.model, model)
                self.assertIs(trainer.optimizer, optimizer)
                self.assertEqual(trainer.progress, progress)
                self.assertEqual(trainer.rng.getstate(), rng)

            # The next completed checkpoint uses the new protocol, so a later
            # restart keeps its comparable loss window instead of clearing it.
            migrated.rolling_losses = [300.0, 250.0]
            trainer.curriculum_state = migrated._curriculum_state()
            self.assertEqual(
                trainer.curriculum_state["q_return_loss_protocol"], Q_RETURN_LOSS_PROTOCOL
            )
            resumed = self.runner(root, trainer)
            self.assertEqual(resumed.rolling_losses, [300.0, 250.0])

    def test_near_end_action_limit_upgrade_accepts_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = FakeTrainer()
            stages = (CurriculumStage("near_end_18_19", 3_000, (18, 19)),)
            runner = self.runner(root, trainer, stages=stages)
            trainer.curriculum_state = {
                "configuration_version": 4,
                "configuration_signature": runner._configuration_signature(
                    near_end_action_limit=2_000, retry_limit=2
                ),
            }

            resumed = self.runner(root, trainer, stages=stages)

            self.assertEqual(resumed.config.stages[0].action_limit, 3_000)

    def test_unexpected_error_stops_and_saves_one_reproducible_bundle(self):
        class ErrorTrainer(FakeTrainer):
            def collect_game(self, _path, *, failure_callback=None, evaluation=False, **_kwargs):
                error = ValueError("unexpected")
                failure_callback(None, (9,), (), error)
                raise error

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = self.runner(root, ErrorTrainer())

            with self.assertRaisesRegex(ValueError, "unexpected"):
                runner.run()

            failures = list((root / "failures").iterdir())
            self.assertEqual(len(failures), 1)
            self.assertTrue((failures[0] / "source_state.hansa").is_file())
            self.assertFalse((root / "playable.pth").exists())

    def test_promotion_requires_tier_one_to_outperform_lower_tiers(self):
        self.assertEqual(parse_curriculum_args([]).minimum_evaluation_completion, 0.95)
        legacy = parse_curriculum_args(["--minimum-evaluation-completion", "0.5"])
        self.assertEqual(legacy.minimum_evaluation_completion, 0.5)
        with mock.patch("sys.stdout") as output, self.assertRaises(SystemExit) as help_exit:
            parse_curriculum_args(["--help"])
        self.assertEqual(help_exit.exception.code, 0)
        help_text = " ".join("".join(call.args[0] for call in output.write.call_args_list).split())
        self.assertIn("any unfinished evaluation attempt blocks stage advancement", help_text)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = self.runner(root)
            rows = [{}]
            tier_one_wins = completed_trajectory()
            tier_three_wins = SimpleNamespace(seat_tiers=(1, 3, 5), winner_indices=(1,))

            self.assertTrue(runner._should_promote(rows, rows, (tier_one_wins,), 0))
            self.assertFalse(runner._should_promote(rows, rows, (tier_one_wins,), 0, 1))
            self.assertFalse(runner._should_promote(rows, rows, (tier_three_wins,), 0))
            deadlock = [{"completion_reason": "no_replacement_route"}]
            self.assertFalse(runner._should_promote(deadlock, rows, (tier_one_wins,), 0))
            runner.config = replace(
                runner.config,
                promotion=replace(
                    runner.config.promotion,
                    minimum_evaluation_completion_rate=legacy.minimum_evaluation_completion,
                ),
            )
            self.assertFalse(runner._should_promote(rows, rows, (tier_one_wins,), 0, 1))

    def test_promotion_splits_one_win_between_official_co_winners(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory))
            rows = [{}, {}]
            # Tier 1 wins one game outright; Tiers 3 and 5 share the other win.
            # Tier 1 therefore has 50% vs. the lower tiers' 25%, not a tie at 50%.
            shared = SimpleNamespace(seat_tiers=(1, 3, 5), winner_indices=(1, 2))
            trajectories = (shared, completed_trajectory())
            self.assertTrue(runner._should_promote(rows, rows, trajectories, 0))
            self.assertFalse(runner._should_promote(rows, rows, trajectories, 0, 1))

    def test_promotion_does_not_round_an_exact_tier_tie_into_an_advantage(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory))
            rows = [{}] * 7
            winners = ((0,), (0,), (1,), (1,), (1,), (1,), (0, 1, 2))
            trajectories = tuple(
                SimpleNamespace(seat_tiers=(1, 3, 5), winner_indices=indices) for indices in winners
            )
            # Both Tier 1 and the mean of Tiers 3 and 5 win exactly one third.
            self.assertFalse(runner._should_promote(rows, rows, trajectories, 0))


if __name__ == "__main__":
    unittest.main()
