"""Standalone curriculum orchestration for local Hansa self-play training."""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
import random
import shutil
import tempfile
import traceback
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from ai.ai_model import MODEL_CHECKPOINT_FORMAT, MODEL_CHECKPOINT_VERSION
from ai.hidden_width import NARROW, validate as validate_hidden_width
from ai.observation_schema import (
    LEGACY_OBSERVATION_SCHEMA_V5_FINGERPRINT,
    LEGACY_OBSERVATION_SIZE_V5,
    OBSERVATION_SIZE,
    observation_schema_metadata,
    validate_model_observation_schema_metadata,
)
from ai.slot_alignment import LEGACY_MODEL_LAYOUT_VERSION, model_layout_version
from ai.owner_input import SCALAR, validate as validate_owner_input
from ai.post_symmetry import NATIVE_POSTS, validate as validate_post_symmetry
from game.action_groups import ACTION_SELECTION_PROTOCOL
from game.persistence import save_game
from tools.evaluation_suite import (
    ACTION_SEED_OFFSET,
    ACTIVE_EVALUATION_SETS as ACTIVE_EVALUATION_SETS,
    EVALUATION_RETRY_LIMIT,
    EVALUATION_STRATA,
)
from training.evaluation_records import save_evaluation_record
from training.isolated_outputs import require_isolated_outputs
from training.results_schema import (
    ADAPTIVE_GOAL_COUNT_FIELDS,
    ADAPTIVE_GOAL_MODES,
    ADAPTIVE_GOAL_PROGRESS_FIELDS,
    ROUTE_PLANNING_PROTOCOL,
    STRATEGIC_COACH_COUNT_FIELDS,
    ROUTE_PLAN_COUNT_FIELDS,
    TRAINING_MATURITIES,
    interpret_results_row,
    maturity_from_stage_name as _maturity_from_stage_name,
    scenario as _scenario_from_legacy_row,
)
from training.tou_schedule import current_schedule, pause_training, paused_seconds
from training.linked_setup_credit import (
    LEGACY_REWARD_ATTRIBUTION_PROTOCOL,
    REWARD_ATTRIBUTION_PROTOCOL,
)
from training.self_play import (
    MOVE_PICKUP_RANKING_DEPTH_DIAGNOSTIC_METRICS,
    NORMAL_EXPLORATION_MODE,
    NORMAL_MOVE_CAPACITY_TELEMETRY_FIELDS,
    POINTLESS_MOVE_ATTRIBUTION_FIELDS,
    SHADOW_FILTER_POLICY_TOP_K,
    SHADOW_FILTER_Q_TOP_K,
    TRAINING_CHECKPOINT_FORMAT,
    TRAINING_CHECKPOINT_VERSION,
    ZERO_EPSILON_EXPLORATION_MODE,
    ActionLimitExceeded,
    IncompleteGameError,
    SelfPlayTrainer,
    _file_sha256,
    evaluation_failure_kind,
)
from training.targeted_state_generator import StateGenerationError

EVALUATION_CONFIGURATIONS = EVALUATION_STRATA
TRAINING_EXPLORATION_SEED_OFFSET = 2_000_000_033
Q_RETURN_LOSS_PROTOCOL = "q-smoothl1-beta1000-v1"
ROLLING_BACKUP_INTERVAL = 100
ROLLING_BACKUP_RETENTION = 10
DEFAULT_ZERO_EPSILON_TRAINING_FRACTIONS = (
    ("fresh", 0.05),
    ("early", 0.05),
    ("mid", 0.05),
    ("late", 0.50),
    ("end", 1.00),
)
_CONFIGURATION_COMPATIBILITY_OVERRIDES = (
    {},
    {"late_game_action_limit": 4_000},
    {"near_end_score_range": (10, 18)},
    {"near_end_action_limit": 6_000},
    {"near_end_action_limit": 6_000, "near_end_score_range": (10, 18)},
    {"near_end_action_limit": 6_000, "retry_limit": 2},
    {
        "near_end_action_limit": 6_000,
        "near_end_score_range": (10, 18),
        "retry_limit": 2,
    },
    {"retry_limit": 2},
    {"near_end_action_limit": 3_000, "near_end_score_range": (18, 19)},
    {
        "near_end_action_limit": 3_000,
        "near_end_score_range": (18, 19),
        "retry_limit": 2,
    },
    {"near_end_action_limit": 2_000, "retry_limit": 2},
)

MOVE_PICKUP_RANKING_AGGREGATE_METRICS = (
    "samples",
    "loss",
    "eligible_effective_batches",
    "mean_present_depth_count",
    "q1_pickup_fraction",
    "all_pickups_above_all_placements_fraction",
    "margin_satisfied_fraction",
    "worst_pickup_minus_best_placement_gap_mean",
)
MOVE_PICKUP_RANKING_DEPTH_METRICS = (
    "samples",
    "loss",
    "q1_pickup_fraction",
    "all_pickups_above_all_placements_fraction",
    "margin_satisfied_fraction",
    "worst_pickup_minus_best_placement_gap_mean",
    "weighted_contribution",
    *MOVE_PICKUP_RANKING_DEPTH_DIAGNOSTIC_METRICS,
)
MOVE_PICKUP_RANKING_CONTINUATION_DEPTH_METRICS = (
    "best_pickup_ranking_loss",
    "best_pickup_minus_best_placement_gap_mean",
    "best_pickup_margin_satisfied_fraction",
    "strict_worst_pickup_minus_best_placement_gap_mean",
    "strict_margin_satisfied_fraction",
)
MOVE_PICKUP_RANKING_CSV_FIELDS = (
    tuple(f"move_pickup_ranking_{metric}" for metric in MOVE_PICKUP_RANKING_AGGREGATE_METRICS)
    + tuple(
        f"move_pickup_ranking_holding_{depth}_{metric}"
        for depth in range(1, 5)
        for metric in MOVE_PICKUP_RANKING_DEPTH_METRICS
    )
    + tuple(
        f"move_pickup_ranking_holding_{depth}_{metric}"
        for depth in range(2, 5)
        for metric in MOVE_PICKUP_RANKING_CONTINUATION_DEPTH_METRICS
    )
)

MOVE_FAMILY_RANKING_PROGRESS_FIELDS = (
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
)
POINTLESS_FINAL_PLACEMENT_PROGRESS_FIELDS = (
    "pointless_final_placement_ranking_samples",
    "pointless_final_placement_ranking_loss",
    "pointless_final_placement_restorative_q1_fraction",
    "pointless_final_placement_margin_satisfied_fraction",
    "pointless_final_placement_q_gap_mean",
    "pointless_final_placement_immediate_q_undo_samples",
    "pointless_final_placement_multi_piece_samples",
    "pointless_final_placement_exact_restoration_samples",
    "pointless_final_placement_equivalent_rearrangement_samples",
)
BASE_Q_TRAINING_PROGRESS_FIELDS = (
    "base_q_samples",
    "move_continuation_base_q_samples",
    "move_continuation_base_q_h2_samples",
    "move_continuation_base_q_h3_samples",
    "move_continuation_base_q_h4_samples",
)
Q_GRADIENT_STREAM_PROGRESS_FIELDS = (
    "q_primary_grad_norm_preclip",
    "q_primary_grad_clip_scale",
    "q_primary_grad_norm_postclip",
    "move_ranking_grad_norm_preclip",
    "move_ranking_grad_clip_scale",
    "move_ranking_grad_norm_postclip",
    "q_primary_move_ranking_grad_cosine",
    "q_combined_grad_norm_after_independent_clip",
)


CSV_FIELDS = (
    "game#",
    "batch#",
    "run",
    "scenario",
    "map",
    "player_count",
    "starting_score_by_seat",
    "starting_development_by_seat",
    "mission_cards_enabled",
    "emperors_favour_enabled",
    "emperors_favour_tiles",
    "bonus_marker_supply_mode",
    "bonus_marker_draw_supply",
    "starting_bonus_marker_routes",
    "state_seed",
    "action_seed",
    "winner_player",
    "winner_tier",
    "tier_to_seat_assignments",
    "final_player_scores",
    "completion_reason",
    "action_count",
    "starting_turn",
    "ending_turn",
    "turn_count",
    "total_training_decisions",
    "sampled_training_decisions",
    "upgrade_demonstration_target_decisions",
    "upgrade_demonstration_compared_samples",
    "upgrade_demonstration_loss",
    "upgrade_demonstration_rankings",
    "earned_upgrades_by_seat",
    "earned_east_west_awards",
    "earned_east_west_awards_by_seat",
    "optional_goal_stats",
    "earned_prestige_points",
    "earned_action_tiles",
    "mission_points_change",
    "observed_full_player_turns",
    "longest_claimless_player_turn_streak",
    "longest_all_move_player_turn_streak",
    "prepared_opening_choices",
    "move_action_count",
    "spent_action_count",
    "pointless_move_workflows",
    "avoidable_move_undo_candidates",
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
    "repeated_move_penalties",
    "all_move_turn_penalties",
    "moves_creating_claimable_route",
    "move_claim_conversions",
    "shadow_filter_selected_count",
    "shadow_filter_epsilon_selected_count",
    "retry_count",
    "latest_loss",
    "q_loss",
    "policy_loss",
    "total_loss",
    *BASE_Q_TRAINING_PROGRESS_FIELDS,
    *Q_GRADIENT_STREAM_PROGRESS_FIELDS,
    *MOVE_FAMILY_RANKING_PROGRESS_FIELDS,
    *MOVE_PICKUP_RANKING_CSV_FIELDS,
    *POINTLESS_FINAL_PLACEMENT_PROGRESS_FIELDS,
    "policy_q_top1_agreement",
    "policy_top1_q_rank",
    "policy_entropy",
    "policy_top2_mass",
    "policy_top5_mass",
    "policy_top10_mass",
    "policy_trunk_gradient_scale",
    "evaluation_suite_size",
    "evaluation_suite_version",
    "model_layout_version",
    "owner_input_version",
    "hidden_width_version",
    "post_symmetry_version",
    "action_selection_protocol",
    "route_planning_enabled",
    "route_planning_protocol",
    *ROUTE_PLAN_COUNT_FIELDS,
    "route_plan_seconds",
    "adaptive_goal_mode",
    *ADAPTIVE_GOAL_COUNT_FIELDS,
    *STRATEGIC_COACH_COUNT_FIELDS,
    "adaptive_goal_seconds",
    *ADAPTIVE_GOAL_PROGRESS_FIELDS,
    "reward_attribution_protocol",
    "linked_setup_claim_count",
    "linked_setup_credit_total",
    "generation_seconds",
    "play_seconds",
    "learning_seconds",
)

SHADOW_FILTER_CSV_FIELDS = (
    "game#",
    "batch#",
    "run",
    "game_maturity",
    "scenario",
    "map",
    "player_count",
    "state_seed",
    "action_seed",
    "retry_count",
    "completion_reason",
    "decision_number",
    "action_index",
    "action_type",
    "semantic_action_indices",
    "semantic_q_rank",
    "q_value",
    "q_gap_from_best",
    "semantic_policy_rank",
    "policy_probability",
    "policy_rejection_threshold",
    "q_rejection_threshold",
    "would_filter",
    "immediate_reward",
    "local_training_target",
    "local_training_adjustment",
    "reward_to_go",
    "final_training_target",
    "receives_terminal_credit",
    "terminal_credit_value",
    "acting_player",
    "acting_player_final_score",
    "acting_player_won",
    "policy_tier",
    "used_epsilon",
)

DETAILED_PROFILING_FIELDS = (
    "inference_seconds",
    "scoring_seconds",
    "execution_seconds",
    "validation_seconds",
    "observation_seconds",
    "legality_seconds",
    "selection_seconds",
    "context_seconds",
    "reward_seconds",
)


def csv_fields(*, detailed_profiling=False):
    return CSV_FIELDS + (DETAILED_PROFILING_FIELDS if detailed_profiling else ())


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    action_limit: int
    score_range: tuple[int, int] | None = None
    full_game: bool = False


DEFAULT_STAGES = (
    CurriculumStage("near_end_18_19", 10_000, (10, 17)),
    CurriculumStage("late_game_15_17", 10_000, (15, 17)),
    CurriculumStage("mid_game", 6_000, (8, 14)),
    CurriculumStage("early_game", 8_000, (0, 7)),
    CurriculumStage("full_game", 10_000, full_game=True),
)


@dataclass(frozen=True)
class PromotionCriteria:
    maximum_unfinished_rate: float = 0.05
    minimum_evaluation_completion_rate: float = 0.95
    require_tier_one_advantage: bool = True
    loss_tolerance: float = 0.10
    rolling_loss_window: int = 5

    def __post_init__(self):
        for name, value in (
            ("maximum unfinished rate", self.maximum_unfinished_rate),
            ("minimum evaluation completion rate", self.minimum_evaluation_completion_rate),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.loss_tolerance < 0:
            raise ValueError("loss tolerance cannot be negative")
        if self.rolling_loss_window < 1:
            raise ValueError("rolling loss window must be positive")


@dataclass(frozen=True)
class CurriculumConfig:
    iterations: int = 1
    training_games_per_batch: int = 5
    evaluation_games_per_batch: int = 1
    update_batch_size: int = 5
    retry_limit: int = 5
    seed: int = 124
    evaluation_seed: int = 10_000
    zero_epsilon_training_fractions: tuple[tuple[str, float], ...] = (
        DEFAULT_ZERO_EPSILON_TRAINING_FRACTIONS
    )
    opening_upgrade_bonus: int = 0
    stages: tuple[CurriculumStage, ...] = DEFAULT_STAGES
    promotion: PromotionCriteria = field(default_factory=PromotionCriteria)

    def __post_init__(self):
        for name, value in (
            ("iterations", self.iterations),
            ("training games", self.training_games_per_batch),
            ("evaluation games", self.evaluation_games_per_batch),
            ("update batch size", self.update_batch_size),
        ):
            if value < 1:
                raise ValueError(f"{name} must be positive")
        if self.retry_limit < 0:
            raise ValueError("retry limit cannot be negative")
        fractions = dict(self.zero_epsilon_training_fractions)
        if len(fractions) != len(self.zero_epsilon_training_fractions):
            raise ValueError("zero-epsilon training maturities must be unique")
        if set(fractions) != TRAINING_MATURITIES:
            raise ValueError("zero-epsilon training fractions must define every maturity")
        if any(not 0 <= fraction <= 1 for fraction in fractions.values()):
            raise ValueError("zero-epsilon training fractions must be between 0 and 1")
        if not self.stages:
            raise ValueError("at least one curriculum stage is required")


@dataclass(frozen=True)
class StateDescriptor:
    path: Path
    metadata_path: Path | None
    map_num: int
    player_count: int
    seed: int
    scenario: str | None = None
    starting_position: str = "full_game"
    evaluation_set: str | None = None
    starting_scores_by_seat: tuple[int, ...] = ()
    starting_development_by_seat: tuple[int, ...] = ()
    mission_cards_enabled: bool | None = None
    emperors_favour_enabled: bool | None = None
    emperors_favour_tiles: tuple[str, ...] = ()
    bonus_marker_supply_mode: str | None = None
    bonus_marker_draw_supply: tuple[str, ...] = ()
    starting_bonus_marker_routes: tuple[tuple[str, str, str], ...] = ()
    upgrade_demonstration_actions: tuple[tuple[int, int, bool], ...] = ()
    upgrade_demonstration_goal: tuple[int, str, int, int] | None = None
    upgrade_demonstration_secondary: tuple[str, int, int] | None = None
    prepared_opening_goals: tuple = ()
    prepared_opening_force: bool = False

    @property
    def action_seed(self):
        return self.seed + ACTION_SEED_OFFSET


class TrainingSetupIntegrityError(StateGenerationError):
    """A generated setup violates provenance or another non-retryable invariant."""


class CurriculumRunError(RuntimeError):
    """Raised when the standalone curriculum cannot safely continue."""


def _play_timing_breakdown(trajectory):
    measured = sum(
        (
            trajectory.observation_seconds,
            trajectory.legality_seconds,
            trajectory.inference_seconds,
            trajectory.selection_seconds,
            trajectory.context_seconds,
            trajectory.scoring_seconds,
            trajectory.execution_seconds,
            trajectory.validation_seconds,
            trajectory.reward_seconds,
        )
    )
    loop_seconds = max(trajectory.play_seconds - measured, 0.0)
    timings = (
        ("observation", trajectory.observation_seconds),
        ("legality", trajectory.legality_seconds),
        ("inference", trajectory.inference_seconds),
        ("selection", trajectory.selection_seconds),
        ("context/threats", trajectory.context_seconds),
        ("scoring", trajectory.scoring_seconds),
        ("execution", trajectory.execution_seconds),
        ("validation", trajectory.validation_seconds),
        ("rewards", trajectory.reward_seconds),
        ("loop/control", loop_seconds),
    )
    return ", ".join(f"{name} {seconds:.2f}s" for name, seconds in timings if seconds >= 1)


def _format_game_numbers(game_numbers):
    numbers = list(dict.fromkeys(game_numbers))
    if len(numbers) > 1 and numbers == list(range(numbers[0], numbers[-1] + 1)):
        return f"{numbers[0]}-{numbers[-1]}"
    if len(numbers) < 2:
        return str(numbers[0])
    if len(numbers) == 2:
        return f"{numbers[0]} and {numbers[1]}"
    return f"{', '.join(map(str, numbers[:-1]))}, and {numbers[-1]}"


def _pointless_move_attribution_lines(maturity_trajectories):
    """Format one aggregate-only audit summary for a completed training batch."""
    items = tuple(maturity_trajectories)
    totals = dict.fromkeys(POINTLESS_MOVE_ATTRIBUTION_FIELDS, 0)
    total_moves = 0
    total_pointless = 0
    by_maturity = {}
    for maturity, trajectory in items:
        total_moves += getattr(trajectory, "move_action_count", 0)
        pointless = getattr(trajectory, "pointless_normal_move_workflows", 0)
        total_pointless += pointless
        stage = by_maturity.setdefault(maturity, [0, 0])
        stage[0] += getattr(trajectory, "move_action_count", 0)
        stage[1] += pointless
        audit = getattr(trajectory, "pointless_move_attribution", {})
        for field_name in totals:
            totals[field_name] += int(audit.get(field_name, 0) or 0)

    def percentage(numerator, denominator):
        return "n/a" if not denominator else f"{100 * numerator / denominator:.1f}%"

    def pointless_percentage(field_name):
        return percentage(totals[field_name], total_pointless)

    lines = [
        "POINTLESS MOVE ATTRIBUTION",
        f"total normal Moves: {total_moves}",
        f"total pointless normal Moves: {total_pointless}",
        f"pointless rate / 100 normal Moves: {percentage(total_pointless, total_moves)}",
        "By selection source:",
    ]
    for key, label in (
        ("ranked_top_k", "ranked Top-K"),
        ("epsilon_random", "epsilon/random"),
        ("other", "other/preloaded"),
    ):
        numerator = totals[f"pointless_audit_{key}_moves"]
        denominator = totals[f"pointless_audit_all_{key}_moves"]
        lines.append(
            f"  {label}: {numerator} / {denominator} pointless "
            f"({percentage(numerator, denominator)})"
        )
    lines.append("  workflow exploration: inactive (no separate selection path)")
    other_type = total_pointless - (
        totals["pointless_audit_exact_restoration_moves"]
        + totals["pointless_audit_equivalent_rearrangement_moves"]
    )
    lines.extend(
        (
            "Among pointless Moves by initiating rank: "
            f"Q1 {percentage(totals['pointless_audit_q1_moves'], total_pointless)}, "
            f"Q2 {percentage(totals['pointless_audit_q2_moves'], total_pointless)}, "
            f"Q3 {percentage(totals['pointless_audit_q3_moves'], total_pointless)}, "
            f"Q4+ {percentage(totals['pointless_audit_q4_plus_moves'], total_pointless)}, "
            "exploration/unranked "
            f"{pointless_percentage('pointless_audit_exploration_unranked_moves')}",
            "By pointless type: "
            "exact restoration "
            f"{pointless_percentage('pointless_audit_exact_restoration_moves')}, "
            "equivalent rearrangement "
            f"{pointless_percentage('pointless_audit_equivalent_rearrangement_moves')}, "
            f"other {percentage(other_type, total_pointless)}",
            "By pieces moved: "
            + ", ".join(
                f"Move{depth} {pointless_percentage(f'pointless_audit_move{depth}_moves')}"
                for depth in range(1, 6)
            ),
            "By effective Move capacity: "
            + ", ".join(
                f"Move{capacity} "
                f"{pointless_percentage(f'pointless_audit_effective_capacity_{capacity}_moves')}"
                for capacity in range(1, 6)
            ),
            "Pathology overlap: "
            "immediate Q-Undo "
            f"{pointless_percentage('pointless_audit_immediate_q_undo_moves')}, "
            "repeated Move "
            f"{pointless_percentage('pointless_audit_repeated_penalty_moves')}, "
            "all-Move turn "
            f"{pointless_percentage('pointless_audit_all_move_turn_moves')}, "
            "avoidable-extra-Move "
            f"{pointless_percentage('pointless_audit_avoidable_extra_move_actions')}, "
            "consecutive-Move1 "
            f"{pointless_percentage('pointless_audit_consecutive_move1_moves')}",
            "By maturity: "
            + ", ".join(
                f"{maturity} {pointless}/{moves} ({percentage(pointless, moves)})"
                for maturity, (moves, pointless) in sorted(by_maturity.items())
            ),
        )
    )
    return tuple(lines)


def _rounded_seconds(value):
    return round(float(value), 2)


def _trajectory_turns(trajectory):
    """Use the same turn definition for the terminal log and CSV."""
    turn_numbers = getattr(trajectory, "turn_numbers", None)
    terminal_turn = getattr(trajectory, "terminal_turn", None)
    if turn_numbers is None or terminal_turn is None:
        return None, None, None
    starting_turn, ending_turn = turn_numbers
    return starting_turn, ending_turn, ending_turn - starting_turn + int(terminal_turn)


def _game_length_summary(trajectory, *, detailed=False):
    _, _, turns = _trajectory_turns(trajectory)
    summary = f"{turns} turns" if turns is not None else "turns unavailable"
    if detailed:
        summary += (
            f"; {len(trajectory.action_trace)} interactions; "
            f"{trajectory.spent_action_count} paid actions"
        )
    return summary


def _route_plan_summary(trajectory, *, detailed=False):
    if not getattr(trajectory, "route_planning_enabled", False):
        return ""
    if (
        trajectory.route_plans_committed == trajectory.route_plans_converted
        and not trajectory.route_plans_aborted
    ):
        summary = (
            f"; plans {trajectory.route_plans_converted}/{trajectory.route_plan_attempts} completed"
        )
    else:
        summary = (
            f"; plans {trajectory.route_plans_committed}/{trajectory.route_plan_attempts} committed, "
            f"{trajectory.route_plans_converted} completed, {trajectory.route_plans_aborted} aborted"
        )
    if not detailed:
        return summary
    summary += f", {trajectory.route_plan_interactions} planned interactions, {trajectory.route_plan_seconds:.2f}s"
    strategic = tuple(getattr(trajectory, field, 0) for field in STRATEGIC_COACH_COUNT_FIELDS)
    if any(strategic):
        responses, grants, recoveries = strategic
        summary += f"; strategy: {responses} responses, {grants} extra-action marker plans, {recoveries} empty-reserve recovery plans"
    mode = getattr(trajectory, "adaptive_goal_mode", "off")
    if mode == "off":
        return summary
    choices = trajectory.adaptive_teacher_choices + trajectory.adaptive_learned_choices
    summary += f"; goals ({mode}): {choices}/{trajectory.adaptive_goal_attempts} selected"
    summary += f", {trajectory.adaptive_goal_fallbacks} fallbacks"
    if trajectory.adaptive_teacher_choices and trajectory.adaptive_learned_choices:
        summary += (
            f" ({trajectory.adaptive_teacher_choices} teacher, "
            f"{trajectory.adaptive_learned_choices} learned)"
        )
    if mode == "teacher" or trajectory.adaptive_teacher_labels:
        summary += f", {trajectory.adaptive_teacher_labels} labels"
    return summary + f", {trajectory.adaptive_goal_seconds:.2f}s"


def _verify_playable_weights(training_weights, training_observation, model):
    """Require the playable copy to match the completed training weights."""
    model_weights = model.get("state_dict")
    if (
        not isinstance(training_weights, dict)
        or not training_weights
        or not isinstance(model_weights, dict)
        or training_weights.keys() != model_weights.keys()
    ):
        raise ValueError("Completed backup has missing or mismatched playable model weights")
    model_observation = {key: model.get(key) for key in observation_schema_metadata()}
    validate_model_observation_schema_metadata(training_observation, "Training checkpoint")
    validate_model_observation_schema_metadata(model_observation, "Playable model")
    # The documented migration may convert only the training checkpoint from
    # v5 to v6. Its old playable model is still the same zero-expanded model.
    migrated_copy = training_observation == observation_schema_metadata() and model_observation == {
        "observation_schema_version": 5,
        "observation_size": LEGACY_OBSERVATION_SIZE_V5,
        "observation_schema_fingerprint": LEGACY_OBSERVATION_SCHEMA_V5_FINGERPRINT,
    }
    if training_observation != model_observation and not migrated_copy:
        raise ValueError("Completed backup has mismatched playable observation schemas")
    if migrated_copy and "layer1.weight" not in training_weights:
        raise ValueError("Completed backup is missing the migrated playable input layer")
    for name, trained in training_weights.items():
        playable = model_weights[name]
        if not isinstance(trained, torch.Tensor) or not isinstance(playable, torch.Tensor):
            raise ValueError(f"Completed backup has invalid playable model tensor: {name}")
        same_dtype = trained.dtype == playable.dtype
        if migrated_copy and name == "layer1.weight":
            matches = (
                same_dtype
                and trained.ndim == playable.ndim == 2
                and trained.shape[0] == playable.shape[0]
                and trained.shape[1] == OBSERVATION_SIZE
                and playable.shape[1] == LEGACY_OBSERVATION_SIZE_V5
                and torch.equal(trained[:, :LEGACY_OBSERVATION_SIZE_V5], playable)
                and torch.count_nonzero(trained[:, LEGACY_OBSERVATION_SIZE_V5:]).item() == 0
            )
        else:
            matches = (
                same_dtype and trained.shape == playable.shape and torch.equal(trained, playable)
            )
        if not matches:
            raise ValueError(f"Completed backup has mismatched playable model weights: {name}")


def _validate_backup_artifacts(
    checkpoint_path, model_path, *, compare_playable=False, expected_hidden_width=None
):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("training_checkpoint_format") != TRAINING_CHECKPOINT_FORMAT
    ):
        raise ValueError("Rolling backup contains an invalid training checkpoint format")
    if checkpoint.get("training_checkpoint_version") != TRAINING_CHECKPOINT_VERSION:
        raise ValueError("Rolling backup contains an invalid training checkpoint version")
    training_layout = model_layout_version(checkpoint, "Training checkpoint")
    training_post_symmetry = validate_post_symmetry(checkpoint, "Training checkpoint")
    training_owner_input = validate_owner_input(
        checkpoint, "Training checkpoint", require_weight=False
    )
    training_hidden_width = validate_hidden_width(checkpoint, "Training checkpoint")
    if expected_hidden_width is not None and training_hidden_width != expected_hidden_width:
        raise ValueError("Training checkpoint does not use the required hidden width")
    curriculum_state = checkpoint.get("curriculum_state")
    if compare_playable:
        training_weights = checkpoint.get("state_dict")
        training_observation = {key: checkpoint.get(key) for key in observation_schema_metadata()}
    # Keep only model tensors when comparing, not the large Adam optimizer state.
    del checkpoint

    model = torch.load(model_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(model, dict)
        or model.get("model_checkpoint_format") != MODEL_CHECKPOINT_FORMAT
    ):
        raise ValueError("Rolling backup contains an invalid model checkpoint format")
    if model.get("model_checkpoint_version") != MODEL_CHECKPOINT_VERSION:
        raise ValueError("Rolling backup contains an invalid model checkpoint version")
    if validate_owner_input(model, "Playable model", require_weight=False) != training_owner_input:
        raise ValueError("Completed backup has mismatched owner input encodings")
    if validate_hidden_width(model, "Playable model") != training_hidden_width:
        raise ValueError("Completed backup has mismatched hidden widths")
    if validate_post_symmetry(model, "Playable model") != training_post_symmetry:
        raise ValueError("Completed backup has mismatched post symmetry encodings")
    if model_layout_version(model, "Playable model") != training_layout:
        raise ValueError("Completed backup has mismatched model layouts")
    if compare_playable:
        _verify_playable_weights(training_weights, training_observation, model)
    return curriculum_state


def verify_completed_backup(directory):
    """Check an explicitly trusted completed backup before restoring its files."""
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("backup_kind") != "completed_batch":
        raise ValueError("Not a completed curriculum backup")
    for filename, key in (
        ("training_checkpoint.pth", "training_checkpoint_sha256"),
        ("hansa_nn_model.pth", "model_sha256"),
        ("results.csv", "results_sha256"),
    ):
        if _file_sha256(directory / filename) != metadata.get(key):
            raise ValueError(f"Completed backup failed integrity verification: {filename}")
    state = _validate_backup_artifacts(
        directory / "training_checkpoint.pth",
        directory / "hansa_nn_model.pth",
        compare_playable=True,
    )
    if (
        not isinstance(state, dict)
        or not isinstance(metadata.get("configuration_signature"), str)
        or state.get("batch_complete") is not True
        or state.get("results_sha256") != metadata["results_sha256"]
        or state.get("batch_number") != metadata.get("batch_number")
        or state.get("configuration_signature") != metadata.get("configuration_signature")
    ):
        raise ValueError("Completed backup has a mismatched checkpoint and results CSV")
    return metadata


class CurriculumRunner:
    _supports_mixed_plan = False
    _supports_focused_profile = False
    _supports_verified_partial_restart = False

    def __init__(
        self,
        trainer: SelfPlayTrainer,
        config: CurriculumConfig,
        *,
        checkpoint_path,
        playable_model_path,
        csv_path,
        temporary_directory="training_output/curriculum/states",
        failure_directory="training_data/failures",
        evaluation_suite_directory="training_data/generated/evaluation",
        evaluation_record_directory=None,
        backup_directory="training_output/backups",
        progress_callback=None,
        stop_after_evaluation_callback=None,
    ):
        self.trainer = trainer
        self.config = config
        self.checkpoint_path = Path(checkpoint_path)
        self.playable_model_path = Path(playable_model_path)
        self.csv_path = Path(csv_path)
        self.shadow_filter_csv_path = self.csv_path.with_name("filter_shadow.csv")
        self.temporary_directory = Path(temporary_directory)
        self.failure_directory = Path(failure_directory)
        self.evaluation_suite_directory = Path(evaluation_suite_directory)
        self.evaluation_record_directory = evaluation_record_directory
        self.backup_directory = Path(backup_directory)
        self.progress_callback = progress_callback
        self.stop_after_evaluation_callback = stop_after_evaluation_callback
        self.stopped_after_evaluation = False
        self._reported_generated_evaluation = False
        self._captured_errors = set()
        self._latest_descriptor = None
        saved = trainer.curriculum_state or {}
        if "focused_profile" in saved and not self._supports_focused_profile:
            raise ValueError("This checkpoint requires its original focused curriculum profile")
        if "mixed_plan_id" in saved and not self._supports_mixed_plan:
            raise ValueError("This checkpoint requires its original mixed training plan")
        if saved.get("batch_complete") is False and not self._supports_verified_partial_restart:
            raise ValueError(
                "Checkpoint contains an unfinished curriculum batch; restore a completed batch"
                + self._recovery_hint(saved)
            )
        self._start_new_results_csv = False
        if "results_sha256" in saved:
            results_digest = saved["results_sha256"]
            try:
                self.csv_path.lstat()
            except FileNotFoundError:
                if (
                    (
                        saved.get("batch_complete") is True
                        or (
                            self._supports_verified_partial_restart
                            and saved.get("batch_complete") is False
                            and saved.get("upgrade_demonstration_partial_version") == 1
                        )
                    )
                    and isinstance(results_digest, str)
                    and len(results_digest) == 64
                    and all(char in "0123456789abcdef" for char in results_digest)
                    and not self._supports_mixed_plan
                    and not config.opening_upgrade_bonus
                    and not trainer.config.opening_placement_preference
                    and not trainer.config.learn_avoidable_move_undos
                ):
                    require_isolated_outputs((self.csv_path,), backup_root=self.backup_directory)
                    if not self.playable_model_path.is_file():
                        raise ValueError("Missing the completed checkpoint's playable model")
                    self._start_new_results_csv = True
            if not self._start_new_results_csv and (
                not self.csv_path.is_file() or _file_sha256(self.csv_path) != results_digest
            ):
                raise ValueError(
                    "Checkpoint and results CSV do not match; restore a completed batch"
                    + self._recovery_hint(saved)
                )
        compatible_signatures = {
            self._configuration_signature(**overrides)
            for overrides in _CONFIGURATION_COMPATIBILITY_OVERRIDES
        }
        compatible_signatures.update(
            self._configuration_signature(include_zero_epsilon=False, **overrides)
            for overrides in _CONFIGURATION_COMPATIBILITY_OVERRIDES
        )
        compatible_signatures.update(
            self._configuration_signature(
                legacy_zero_epsilon_training_fraction=0.05,
                **overrides,
            )
            for overrides in _CONFIGURATION_COMPATIBILITY_OVERRIDES
        )
        if (
            saved.get("configuration_version", 1) >= 4
            and saved.get("configuration_signature") not in compatible_signatures
        ):
            raise ValueError("Checkpoint curriculum configuration is incompatible")
        self.stage_index = saved.get("stage_index", 0)
        self.batch_number = saved.get("batch_number", 0)
        self.game_number = saved.get("game_number", 0)
        # Old SmoothL1(beta=1) history has a different numerical loss scale.
        # Do not mix it into the current promotion gate. Keep all checkpoint
        # counters, model/optimizer state and historical CSV rows unchanged.
        compatible_loss_scale = saved.get("q_return_loss_protocol") == Q_RETURN_LOSS_PROTOCOL
        self.rolling_losses = list(saved.get("rolling_losses", ())) if compatible_loss_scale else []
        self.report_game_number = self.game_number if self._start_new_results_csv else 0
        self.report_batch_number = self.batch_number if self._start_new_results_csv else 0
        if self.csv_path.is_file():
            with self.csv_path.open(newline="", encoding="utf-8-sig") as source:
                rows = csv.DictReader(source)
                first = next(rows, None)
                if first is not None:
                    self.report_game_number = int(first["game#"])
                    self.report_batch_number = int(first["batch#"])
                    for row in rows:
                        self.report_game_number = max(self.report_game_number, int(row["game#"]))
                        self.report_batch_number = max(self.report_batch_number, int(row["batch#"]))
                    if saved.get("batch_number", 0) and "batch_complete" not in saved:
                        # Only legacy checkpoints need this additional check. Stream again so
                        # even unsorted history needs no retained rows.
                        source.seek(0)
                        if not any(
                            int(row["batch#"]) == self.report_batch_number
                            and interpret_results_row(row).run_type == "evaluation"
                            for row in csv.DictReader(source)
                        ):
                            raise ValueError(
                                "Legacy checkpoint has no evaluation in the latest results batch; "
                                "restore a completed batch"
                            )
        if self.stage_index >= len(config.stages):
            raise ValueError("Checkpoint curriculum stage is not configured")

    def _report(self, message):
        if self.progress_callback is not None:
            if hasattr(self, "run_batch_number"):
                message = f"[Batch {self.run_batch_number}/{self.config.iterations}] {message}"
            self.progress_callback(message)

    def _rolling_backup_due(self):
        completed_games = self.trainer.progress.completed_games
        return completed_games > 0 and completed_games % ROLLING_BACKUP_INTERVAL == 0

    def _backup_directories(self, prefix):
        return sorted(
            (
                path
                for path in self.backup_directory.glob(f"{prefix}_*")
                if path.is_dir() and path.name.removeprefix(f"{prefix}_").isdigit()
            ),
            key=lambda path: int(path.name.split("_", 1)[1]),
        )

    def _recovery_hint(self, saved):
        for directory in reversed(self._backup_directories("batch")):
            try:
                metadata = verify_completed_backup(directory)
            except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError):
                continue
            if metadata.get("batch_number") != int(directory.name.split("_", 1)[1]):
                continue
            if metadata["configuration_signature"] == saved.get("configuration_signature"):
                return f". Verified recovery pair: {directory}"
        return ""

    def _preserve_legacy_backup(self):
        destination = self.backup_directory / f"legacy_batch_{self.batch_number:04d}"
        sources = {
            "training_checkpoint.pth": self.checkpoint_path,
            "hansa_nn_model.pth": self.playable_model_path,
            "results.csv": self.csv_path,
        }
        sources = {name: path for name, path in sources.items() if path.exists()}
        if not sources:
            return
        if not all(path.is_file() for path in sources.values()):
            raise ValueError("Legacy recovery inputs must be files before starting the upgrade.")
        expected = {name: _file_sha256(path) for name, path in sources.items()}
        if destination.exists():
            if not destination.is_dir() or any(
                not (destination / name).is_file() or _file_sha256(destination / name) != digest
                for name, digest in expected.items()
            ):
                raise ValueError(
                    f"Existing legacy backup differs: {destination}. "
                    "Keep it and use new output paths."
                )
        else:
            self.backup_directory.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix=".legacy.", dir=self.backup_directory))
            try:
                for name, source in sources.items():
                    target = temporary / name
                    shutil.copy2(source, target)
                    if _file_sha256(target) != expected[name]:
                        raise OSError(f"Legacy recovery copy failed integrity verification: {name}")
                temporary.rename(destination)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary, ignore_errors=True)
        self._report(f"Preserved legacy files (relationship unverified): {destination}")

    def _create_rolling_backup(self, *, completed_batch=False):
        if not completed_batch and not self._rolling_backup_due():
            return None
        completed_games = self.trainer.progress.completed_games
        prefix = "batch" if completed_batch else "game"
        number = self.batch_number if completed_batch else completed_games
        final_directory = self.backup_directory / f"{prefix}_{number:04d}"
        if final_directory.is_dir():
            if completed_batch:
                metadata = verify_completed_backup(final_directory)
                state = self.trainer.curriculum_state
                if metadata["results_sha256"] != state["results_sha256"] or metadata[
                    "training_checkpoint_sha256"
                ] != _file_sha256(self.checkpoint_path):
                    raise ValueError("Existing completed backup has different run contents")
            return final_directory

        if completed_batch and not self.playable_model_path.is_file():
            raise ValueError(
                "Cannot create completed backup: no playable model file at "
                f"{self.playable_model_path}. "
                "Copy hansa_nn_model.pth from the same completed backup to that path, "
                "or pass --playable-model pointing to a separate existing copy."
            )

        self.backup_directory.mkdir(parents=True, exist_ok=True)
        temporary_directory = Path(
            tempfile.mkdtemp(
                prefix=f".{final_directory.name}.",
                suffix=".tmp",
                dir=self.backup_directory,
            )
        )
        try:
            model_backup = temporary_directory / "hansa_nn_model.pth"
            checkpoint_backup = temporary_directory / "training_checkpoint.pth"
            shutil.copy2(self.playable_model_path, model_backup)
            shutil.copy2(self.checkpoint_path, checkpoint_backup)
            if not completed_batch:
                _validate_backup_artifacts(checkpoint_backup, model_backup)
            checkpoint_hash = _file_sha256(checkpoint_backup)
            model_hash = _file_sha256(model_backup)
            if checkpoint_hash != _file_sha256(self.checkpoint_path):
                raise OSError("Rolling training-checkpoint copy failed integrity verification")
            if model_hash != _file_sha256(self.playable_model_path):
                raise OSError("Rolling model copy failed integrity verification")
            metadata = {
                "backup_kind": "completed_batch" if completed_batch else "training_milestone",
                "completed_training_games": completed_games,
                "batch_number": self.batch_number,
                "timestamp": datetime.now(UTC).isoformat(),
                "training_updates": self.trainer.progress.training_updates,
                "training_checkpoint_format": TRAINING_CHECKPOINT_FORMAT,
                "training_checkpoint_version": TRAINING_CHECKPOINT_VERSION,
                "model_checkpoint_format": MODEL_CHECKPOINT_FORMAT,
                "model_checkpoint_version": MODEL_CHECKPOINT_VERSION,
                "training_checkpoint_sha256": checkpoint_hash,
                "model_sha256": model_hash,
            }
            if completed_batch:
                results_backup = temporary_directory / "results.csv"
                shutil.copy2(self.csv_path, results_backup)
                metadata["results_sha256"] = self.trainer.curriculum_state["results_sha256"]
                metadata["configuration_signature"] = self.trainer.curriculum_state[
                    "configuration_signature"
                ]
            (temporary_directory / "metadata.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if completed_batch:
                verify_completed_backup(temporary_directory)
            temporary_directory.replace(final_directory)
        except Exception:
            shutil.rmtree(temporary_directory, ignore_errors=True)
            raise

        retention = 2 if completed_batch else ROLLING_BACKUP_RETENTION
        for expired in self._backup_directories(prefix)[:-retention]:
            shutil.rmtree(expired)
        return final_directory

    def _active_evaluation_entries(self):
        manifest_path = self.evaluation_suite_directory / "manifest.json"
        if not manifest_path.is_file():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, list) or not all(
            isinstance(item, dict) and isinstance(item.get("evaluation_set", "mid_late_end"), str)
            for item in manifest
        ):
            raise CurriculumRunError(f"Invalid evaluation manifest: {manifest_path}")
        entries = [
            item
            for item in manifest
            if item.get("evaluation_set", "mid_late_end") in ACTIVE_EVALUATION_SETS
        ]
        if not entries:
            raise CurriculumRunError(
                f"No active evaluation positions in {manifest_path}; "
                "training requires an evaluation after every batch"
            )
        for entry in entries:
            # Validate the fields used to construct fixed StateDescriptors before
            # recording any learner updates, without reading each saved board.
            required_strings = ("save_file", "metadata_file")
            required_ints = ("map_num", "player_count", "seed")
            version = entry.get("suite_version", 1)
            if (
                any(
                    not isinstance(entry.get(key), str) or not entry[key]
                    for key in required_strings
                )
                or any(type(entry.get(key)) is not int for key in required_ints)
                or (entry["map_num"], entry["player_count"]) not in EVALUATION_CONFIGURATIONS
                or not (
                    (type(version) is int and version > 0)
                    or (isinstance(version, str) and version.isdecimal() and int(version) > 0)
                )
                or any(
                    not isinstance(entry.get(key, []), list)
                    or any(type(value) is not int for value in entry.get(key, []))
                    for key in ("starting_score_by_seat", "starting_development_by_seat")
                )
                or any(
                    entry.get(key) is not None and type(entry[key]) is not bool
                    for key in (
                        "mission_cards",
                        "emperors_favour",
                        "promo_markers",
                        "immediate_finish",
                    )
                )
                or any(
                    entry.get(key) is not None and not isinstance(entry[key], str)
                    for key in ("scenario", "bonus_marker_setup")
                )
            ):
                raise CurriculumRunError(f"Invalid active evaluation entry in {manifest_path}")
        return entries

    def _evaluation_game_count(self):
        manifest = self._active_evaluation_entries()
        return self.config.evaluation_games_per_batch if manifest is None else len(manifest)

    def _configuration_signature(
        self,
        *,
        near_end_action_limit=None,
        near_end_score_range=None,
        late_game_action_limit=None,
        retry_limit=None,
        include_zero_epsilon=True,
        legacy_zero_epsilon_training_fraction=None,
    ):
        stages = [
            replace(
                stage,
                action_limit=(
                    near_end_action_limit
                    if stage.name == "near_end_18_19" and near_end_action_limit is not None
                    else late_game_action_limit
                    if stage.name == "late_game_15_17" and late_game_action_limit is not None
                    else stage.action_limit
                ),
                score_range=(
                    near_end_score_range
                    if stage.name == "near_end_18_19" and near_end_score_range is not None
                    else stage.score_range
                ),
            )
            if (
                stage.name == "near_end_18_19"
                and (near_end_action_limit is not None or near_end_score_range is not None)
            )
            or (stage.name == "late_game_15_17" and late_game_action_limit is not None)
            else stage
            for stage in self.config.stages
        ]
        data = {
            "update_batch_size": self.config.update_batch_size,
            "retry_limit": self.config.retry_limit if retry_limit is None else retry_limit,
            "seed": self.config.seed,
            "evaluation_seed": self.config.evaluation_seed,
            "stages": [asdict(stage) for stage in stages],
            "promotion": asdict(self.config.promotion),
        }
        if include_zero_epsilon:
            if legacy_zero_epsilon_training_fraction is not None:
                data["zero_epsilon_training_fraction"] = legacy_zero_epsilon_training_fraction
            else:
                data["zero_epsilon_training_fractions"] = dict(
                    self.config.zero_epsilon_training_fractions
                )
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def _training_exploration_mode(self, maturity, training_game_number=None):
        game_number = self.game_number if training_game_number is None else training_game_number
        rng = random.Random(
            self.config.seed + TRAINING_EXPLORATION_SEED_OFFSET + game_number * 1_000_003
        )
        fraction = dict(self.config.zero_epsilon_training_fractions)[maturity]
        if rng.random() < fraction:
            return ZERO_EPSILON_EXPLORATION_MODE
        return NORMAL_EXPLORATION_MODE

    def _curriculum_state(self, *, batch_complete=True):
        state = {
            "configuration_version": 4,
            "configuration_signature": self._configuration_signature(),
            "batch_complete": batch_complete,
            "stage_index": self.stage_index,
            "batch_number": self.batch_number,
            "game_number": self.game_number,
            "rolling_losses": self.rolling_losses,
            "q_return_loss_protocol": Q_RETURN_LOSS_PROTOCOL,
        }
        summary = getattr(self, "search_teaching_summary", None)
        if summary is not None and summary["batch_number"] == self.batch_number:
            state["search_teaching"] = summary
        summary = getattr(self, "human_teaching_summary", None)
        if summary is not None and summary["batch_number"] == self.batch_number:
            state["human_teaching"] = summary
        return state

    def _generate_state(self, stage, seed, directory, *, map_num=None, player_count=None):
        raise NotImplementedError

    def _training_attempt_count(self):
        return self.config.retry_limit + 1

    def _training_attempt_setup_seed(self, seed, retry_count):
        return seed

    def _generate_recovery_state(self, stage, seed, directory, retry_count):
        raise NotImplementedError

    def _record_training_retry_group(self, game_index, attempts, *, will_retry):
        """Persist exhausted attempt groups even when no board could be generated."""
        self.failure_directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        directory = Path(
            tempfile.mkdtemp(prefix=f"retry-group-{timestamp}_", dir=self.failure_directory)
        )
        details = {
            "failure_kind": "training_retry_exhaustion",
            "run_type": "training",
            "batch_number": self.batch_number,
            "report_batch_number": self.report_batch_number,
            "game_index": game_index,
            "game_number": self.game_number + 1,
            "report_game_number": self.report_game_number + 1,
            "training_generation_number": getattr(self, "training_generation_number", None),
            "will_retry": will_retry,
            "attempts": attempts,
        }
        (directory / "diagnostics.json").write_text(
            json.dumps(details, indent=2) + "\n", encoding="utf-8"
        )
        self._report(f"Saved exhausted training attempts: {directory}")

    @staticmethod
    def _stage_label(stage):
        return "full_game" if stage.full_game else "mixed_end_game"

    @staticmethod
    def _stage_action_limit(stage):
        return stage.action_limit

    def _training_action_limit(self, stage, _descriptor):
        return self._stage_action_limit(stage)

    def _evaluation_action_limit(self, stage, _descriptor):
        return self._stage_action_limit(stage)

    def _failure_callback(self, stage, descriptor, retry_count, run_type):
        def capture(game, action_trace, seat_tiers, error):
            try:
                directory = self._save_failure(
                    stage,
                    descriptor,
                    retry_count,
                    run_type,
                    error,
                    game=game,
                    action_trace=action_trace,
                    seat_tiers=seat_tiers,
                )
            except OSError as log_error:
                # A diagnostic bundle must not hide the original gameplay failure.
                self._report(f"Could not save {run_type} failure details: {log_error}")
                return
            self._captured_errors.add(id(error))
            if isinstance(error, IncompleteGameError) and not isinstance(
                error, ActionLimitExceeded
            ):
                self._report(f"Saved no-legal-interaction state: {directory}")

        return capture

    def _save_failure(
        self,
        stage,
        descriptor,
        retry_count,
        run_type,
        error,
        *,
        game=None,
        action_trace=(),
        seat_tiers=(),
    ):
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        self.failure_directory.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=f"{timestamp}_", dir=self.failure_directory))
        if descriptor is not None and descriptor.path.is_file():
            shutil.copy2(descriptor.path, directory / "source_state.hansa")
        latest_state_error = None
        if game is not None:
            try:
                save_game(game, directory / "latest_state.hansa")
            except Exception as save_error:
                latest_state_error = repr(save_error)
        (directory / "action_trace.json").write_text(
            json.dumps(list(action_trace), indent=2) + "\n", encoding="utf-8"
        )
        details = {
            "curriculum_stage": (
                stage.name if descriptor is None else descriptor.scenario or stage.name
            ),
            "starting_position": None if descriptor is None else descriptor.starting_position,
            "run_type": run_type,
            "evaluation_set": None if descriptor is None else descriptor.evaluation_set,
            "state_seed": None if descriptor is None else descriptor.seed,
            "action_seed": (
                None
                if descriptor is None
                else descriptor.action_seed + (retry_count if run_type == "evaluation" else 0)
            ),
            "map": None if descriptor is None else descriptor.map_num,
            "player_count": None if descriptor is None else descriptor.player_count,
            "tier_assignments": [tier.number for tier in seat_tiers],
            "source_state": None if descriptor is None else str(descriptor.path),
            "checkpoint_path": str(self.checkpoint_path),
            "retry_count": retry_count,
            "failure_kind": evaluation_failure_kind(error),
            "exception_type": type(error).__name__,
            "turn_number": None if game is None else game.turn_number,
            "recorded_interactions": len(action_trace),
            "exception": repr(error),
            "traceback": "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            ),
            "latest_state_save_error": latest_state_error,
        }
        (directory / "diagnostics.json").write_text(
            json.dumps(details, indent=2) + "\n", encoding="utf-8"
        )
        return directory

    def _trajectory_row(
        self,
        trajectory,
        descriptor,
        stage,
        run_type,
        retry_count,
        latest_loss,
        game_number,
        *,
        generation_seconds=0.0,
        learning_seconds=0.0,
        action_seed=None,
        evaluation_suite_size=None,
        evaluation_suite_version=None,
        training_sample_coverage=None,
    ):
        winner_players = [index + 1 for index in trajectory.winner_indices]
        winner_tiers = [trajectory.seat_tiers[index] for index in trajectory.winner_indices]
        move_action_count = getattr(trajectory, "move_action_count", 0)
        spent_action_count = getattr(trajectory, "spent_action_count", 0)
        moves_creating_claimable_route = getattr(trajectory, "moves_creating_claimable_route", 0)
        move_claim_conversions = getattr(trajectory, "move_claim_conversions", 0)
        completion_reason = getattr(trajectory, "completion_reason", "normal")
        route_planning_enabled = bool(getattr(trajectory, "route_planning_enabled", False))
        adaptive_goal_mode = getattr(trajectory, "adaptive_goal_mode", "off")
        if adaptive_goal_mode not in ADAPTIVE_GOAL_MODES:
            adaptive_goal_mode = "unknown"
        starting_turn, ending_turn, turn_count = _trajectory_turns(trajectory)
        scenario_label = descriptor.scenario or stage.name
        maturity = _maturity_from_stage_name(scenario_label.partition("+")[0])
        is_training = run_type in {"training", "training_timeout"}
        if is_training:
            exploration = getattr(trajectory, "training_exploration_mode", NORMAL_EXPLORATION_MODE)
            run = f"training_{maturity}"
            if exploration == ZERO_EPSILON_EXPLORATION_MODE:
                run += "_zero_epsilon"
            scenario = _scenario_from_legacy_row(
                {"curriculum_stage": scenario_label, "training_stage": maturity}
            )
        else:
            run = f"evaluation_{descriptor.evaluation_set or 'mid_late_end'}"
            scenario = "" if descriptor.evaluation_set == "fresh" else scenario_label
        demonstration_rankings = None
        if is_training and descriptor.upgrade_demonstration_actions:
            rankings = [
                asdict(decision.upgrade_demonstration_ranking)
                for decision in trajectory.decisions
                if decision.upgrade_demonstration_ranking is not None
                and not getattr(decision, "route_planned", False)
                and not getattr(decision, "adaptive_goal_source", None)
            ]
            if descriptor.upgrade_demonstration_secondary is not None and rankings:
                _, _, secondary_index = descriptor.upgrade_demonstration_secondary
                goal = rankings[-1]
                # Only an actual same-player, same-turn next AI decision with the
                # second upgrade still legal counts as an opportunity. A
                # committed planner interaction is not a network preference.
                following = next(
                    (
                        d
                        for d in trajectory.decisions
                        if not d.upgrade_demonstration and not d.scripted_filler
                    ),
                    None,
                )
                chosen_next = None
                if (
                    following is not None
                    and not getattr(following, "route_planned", False)
                    and not getattr(following, "adaptive_goal_source", None)
                    and following.acting_player_index + 1 == goal["actor"]
                    and following.game_turn_number == goal["turn"]
                    and bool(following.legal_action_mask[secondary_index])
                ):
                    chosen_next = following.action_index == secondary_index
                goal["planned_secondary_chosen_next"] = chosen_next
            demonstration_rankings = json.dumps(rankings, separators=(",", ":"), allow_nan=False)
        prepared_choices = None
        if is_training and descriptor.prepared_opening_goals and trajectory.completed:
            from training.prepared_opening import prepared_opening_choice_records

            prepared_choices = json.dumps(
                prepared_opening_choice_records(
                    descriptor.prepared_opening_goals, trajectory.decisions
                ),
                separators=(",", ":"),
            )
        row = {
            "game#": game_number,
            "batch#": self.report_batch_number,
            "run": run,
            "scenario": scenario or None,
            "map": descriptor.map_num,
            "player_count": descriptor.player_count,
            "starting_score_by_seat": json.dumps(descriptor.starting_scores_by_seat),
            "starting_development_by_seat": json.dumps(descriptor.starting_development_by_seat),
            "mission_cards_enabled": descriptor.mission_cards_enabled,
            "emperors_favour_enabled": descriptor.emperors_favour_enabled,
            "emperors_favour_tiles": (
                json.dumps(descriptor.emperors_favour_tiles)
                if descriptor.emperors_favour_tiles
                else None
            ),
            "bonus_marker_supply_mode": descriptor.bonus_marker_supply_mode,
            "bonus_marker_draw_supply": (
                json.dumps(descriptor.bonus_marker_draw_supply)
                if descriptor.bonus_marker_draw_supply
                else None
            ),
            "starting_bonus_marker_routes": (
                json.dumps(descriptor.starting_bonus_marker_routes)
                if descriptor.starting_bonus_marker_routes
                else None
            ),
            "state_seed": descriptor.seed,
            "action_seed": descriptor.action_seed if action_seed is None else action_seed,
            "winner_player": json.dumps(winner_players),
            "winner_tier": json.dumps(winner_tiers),
            "tier_to_seat_assignments": json.dumps(trajectory.seat_tiers),
            "final_player_scores": json.dumps(trajectory.final_scores),
            "completion_reason": completion_reason,
            "action_count": len(trajectory.action_trace),
            "starting_turn": starting_turn,
            "ending_turn": ending_turn,
            "turn_count": turn_count,
            "total_training_decisions": (
                training_sample_coverage.total_decisions if training_sample_coverage else None
            ),
            "sampled_training_decisions": (
                training_sample_coverage.sampled_decisions if training_sample_coverage else None
            ),
            "upgrade_demonstration_target_decisions": (
                self.trainer.progress.last_upgrade_demonstration_target_decisions
                if is_training and descriptor.upgrade_demonstration_actions
                else None
            ),
            "upgrade_demonstration_compared_samples": (
                self.trainer.progress.last_upgrade_demonstration_samples
                if is_training and descriptor.upgrade_demonstration_actions
                else None
            ),
            "upgrade_demonstration_loss": (
                self.trainer.progress.last_upgrade_demonstration_loss
                if is_training and descriptor.upgrade_demonstration_actions
                else None
            ),
            "upgrade_demonstration_rankings": demonstration_rankings,
            "earned_upgrades_by_seat": (
                json.dumps(trajectory.earned_upgrades_by_seat, separators=(",", ":"))
                if trajectory.completed
                and getattr(trajectory, "earned_upgrades_by_seat", None) is not None
                else None
            ),
            "earned_east_west_awards": (
                sum(trajectory.earned_east_west_awards_by_seat)
                if trajectory.completed
                and getattr(trajectory, "earned_east_west_awards_by_seat", None) is not None
                else None
            ),
            "earned_east_west_awards_by_seat": (
                json.dumps(trajectory.earned_east_west_awards_by_seat, separators=(",", ":"))
                if trajectory.completed
                and getattr(trajectory, "earned_east_west_awards_by_seat", None) is not None
                else None
            ),
            "optional_goal_stats": json.dumps(trajectory.optional_goal_stats, separators=(",", ":"))
            if trajectory.completed and getattr(trajectory, "optional_goal_stats", None) is not None
            else None,
            "earned_prestige_points": sum(trajectory.optional_goal_stats["prestige_points_by_seat"])
            if trajectory.completed and getattr(trajectory, "optional_goal_stats", None) is not None
            else None,
            "earned_action_tiles": sum(
                types.count("+1Action") for types in trajectory.optional_goal_stats["tiles_by_seat"]
            )
            if trajectory.completed and getattr(trajectory, "optional_goal_stats", None) is not None
            else None,
            "mission_points_change": sum(
                trajectory.optional_goal_stats["mission_points_change_by_seat"]
            )
            if trajectory.completed
            and getattr(trajectory, "optional_goal_stats", None) is not None
            and all(
                value is not None
                for value in trajectory.optional_goal_stats["mission_points_change_by_seat"]
            )
            else None,
            "observed_full_player_turns": getattr(trajectory, "observed_full_player_turns", None)
            if trajectory.completed
            else None,
            "longest_claimless_player_turn_streak": getattr(
                trajectory, "longest_claimless_player_turn_streak", None
            )
            if trajectory.completed
            else None,
            "longest_all_move_player_turn_streak": getattr(
                trajectory, "longest_all_move_player_turn_streak", None
            )
            if trajectory.completed
            else None,
            "prepared_opening_choices": prepared_choices,
            "move_action_count": move_action_count,
            "spent_action_count": spent_action_count,
            "pointless_move_workflows": getattr(trajectory, "pointless_move_workflows", 0),
            "avoidable_move_undo_candidates": (
                sum(
                    bool(getattr(decision, "undo_initial_alternative_groups", ()))
                    for decision in trajectory.decisions
                )
                if (
                    is_training
                    and trajectory.completed
                    and self.trainer.config.learn_avoidable_move_undos
                )
                else None
            ),
            "pointless_normal_move_workflows": getattr(
                trajectory, "pointless_normal_move_workflows", 0
            ),
            "pointless_move_any2_workflows": getattr(
                trajectory, "pointless_move_any2_workflows", 0
            ),
            "immediate_one_piece_q_undos": getattr(trajectory, "immediate_one_piece_q_undos", 0),
            "immediate_q_undo_epsilon_pickups": getattr(
                trajectory, "immediate_q_undo_epsilon_pickups", 0
            ),
            "immediate_q_undo_ranked_pickups": getattr(
                trajectory, "immediate_q_undo_ranked_pickups", 0
            ),
            "immediate_q_undo_q1_pickups": getattr(trajectory, "immediate_q_undo_q1_pickups", 0),
            "immediate_q1_restores": getattr(trajectory, "immediate_q1_restores", 0),
            "immediate_q1_pickup_q1_restores": getattr(
                trajectory, "immediate_q1_pickup_q1_restores", 0
            ),
            "immediate_valuable_q1_pickup_q1_restores": getattr(
                trajectory, "immediate_valuable_q1_pickup_q1_restores", 0
            ),
            "full_multi_piece_q_undos": getattr(trajectory, "full_multi_piece_q_undos", 0),
            "full_multi_piece_q_undo_any_exploration": getattr(
                trajectory, "full_multi_piece_q_undo_any_exploration", 0
            ),
            "full_multi_piece_q_undo_entirely_ranked": getattr(
                trajectory, "full_multi_piece_q_undo_entirely_ranked", 0
            ),
            "normal_move_nominal_capacity_total": getattr(
                trajectory, "normal_move_nominal_capacity_total", 0
            ),
            "normal_move_movable_pieces_available_total": getattr(
                trajectory, "normal_move_movable_pieces_available_total", 0
            ),
            "normal_move_effective_capacity_total": getattr(
                trajectory, "normal_move_effective_capacity_total", 0
            ),
            "normal_move_pieces_moved_total": getattr(
                trajectory, "normal_move_pieces_moved_total", 0
            ),
            "normal_move_unused_capacity_total": getattr(
                trajectory, "normal_move_unused_capacity_total", 0
            ),
            "single_piece_moves": getattr(trajectory, "single_piece_moves", 0),
            "single_piece_moves_with_multiple_available": getattr(
                trajectory, "single_piece_moves_with_multiple_available", 0
            ),
            "single_piece_moves_creating_claimable_route": getattr(
                trajectory, "single_piece_moves_creating_claimable_route", 0
            ),
            "single_piece_move_claim_conversions": getattr(
                trajectory, "single_piece_move_claim_conversions", 0
            ),
            "full_effective_capacity_moves": getattr(
                trajectory, "full_effective_capacity_moves", 0
            ),
            "under_effective_capacity_moves": getattr(
                trajectory, "under_effective_capacity_moves", 0
            ),
            **{
                field: getattr(trajectory, field, 0)
                for field in NORMAL_MOVE_CAPACITY_TELEMETRY_FIELDS
            },
            **{
                field: getattr(trajectory, "pointless_move_attribution", {}).get(field, 0)
                for field in POINTLESS_MOVE_ATTRIBUTION_FIELDS
            },
            "move1_utilization_penalties_applied": getattr(
                trajectory, "move1_utilization_penalties_applied", 0
            ),
            "move1_penalties_on_placement": getattr(trajectory, "move1_penalties_on_placement", 0),
            "move1_penalties_on_single_available_initiation": getattr(
                trajectory, "move1_penalties_on_single_available_initiation", 0
            ),
            "move_claim_reward_awarded": getattr(trajectory, "move_claim_reward_awarded", 0),
            "move_claim_reward_blocked_already_claimable": getattr(
                trajectory, "move_claim_reward_blocked_already_claimable", 0
            ),
            "consecutive_move1_pairs": getattr(trajectory, "consecutive_move1_pairs", 0),
            "consecutive_move1_pairs_with_multiple_available": getattr(
                trajectory, "consecutive_move1_pairs_with_multiple_available", 0
            ),
            "consecutive_move1_pairs_move2_capacity": getattr(
                trajectory, "consecutive_move1_pairs_move2_capacity", 0
            ),
            "consecutive_move1_pairs_move3_capacity": getattr(
                trajectory, "consecutive_move1_pairs_move3_capacity", 0
            ),
            "consecutive_move1_pairs_move4_capacity": getattr(
                trajectory, "consecutive_move1_pairs_move4_capacity", 0
            ),
            "consecutive_move1_pairs_move5_capacity": getattr(
                trajectory, "consecutive_move1_pairs_move5_capacity", 0
            ),
            "avoidable_extra_move_actions": getattr(trajectory, "avoidable_extra_move_actions", 0),
            "move1_scaffold_mask_states": getattr(trajectory, "move1_scaffold_mask_states", 0),
            "move1_scaffold_masked_placement_semantic_actions": getattr(
                trajectory,
                "move1_scaffold_masked_placement_semantic_actions",
                0,
            ),
            "move1_scaffold_legal_pickup_semantic_actions": getattr(
                trajectory,
                "move1_scaffold_legal_pickup_semantic_actions",
                0,
            ),
            "move1_scaffold_unmasked_q1_pickups": getattr(
                trajectory, "move1_scaffold_unmasked_q1_pickups", 0
            ),
            "move1_scaffold_unmasked_q1_placements": getattr(
                trajectory, "move1_scaffold_unmasked_q1_placements", 0
            ),
            "move1_scaffold_unmasked_q1_pickup_fraction": getattr(
                trajectory, "move1_scaffold_unmasked_q1_pickup_fraction", None
            ),
            "move1_scaffold_unmasked_q1_placement_fraction": getattr(
                trajectory, "move1_scaffold_unmasked_q1_placement_fraction", None
            ),
            "move1_scaffold_all_pickups_above_all_placements_fraction": getattr(
                trajectory,
                "move1_scaffold_all_pickups_above_all_placements_fraction",
                None,
            ),
            "move1_scaffold_margin_satisfied_pair_fraction": getattr(
                trajectory,
                "move1_scaffold_margin_satisfied_pair_fraction",
                None,
            ),
            "move1_scaffold_family_ranking_loss": getattr(
                trajectory, "move1_scaffold_family_ranking_loss", None
            ),
            "move1_scaffold_best_pickup_minus_best_placement_mean": getattr(
                trajectory,
                "move1_scaffold_best_pickup_minus_best_placement_mean",
                None,
            ),
            "move1_scaffold_best_pickup_minus_best_placement_median": getattr(
                trajectory,
                "move1_scaffold_best_pickup_minus_best_placement_median",
                None,
            ),
            "move1_scaffold_best_pickup_minus_best_placement_p10": getattr(
                trajectory,
                "move1_scaffold_best_pickup_minus_best_placement_p10",
                None,
            ),
            "move1_scaffold_best_pickup_minus_best_placement_p90": getattr(
                trajectory,
                "move1_scaffold_best_pickup_minus_best_placement_p90",
                None,
            ),
            "move1_scaffold_unmasked_top_k_pickup_fraction": getattr(
                trajectory,
                "move1_scaffold_unmasked_top_k_pickup_fraction",
                None,
            ),
            "move1_scaffold_unmasked_top_k_has_pickup_fraction": getattr(
                trajectory,
                "move1_scaffold_unmasked_top_k_has_pickup_fraction",
                None,
            ),
            "repeated_move_penalties": getattr(trajectory, "repeated_move_penalties", 0),
            "all_move_turn_penalties": getattr(trajectory, "all_move_turn_penalties", 0),
            "moves_creating_claimable_route": moves_creating_claimable_route,
            "move_claim_conversions": move_claim_conversions,
            "shadow_filter_selected_count": getattr(trajectory, "shadow_filter_selected_count", 0),
            "shadow_filter_epsilon_selected_count": getattr(
                trajectory, "shadow_filter_epsilon_selected_count", 0
            ),
            "retry_count": retry_count,
            "latest_loss": latest_loss,
            "q_loss": (
                self.trainer.progress.last_q_loss
                if run_type in {"training", "training_timeout"}
                else latest_loss
            ),
            "policy_loss": (
                self.trainer.progress.last_policy_loss
                if run_type in {"training", "training_timeout"}
                else None
            ),
            "total_loss": (
                self.trainer.progress.last_total_loss
                if run_type in {"training", "training_timeout"}
                else None
            ),
            "policy_q_top1_agreement": getattr(trajectory, "policy_q_top1_agreement", None),
            "policy_top1_q_rank": getattr(trajectory, "policy_top1_q_rank", None),
            "policy_entropy": getattr(trajectory, "policy_entropy", None),
            "policy_top2_mass": getattr(trajectory, "policy_top2_mass", None),
            "policy_top5_mass": getattr(trajectory, "policy_top5_mass", None),
            "policy_top10_mass": getattr(trajectory, "policy_top10_mass", None),
            "policy_trunk_gradient_scale": (
                self.trainer._policy_trunk_gradient_scale()
                if hasattr(self.trainer, "_policy_trunk_gradient_scale")
                else None
            ),
            "evaluation_suite_size": evaluation_suite_size,
            "evaluation_suite_version": evaluation_suite_version,
            "model_layout_version": getattr(
                getattr(self.trainer, "model", None),
                "model_layout_version",
                LEGACY_MODEL_LAYOUT_VERSION,
            ),
            "owner_input_version": getattr(
                getattr(self.trainer, "model", None), "owner_input_version", SCALAR
            ),
            "hidden_width_version": getattr(
                getattr(self.trainer, "model", None), "hidden_width_version", NARROW
            ),
            "post_symmetry_version": getattr(
                getattr(self.trainer, "model", None), "post_symmetry_version", NATIVE_POSTS
            ),
            "action_selection_protocol": ACTION_SELECTION_PROTOCOL,
            "route_planning_enabled": route_planning_enabled,
            "route_planning_protocol": ROUTE_PLANNING_PROTOCOL if route_planning_enabled else "off",
            **{field: getattr(trajectory, field, 0) for field in ROUTE_PLAN_COUNT_FIELDS},
            "route_plan_seconds": _rounded_seconds(getattr(trajectory, "route_plan_seconds", 0.0)),
            "adaptive_goal_mode": adaptive_goal_mode,
            **{field: getattr(trajectory, field, 0) for field in ADAPTIVE_GOAL_COUNT_FIELDS},
            **{field: getattr(trajectory, field, 0) for field in STRATEGIC_COACH_COUNT_FIELDS},
            "adaptive_goal_seconds": _rounded_seconds(
                getattr(trajectory, "adaptive_goal_seconds", 0.0)
            ),
            **{
                field: getattr(self.trainer.progress, field, None)
                if is_training and route_planning_enabled
                else None
                for field in ADAPTIVE_GOAL_PROGRESS_FIELDS
            },
            "reward_attribution_protocol": REWARD_ATTRIBUTION_PROTOCOL,
            "linked_setup_claim_count": getattr(trajectory, "linked_setup_claim_count", 0)
            if is_training
            else None,
            "linked_setup_credit_total": getattr(trajectory, "linked_setup_credit_total", 0.0)
            if is_training
            else None,
            "generation_seconds": _rounded_seconds(generation_seconds),
            "play_seconds": _rounded_seconds(trajectory.play_seconds),
            "learning_seconds": _rounded_seconds(learning_seconds),
        }
        for field_name in MOVE_FAMILY_RANKING_PROGRESS_FIELDS:
            row[field_name] = (
                getattr(self.trainer.progress, f"last_{field_name}") if is_training else None
            )
        for field_name in BASE_Q_TRAINING_PROGRESS_FIELDS:
            row[field_name] = (
                getattr(self.trainer.progress, f"last_{field_name}") if is_training else None
            )
        for field_name in Q_GRADIENT_STREAM_PROGRESS_FIELDS:
            row[field_name] = (
                getattr(self.trainer.progress, f"last_{field_name}") if is_training else None
            )
        for field_name in MOVE_PICKUP_RANKING_CSV_FIELDS:
            row[field_name] = (
                getattr(self.trainer.progress, f"last_{field_name}", None) if is_training else None
            )
        for field_name in POINTLESS_FINAL_PLACEMENT_PROGRESS_FIELDS:
            row[field_name] = (
                getattr(self.trainer.progress, f"last_{field_name}") if is_training else None
            )
        if self.trainer.config.detailed_profiling:
            row.update(
                {
                    field: _rounded_seconds(getattr(trajectory, field))
                    for field in DETAILED_PROFILING_FIELDS
                }
            )
        return row

    def _append_csv(self, rows):
        if self._start_new_results_csv:
            require_isolated_outputs((self.csv_path,), backup_root=self.backup_directory)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        fields = csv_fields(detailed_profiling=self.trainer.config.detailed_profiling)
        replacement = None
        if not self._start_new_results_csv and self.csv_path.is_file():
            with self.csv_path.open(newline="", encoding="utf-8-sig") as source:
                reader = csv.DictReader(source)
                existing_fields = tuple(reader.fieldnames or ())
                if any(field in existing_fields for field in DETAILED_PROFILING_FIELDS):
                    fields = csv_fields(detailed_profiling=True)
                if existing_fields != fields:
                    with tempfile.NamedTemporaryFile(
                        "w",
                        dir=self.csv_path.parent,
                        delete=False,
                        newline="",
                        encoding="utf-8",
                    ) as output:
                        replacement = Path(output.name)
                        writer = csv.DictWriter(output, fieldnames=fields)
                        writer.writeheader()
                        for existing in reader:
                            interpreted = interpret_results_row(existing)
                            migrated = {field: existing.get(field, "") for field in fields}
                            migrated["model_layout_version"] = (
                                existing.get("model_layout_version") or LEGACY_MODEL_LAYOUT_VERSION
                            )
                            migrated["owner_input_version"] = (
                                existing.get("owner_input_version") or SCALAR
                            )
                            migrated["hidden_width_version"] = (
                                existing.get("hidden_width_version") or NARROW
                            )
                            migrated["post_symmetry_version"] = (
                                existing.get("post_symmetry_version") or NATIVE_POSTS
                            )
                            migrated["action_selection_protocol"] = (
                                existing.get("action_selection_protocol") or "legacy"
                            )
                            migrated["reward_attribution_protocol"] = (
                                existing.get("reward_attribution_protocol")
                                or LEGACY_REWARD_ATTRIBUTION_PROTOCOL
                            )
                            migrated["run"] = interpreted.run
                            migrated["scenario"] = interpreted.scenario
                            migrated["total_training_decisions"] = (
                                interpreted.total_training_decisions
                            )
                            migrated["sampled_training_decisions"] = (
                                interpreted.sampled_training_decisions
                            )
                            migrated["completion_reason"] = interpreted.completion_reason
                            writer.writerow(migrated)
            if replacement is not None:
                replacement.replace(self.csv_path)
        write_header = self._start_new_results_csv or not self.csv_path.exists()
        mode = "x" if self._start_new_results_csv else "a"
        with self.csv_path.open(mode, newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
        self._start_new_results_csv = False
        return write_header or replacement is not None

    def _shadow_filter_rows(self, trajectory, descriptor, stage, retry_count, game_number):
        records = getattr(trajectory, "shadow_filter_records", ())
        if not records:
            return []
        scenario_label = descriptor.scenario or stage.name
        maturity = _maturity_from_stage_name(scenario_label.partition("+")[0])
        exploration = getattr(trajectory, "training_exploration_mode", NORMAL_EXPLORATION_MODE)
        run = f"training_{maturity}"
        if exploration == ZERO_EPSILON_EXPLORATION_MODE:
            run += "_zero_epsilon"
        scenario = _scenario_from_legacy_row(
            {"curriculum_stage": scenario_label, "training_stage": maturity}
        )
        completion_reason = getattr(trajectory, "completion_reason", "normal")
        return [
            {
                "game#": game_number,
                "batch#": self.report_batch_number,
                "run": run,
                "game_maturity": maturity,
                "scenario": scenario or None,
                "map": descriptor.map_num,
                "player_count": descriptor.player_count,
                "state_seed": descriptor.seed,
                "action_seed": descriptor.action_seed,
                "retry_count": retry_count,
                "completion_reason": completion_reason,
                "decision_number": record.decision_index + 1,
                "action_index": record.action_index,
                "action_type": record.action_type,
                "semantic_action_indices": json.dumps(record.semantic_action_indices),
                "semantic_q_rank": record.semantic_q_rank,
                "q_value": record.q_value,
                "q_gap_from_best": record.q_gap_from_best,
                "semantic_policy_rank": record.semantic_policy_rank,
                "policy_probability": record.policy_probability,
                "policy_rejection_threshold": SHADOW_FILTER_POLICY_TOP_K,
                "q_rejection_threshold": SHADOW_FILTER_Q_TOP_K,
                "would_filter": True,
                "immediate_reward": record.immediate_reward,
                "local_training_target": record.local_training_target,
                "local_training_adjustment": record.local_training_adjustment,
                "reward_to_go": record.reward_to_go,
                "final_training_target": record.final_training_target,
                "receives_terminal_credit": record.receives_terminal_credit,
                "terminal_credit_value": record.terminal_credit_value,
                "acting_player": record.acting_player_index + 1,
                "acting_player_final_score": record.acting_player_final_score,
                "acting_player_won": record.acting_player_won,
                "policy_tier": record.policy_tier,
                "used_epsilon": record.used_epsilon,
            }
            for record in records
        ]

    def _append_shadow_filter_csv(self, rows):
        if not rows:
            return
        self.shadow_filter_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.shadow_filter_csv_path.exists()
        with self.shadow_filter_csv_path.open("a", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=SHADOW_FILTER_CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    def _record_completed_training_game(self):
        self.game_number += 1
        self.report_game_number += 1

    def _collect_training(self, stage, directory, *, total_games=None):
        descriptors = []
        pending_rows = []
        pending_shadow_filter_rows = []
        pending_game_numbers = []
        rows = []
        pointless_move_audit_trajectories = []
        unfinished = 0

        def save_completed_group():
            if not pending_game_numbers:
                return
            starting_new_results = self._start_new_results_csv
            bind_partial_results = self._supports_verified_partial_restart
            if starting_new_results or bind_partial_results:
                # Claim a new log or bind the exact partial results before saving its checkpoint.
                self._append_csv(pending_rows)
            self.trainer.save_checkpoint(
                self.checkpoint_path,
                [descriptor.path for descriptor in descriptors],
                curriculum_state=self._curriculum_state(batch_complete=False),
            )
            self.trainer.model.save_model(self.playable_model_path)
            if not starting_new_results and not bind_partial_results:
                self._append_csv(pending_rows)
            self._append_shadow_filter_csv(pending_shadow_filter_rows)
            backup = self._create_rolling_backup()
            if backup is not None:
                self._report(f"Saved rolling backup {backup.name}")
            self._report(f"Saved training games {_format_game_numbers(pending_game_numbers)}")
            pending_rows.clear()
            pending_shadow_filter_rows.clear()
            pending_game_numbers.clear()

        if total_games is None:
            total_games = self.config.training_games_per_batch
        game_number_width = len(str(total_games))
        for game_index in range(total_games):
            game_number_label = f"{game_index + 1:>{game_number_width}}/{total_games}"
            retry_reason = None
            training_exploration_mode = None
            training_exploration_maturity = None
            attempts = []
            attempt_count = self._training_attempt_count()
            attempt_group_size = self.config.retry_limit + 1

            def record_failure(retry_count, setup_seed, descriptor, reason):
                attempted = descriptor if descriptor is not None else self._latest_descriptor
                actual_setup_seed = None
                if descriptor is not None and descriptor.metadata_path is not None:
                    actual_setup_seed = json.loads(
                        descriptor.metadata_path.read_text(encoding="utf-8")
                    ).get("attempt_seed")
                attempts.append(
                    {
                        "retry_count": retry_count,
                        "setup_seed": setup_seed,
                        "state_seed": descriptor.seed if descriptor is not None else None,
                        "actual_setup_seed": actual_setup_seed,
                        "action_seed": descriptor.action_seed if descriptor is not None else None,
                        "scenario": attempted.scenario if attempted is not None else None,
                        "map": attempted.map_num if attempted is not None else None,
                        "player_count": attempted.player_count if attempted is not None else None,
                        "reason": reason,
                    }
                )
                if (retry_count + 1) % attempt_group_size == 0 or retry_count + 1 == attempt_count:
                    will_retry = retry_count + 1 < attempt_count
                    # A difficult slot must not keep preceding valid updates unsaved.
                    save_completed_group()
                    try:
                        self._record_training_retry_group(
                            game_index + 1, attempts, will_retry=will_retry
                        )
                    except OSError as log_error:
                        self._report(
                            f"Could not save exhausted training attempts: {log_error}; "
                            f"{json.dumps(attempts, separators=(',', ':'))}"
                        )
                    attempts.clear()
                    if will_retry:
                        self._report(
                            f"Training {game_number_label} exhausted an attempt group; "
                            "trying a different board seed without counting an unfinished game"
                        )

            for retry_count in range(attempt_count):
                pause_training()
                retry = (
                    ""
                    if retry_count == 0
                    else f" (retry {retry_count}: {retry_reason or 'unknown'})"
                )
                seed = self.config.seed + self.game_number * 10_007 + retry_count
                setup_seed = self._training_attempt_setup_seed(seed, retry_count)
                generation_started = perf_counter()
                generation_paused = paused_seconds()
                self._latest_descriptor = None
                try:
                    if retry_count < attempt_group_size:
                        descriptor = self._generate_state(stage, seed, directory)
                    else:
                        descriptor = self._generate_recovery_state(
                            stage, seed, directory, retry_count
                        )
                except TrainingSetupIntegrityError:
                    raise
                except StateGenerationError as error:
                    unfinished += 1
                    retry_reason = f"generation constraints: {error}"
                    self._report(f"Training Setup {game_number_label}{retry}: {retry_reason}")
                    record_failure(retry_count, setup_seed, None, retry_reason)
                    continue
                generation_seconds = (
                    perf_counter() - generation_started - (paused_seconds() - generation_paused)
                )
                maturity = (descriptor.scenario or stage.name).partition("+")[0]
                exploration_maturity = _maturity_from_stage_name(maturity)
                staged_game_label = f"{exploration_maturity.title():<5} {game_number_label}"
                self._report(f"Training {staged_game_label}{retry}...")
                if training_exploration_maturity != exploration_maturity:
                    training_exploration_maturity = exploration_maturity
                    training_exploration_mode = self._training_exploration_mode(
                        exploration_maturity,
                        self.game_number,
                    )
                self.trainer.rng.seed(descriptor.action_seed)
                self.trainer.config = replace(
                    self.trainer.config,
                    max_actions=self._training_action_limit(stage, descriptor),
                )
                try:
                    trajectory = self.trainer.collect_game(
                        descriptor.path,
                        failure_callback=self._failure_callback(
                            stage, descriptor, retry_count, "training"
                        ),
                        zero_epsilon=(training_exploration_mode == ZERO_EPSILON_EXPLORATION_MODE),
                        restrict_fresh_opening=(
                            descriptor.scenario == "fresh"
                            or (
                                (descriptor.scenario or "").startswith("fresh+prepared_opening_")
                                and (descriptor.scenario or "").endswith("_fallback")
                            )
                            or bool(
                                descriptor.upgrade_demonstration_actions
                                and (descriptor.scenario or "").startswith("fresh+upgrade_demo_")
                            )
                        ),
                        **(
                            {
                                "upgrade_demonstration_actions": descriptor.upgrade_demonstration_actions,
                                "upgrade_demonstration_goal": descriptor.upgrade_demonstration_goal,
                                "upgrade_demonstration_secondary": descriptor.upgrade_demonstration_secondary,
                            }
                            if descriptor.upgrade_demonstration_actions
                            else {}
                        ),
                        **(
                            {
                                "prepared_opening_goals": descriptor.prepared_opening_goals,
                                "prepared_opening_force": descriptor.prepared_opening_force,
                            }
                            if descriptor.prepared_opening_goals
                            else {}
                        ),
                        **(
                            {"opening_upgrade_bonus": self.config.opening_upgrade_bonus}
                            if self.config.opening_upgrade_bonus and descriptor.scenario == "fresh"
                            else {}
                        ),
                    )
                except IncompleteGameError as error:
                    unfinished += 1
                    reason = (
                        "action_limit"
                        if isinstance(error, ActionLimitExceeded)
                        else "no_legal_interaction"
                    )
                    retry_reason = (
                        f"{reason}: {error}" if reason == "no_legal_interaction" else reason
                    )
                    record_failure(retry_count, setup_seed, descriptor, retry_reason)
                    continue
                result = trajectory.completion_reason
                if not trajectory.completed:
                    unfinished += 1
                    retry_reason = result
                    self._report(
                        f"Discarded unfinished training {staged_game_label}: "
                        f"{result}, {len(trajectory.action_trace)} interactions; not used for training"
                    )
                    record_failure(retry_count, setup_seed, descriptor, retry_reason)
                    continue
                if self.trainer.config.pointless_move_attribution_audit_enabled:
                    pointless_move_audit_trajectories.append(
                        (
                            maturity,
                            SimpleNamespace(
                                move_action_count=getattr(trajectory, "move_action_count", 0),
                                pointless_normal_move_workflows=getattr(
                                    trajectory, "pointless_normal_move_workflows", 0
                                ),
                                pointless_move_attribution=getattr(
                                    trajectory, "pointless_move_attribution", {}
                                ),
                            ),
                        )
                    )
                descriptors.append(descriptor)
                pause_training()
                learning_started = perf_counter()
                learning_paused = paused_seconds()
                game_loss = self.trainer.update_model(
                    (trajectory,), curriculum_maturities=(maturity,)
                )
                learning_seconds = (
                    perf_counter() - learning_started - (paused_seconds() - learning_paused)
                )
                pending_shadow_filter_rows.extend(
                    self._shadow_filter_rows(
                        trajectory,
                        descriptor,
                        stage,
                        retry_count,
                        self.report_game_number + 1,
                    )
                )
                sample_coverage = getattr(self.trainer, "last_training_sample_coverage", ())
                training_sample_coverage = sample_coverage[0] if sample_coverage else None
                loss = f"; loss {game_loss:.2f}" if game_loss is not None else ""
                slow_timings = (
                    _play_timing_breakdown(trajectory)
                    if self.trainer.config.detailed_profiling
                    else ""
                )
                timing = f" ({slow_timings})" if slow_timings else ""
                generation = (
                    f"; generate {generation_seconds:.2f}s" if generation_seconds >= 1 else ""
                )
                learning = f"; learn {learning_seconds:.2f}s" if learning_seconds >= 1 else ""
                self._report(
                    f"Training {staged_game_label}: {result}; "
                    + _game_length_summary(
                        trajectory, detailed=self.trainer.config.detailed_profiling
                    )
                    + f"; play {trajectory.play_seconds:.2f}s{loss}{timing}{generation}{learning}"
                    + _route_plan_summary(
                        trajectory, detailed=self.trainer.config.detailed_profiling
                    )
                )
                if self.config.opening_upgrade_bonus and descriptor.scenario == "fresh":
                    events = trajectory.credited_opening_upgrades
                    details = "; ".join(
                        f"seat {event.seat + 1}, round {event.round}, {event.ability} at {event.route}"
                        for event in events
                    )
                    self._report(
                        f"Opening upgrade credit: {len(events)}"
                        + (f" ({details})" if details else "")
                    )
                pending_game_numbers.append(game_index + 1)
                self._record_completed_training_game()
                row = self._trajectory_row(
                    trajectory,
                    descriptor,
                    stage,
                    "training",
                    retry_count,
                    game_loss,
                    self.report_game_number,
                    generation_seconds=generation_seconds,
                    learning_seconds=learning_seconds,
                    training_sample_coverage=training_sample_coverage,
                )
                rows.append(row)
                pending_rows.append(row)
                if (
                    len(pending_game_numbers) == self.config.update_batch_size
                    or self._rolling_backup_due()
                ):
                    save_completed_group()
                break
            else:
                save_completed_group()
                raise CurriculumRunError(
                    f"Training {game_number_label} did not complete after "
                    f"{attempt_count} attempts ({retry_reason}); "
                    "no unfinished game was used for training"
                )
        save_completed_group()
        if self.trainer.config.pointless_move_attribution_audit_enabled:
            for line in _pointless_move_attribution_lines(pointless_move_audit_trajectories):
                self._report(line)
        return rows, descriptors, unfinished

    def _collect_evaluation(self, stage, directory):
        rows = []
        trajectories = []
        incomplete = 0
        progress = deepcopy(self.trainer.progress)
        rng_state = self.trainer.rng.getstate()
        trainer_config = self.trainer.config
        try:
            manifest_path = self.evaluation_suite_directory / "manifest.json"
            manifest = self._active_evaluation_entries()
            if manifest is not None:
                evaluation_set_sizes = {}
                for item in manifest:
                    evaluation_set = item.get("evaluation_set", "mid_late_end")
                    evaluation_set_sizes[evaluation_set] = (
                        evaluation_set_sizes.get(evaluation_set, 0) + 1
                    )
                evaluation_suite_version = max(
                    (int(item.get("suite_version", 1)) for item in manifest), default=1
                )
                evaluation_states = [
                    StateDescriptor(
                        self.evaluation_suite_directory / item["save_file"],
                        self.evaluation_suite_directory / item["metadata_file"],
                        item["map_num"],
                        item["player_count"],
                        item["seed"],
                        item.get("scenario"),
                        (
                            ""
                            if item.get("evaluation_set") == "fresh"
                            else "immediate_finish"
                            if item.get("immediate_finish", False)
                            else "one_round_before"
                        ),
                        item.get("evaluation_set", "mid_late_end"),
                        tuple(item.get("starting_score_by_seat", ())),
                        tuple(item.get("starting_development_by_seat", ())),
                        mission_cards_enabled=item.get("mission_cards"),
                        emperors_favour_enabled=item.get("emperors_favour"),
                        bonus_marker_supply_mode=item.get("bonus_marker_setup")
                        or {False: "default", True: "mixed"}.get(item.get("promo_markers")),
                    )
                    for item in manifest
                ]
            else:
                if not self._reported_generated_evaluation:
                    self._report(
                        f"Warning: no fixed evaluation manifest at {manifest_path}. "
                        "Using generated evaluation boards (suite version 0), not the fixed suite."
                    )
                    self._reported_generated_evaluation = True
                evaluation_states = []
                evaluation_set_sizes = {"mid_late_end": self.config.evaluation_games_per_batch}
                evaluation_suite_version = 0
                total_games = self.config.evaluation_games_per_batch
                for index in range(total_games):
                    pause_training()
                    evaluation_index = (self.batch_number - 1) * total_games + index
                    map_num, player_count = EVALUATION_CONFIGURATIONS[
                        evaluation_index % len(EVALUATION_CONFIGURATIONS)
                    ]
                    evaluation_states.append(
                        self._generate_state(
                            stage,
                            self.config.evaluation_seed + evaluation_index,
                            directory / "evaluation",
                            map_num=map_num,
                            player_count=player_count,
                        )
                    )

            total_games = len(evaluation_states)
            for index, descriptor in enumerate(evaluation_states):
                trajectory = None
                action_seed = descriptor.action_seed
                failure_reason = None
                evaluation_retry_limit = min(self.config.retry_limit, EVALUATION_RETRY_LIMIT)
                for retry_count in range(evaluation_retry_limit + 1):
                    pause_training()
                    retry = "" if retry_count == 0 else f" (retry {retry_count})"
                    self._report(f"Evaluation game {index + 1}/{total_games}{retry}...")
                    action_seed = descriptor.action_seed + retry_count
                    self.trainer.rng.seed(action_seed)
                    self.trainer.config = replace(
                        self.trainer.config,
                        max_actions=self._evaluation_action_limit(stage, descriptor),
                    )
                    try:
                        candidate = self.trainer.collect_game(
                            descriptor.path,
                            failure_callback=self._failure_callback(
                                stage, descriptor, retry_count, "evaluation"
                            ),
                            evaluation=True,
                            evaluation_tier_rotation=self.batch_number - 1,
                            capture_action_limit=descriptor.evaluation_set == "fresh",
                        )
                    except ActionLimitExceeded:
                        failure_reason = "action_limit"
                        incomplete += 1
                        self._report(
                            f"Evaluation game {index + 1}/{total_games}: "
                            "interaction_limit reached; retrying"
                        )
                        continue
                    except IncompleteGameError:
                        failure_reason = "engine_dead_end"
                        incomplete += 1
                        self._report(
                            f"Evaluation game {index + 1}/{total_games}: engine_dead_end; retrying"
                        )
                        continue

                    candidate_reason = getattr(candidate, "completion_reason", "normal")
                    if candidate_reason == "action_limit":
                        incomplete += 1
                    if candidate_reason != "no_replacement_route":
                        trajectory = candidate
                        del candidate
                        break
                    del candidate
                    failure_reason = "no_replacement_route"
                    incomplete += 1
                    self._report(
                        f"Evaluation game {index + 1}/{total_games}: no_replacement_route; retrying"
                    )

                if trajectory is None:
                    self._report(
                        f"Evaluation game {index + 1}/{total_games} repeatedly failed "
                        f"with {failure_reason}; keeping the fixed state for the next batch"
                    )
                    continue
                pause_training()
                evaluation_loss = self.trainer.trajectory_loss(trajectory)
                result = getattr(trajectory, "completion_reason", "normal")
                displayed_result = (
                    "interaction_limit reached" if result == "action_limit" else result
                )
                slow_timings = (
                    _play_timing_breakdown(trajectory)
                    if self.trainer.config.detailed_profiling
                    else ""
                )
                timing = f" ({slow_timings})" if slow_timings else ""
                self._report(
                    f"Evaluation game {index + 1}/{total_games}: {displayed_result}; "
                    + _game_length_summary(
                        trajectory, detailed=self.trainer.config.detailed_profiling
                    )
                    + f"; play {trajectory.play_seconds:.2f}s{timing}"
                    + _route_plan_summary(
                        trajectory, detailed=self.trainer.config.detailed_profiling
                    )
                )
                self.game_number += 1
                self.report_game_number += 1
                rows.append(
                    self._trajectory_row(
                        trajectory,
                        descriptor,
                        stage,
                        "evaluation",
                        retry_count,
                        evaluation_loss,
                        self.report_game_number,
                        action_seed=action_seed,
                        evaluation_suite_size=evaluation_set_sizes.get(
                            descriptor.evaluation_set or "mid_late_end", total_games
                        ),
                        evaluation_suite_version=evaluation_suite_version,
                    )
                )
                if self.evaluation_record_directory is not None:
                    try:
                        save_evaluation_record(
                            self.evaluation_record_directory, descriptor.path, trajectory, rows[-1]
                        )
                    except Exception as error:
                        # An optional archive must never invalidate a completed evaluation.
                        self._report(
                            f"WARNING: could not record evaluation game {self.report_game_number}: "
                            f"{error}"
                        )
                # All consumers of decision tensors have finished. Keep the original
                # metrics, trace, outcomes and rule provenance, not the large
                # per-interaction observation and mask buffers across the suite.
                trajectories.append(SimpleNamespace(**{**vars(trajectory), "decisions": ()}))
                del trajectory
        finally:
            self.trainer.progress = progress
            self.trainer.rng.setstate(rng_state)
            self.trainer.config = trainer_config
        return rows, trajectories, incomplete

    def _should_promote(
        self,
        training_rows,
        evaluation_rows,
        trajectories,
        unfinished,
        evaluation_unfinished=0,
    ):
        criteria = self.config.promotion
        if evaluation_unfinished or not evaluation_rows:
            return False
        if self.trainer.progress.invalid_action_attempts:
            return False
        if any(
            row.get("completion_reason") == "no_replacement_route"
            for row in (*training_rows, *evaluation_rows)
        ):
            return False
        attempts = len(training_rows) + unfinished
        if attempts and unfinished / attempts > criteria.maximum_unfinished_rate:
            return False
        if criteria.require_tier_one_advantage:
            games = {}
            wins = {}
            zero = Fraction()
            for trajectory in trajectories:
                for tier in trajectory.seat_tiers:
                    games[tier] = games.get(tier, 0) + 1
                winners = trajectory.winner_indices
                for winner in winners:
                    tier = trajectory.seat_tiers[winner]
                    wins[tier] = wins.get(tier, zero) + Fraction(1, len(winners))
            tier_one_rate = wins.get(1, zero) / games.get(1, 1)
            lower_rates = [
                wins.get(tier, zero) / count for tier, count in games.items() if tier != 1
            ]
            if lower_rates and tier_one_rate <= sum(lower_rates) / len(lower_rates):
                return False
        if self.rolling_losses:
            baseline = sum(self.rolling_losses) / len(self.rolling_losses)
            if self.trainer.progress.last_loss > baseline * (1 + criteria.loss_tolerance):
                return False
        return True

    def run(self):
        self.stopped_after_evaluation = False
        saved = self.trainer.curriculum_state or {}
        if self._start_new_results_csv:
            self._report(
                "Results CSV is missing; starting a new log from "
                + (
                    "verified partial training weights."
                    if saved.get("batch_complete") is False
                    else "the completed checkpoint."
                )
            )
        elif saved.get("batch_complete") is True and "results_sha256" in saved:
            # A prior run may have stopped after writing its complete checkpoint
            # but before publishing the recovery copy.
            self._create_rolling_backup(completed_batch=True)
        elif self.batch_number and "results_sha256" not in saved:
            self._preserve_legacy_backup()
        schedule = current_schedule()
        for run_batch_index in range(self.config.iterations):
            if schedule is not None and not schedule.before_batch():
                self.stopped_after_evaluation = True
                break
            self.run_batch_number = run_batch_index + 1
            stage = self.config.stages[self.stage_index]
            stage_label = self._stage_label(stage)
            self._report(
                f"Starting stage '{stage_label}': "
                f"{self.config.training_games_per_batch} training games and "
                f"{self._evaluation_game_count()} evaluation game(s)"
            )
            self.batch_number += 1
            self.report_batch_number += 1
            run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
            batch_directory = self.temporary_directory / f"batch_{self.batch_number}_{run_id}"
            batch_directory.mkdir(parents=True, exist_ok=False)
            self.trainer.config = replace(
                self.trainer.config,
                max_actions=self._stage_action_limit(stage),
                disable_move_action=False,
            )
            try:
                training_rows, descriptors, unfinished = self._collect_training(
                    stage, batch_directory
                )
                # Ordinary games and their matched partial checkpoint are already
                # durable. The optional teacher does not affect their rows/cursor.
                teacher = getattr(self, "search_teaching_callback", None)
                self.search_teaching_summary = None
                if teacher is not None:
                    pause_training(reserve_seconds=300)
                    self.search_teaching_summary = teacher()
                human_teacher = getattr(self, "human_teaching_callback", None)
                self.human_teaching_summary = None
                if human_teacher is not None:
                    pause_training(reserve_seconds=60)
                    self.human_teaching_summary = human_teacher()
                (
                    evaluation_rows,
                    evaluation_trajectories,
                    evaluation_unfinished,
                ) = self._collect_evaluation(stage, batch_directory)
                if self._should_promote(
                    training_rows,
                    evaluation_rows,
                    evaluation_trajectories,
                    unfinished,
                    evaluation_unfinished,
                ):
                    self.stage_index = min(self.stage_index + 1, len(self.config.stages) - 1)
                latest_loss = self.trainer.progress.last_loss
                if latest_loss is not None:
                    self.rolling_losses.append(latest_loss)
                    self.rolling_losses = self.rolling_losses[
                        -self.config.promotion.rolling_loss_window :
                    ]
                source_paths = [descriptor.path for descriptor in descriptors]
                self._append_csv(evaluation_rows)
                state = self._curriculum_state()
                state["results_sha256"] = _file_sha256(self.csv_path)
                self.trainer.save_checkpoint(
                    self.checkpoint_path,
                    source_paths,
                    curriculum_state=state,
                )
                if any(
                    summary and summary.get("updated")
                    for summary in (self.search_teaching_summary, self.human_teaching_summary)
                ):
                    self.trainer.model.save_model(self.playable_model_path)
                backup = self._create_rolling_backup(completed_batch=True)
                self._report(f"Saved final batch progress and evaluation result ({backup.name})")
                if (
                    self.stop_after_evaluation_callback is not None
                    and self.stop_after_evaluation_callback()
                ):
                    self.stopped_after_evaluation = True
                    self._report(
                        "Scheduled stop requested after evaluation; "
                        "no additional training batch will start"
                    )
            except Exception as error:
                if id(error) not in self._captured_errors and not isinstance(
                    error, ActionLimitExceeded | CurriculumRunError
                ):
                    try:
                        self._save_failure(stage, self._latest_descriptor, 0, "runner", error)
                    except OSError as log_error:
                        self._report(f"Could not save runner failure details: {log_error}")
                raise
            else:
                shutil.rmtree(batch_directory)
            if self.stopped_after_evaluation:
                break
        return self.trainer.curriculum_state
