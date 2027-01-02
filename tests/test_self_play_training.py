from collections import Counter
from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn.functional as functional

from ai.ai_model import HansaNN, HansaNNOutput, device
from ai.observation_encoder import ObservationEncoder
from ai.observation_schema import (
    LEGACY_OBSERVATION_SCHEMA_V2_FINGERPRINT,
    LEGACY_OBSERVATION_SCHEMA_V3_FINGERPRINT,
    LEGACY_OBSERVATION_SCHEMA_V4_FINGERPRINT,
    LEGACY_OBSERVATION_SIZE,
    LEGACY_OBSERVATION_SIZE_V3,
    LEGACY_OBSERVATION_SIZE_V4,
)
from game import action_legality
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import post_contexts_by_slot
from game.action_schema import (
    ACTION_SCHEMA_VERSION,
    ACTION_SPACE_SIZE,
    BONUS_MARKER_SLOT_BY_TYPE,
    city_pair_catalogue,
)
from game.game_info import Game
from game.game_runner import create_headless_game
from game.game_actions import InvalidActionError
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.persistence import load_game
from game.public_seat_facts import public_seat_facts
from game.turn_state import TurnPhase
from map_data.constants import MAX_POSTS
from map_data.map_attributes import BonusMarker
from training.near_term_win import generate_near_term_win
from training.self_play import (
    _office_count_before_claim,
    _predicted_pointless_final_placement_type,
    ActionSelection,
    ALL_MOVE_TURN_LOCAL_TARGET,
    CASE_A_FAMILY_RANK_MARGIN,
    CASE_A_FAMILY_RANK_WEIGHT,
    MOVE_CONTINUATION_FAMILY_RANK_MARGIN,
    POINTLESS_FINAL_PLACEMENT_RANK_MARGIN,
    POINTLESS_FINAL_PLACEMENT_RANK_WEIGHT,
    REPEATED_MOVE_LOCAL_TARGET,
    MOVE1_UTILIZATION_LOCAL_TARGET,
    MOVE_CLAIM_COMBO_REWARD,
    Move1CompletionTelemetry,
    MoveSelectionTelemetry,
    MovementBehaviorMetrics,
    PointlessMoveAttributionAudit,
    POINTLESS_ROUTE_CLAIM_PENALTY,
    POINTLESS_MOVEMENT_LOCAL_TARGET,
    NO_REPLACEMENT_ROUTE_PENALTY,
    PolicyTier,
    SelfPlayTrainer,
    TierRosterConfig,
    TrainingConfig,
    TrainingDecision,
    TrainingRunError,
    TrainingRosterPolicy,
    ZERO_EPSILON_EXPLORATION_MODE,
    _file_sha256,
    _is_normal_move_in_progress,
    action_phase_selection_groups,
    add_movement_workflow_adjustment,
    apply_all_move_turn_target,
    apply_income_efficiency_penalty,
    apply_opponent_route_score_penalty,
    apply_route_completion_reward,
    assign_reward_to_go,
    assign_training_targets,
    calculate_terminal_rewards,
    case_a_family_ranking_loss,
    case_a_move_action_families,
    combined_move_pickup_ranking_loss,
    completed_game_reason,
    consecutive_move_penalty,
    credited_movement_workflows,
    defensive_route_reward,
    reset_defensive_route_rewards,
    finalize_all_move_turn,
    grant_movement_workflow_terminal_credit,
    extra_action_marker_reward,
    income_efficiency_penalty,
    independently_clip_and_combine_q_gradients,
    inverse_sqrt_rank_weights,
    is_immediate_one_piece_q_undo,
    loaded_normal_move_context,
    mark_movement_workflow_target,
    move1_scaffold_action_mask,
    move_claim_eligible_routes,
    move_continuation_action_families,
    move_continuation_family_ranking_loss,
    update_move_route_focus,
    movement_efficiency_penalty,
    move_workflow_exploration_categories,
    normalized_rank_weights,
    pointless_movement_type,
    pointless_final_placement_action_groups,
    pointless_final_placement_lesson_eligible,
    pointless_final_placement_ranking_loss,
    pointless_route_claim_penalty,
    preplacement_move_action_families,
    record_pointless_movement_workflow,
    record_move_capacity_utilization,
    record_move_pickup_route_claimability,
    record_move_claim_reward_outcome,
    resolved_trader_swap_reward,
    trader_swap_reward_destination,
    record_move1_scaffold_readiness,
    record_move_route_creation,
    record_applied_move1_utilization_penalties,
    record_q_undo_workflow,
    set_single_piece_move_utilization_target,
    should_fully_validate,
    single_piece_move_utilization_target,
    training_action_mask,
    training_move_scaffold_action_families,
    update_move_claim_combo,
    update_consecutive_move1_telemetry,
    update_single_piece_move_claim_routes,
    undo_initial_direct_placement_groups,
    undo_initial_preference_loss,
    valuable_completed_route_slots,
)
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from tests.action_helpers import self_play_test_state
from tests.test_britannia_place_two import _occupy


STATE = self_play_test_state()


def training_decision(
    action,
    player,
    rewards,
    immediate,
    turn=1,
    movement_workflow_id=None,
    equivalent_action_indices=(),
    receives_terminal_credit=True,
):
    empty = torch.empty(0)
    return TrainingDecision(
        empty,
        empty,
        action,
        player,
        rewards,
        immediate,
        1,
        0.05,
        2,
        False,
        1,
        1,
        turn,
        movement_workflow_id,
        equivalent_action_indices=equivalent_action_indices,
        receives_terminal_credit=receives_terminal_credit,
    )


class TinyDualHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = torch.nn.Linear(3, 5)
        self.q_head = torch.nn.Linear(5, ACTION_SPACE_SIZE)
        self.policy_head = torch.nn.Linear(5, ACTION_SPACE_SIZE)

    def forward(self, observations):
        features = torch.tanh(self.trunk(observations))
        return HansaNNOutput(
            q_values=self.q_head(features),
            policy_logits=self.policy_head(features.detach()),
        )


def tiny_training_decisions(count):
    legal_mask = torch.zeros(ACTION_SPACE_SIZE, dtype=torch.bool)
    legal_mask[:4] = True
    return tuple(
        replace(
            training_decision(index % 4, 0, (0,), 0),
            observation=torch.tensor(
                (float(index % 7), float((index + 1) % 5), 1.0),
                dtype=torch.float32,
            ),
            legal_action_mask=legal_mask,
            reward_to_go=float((index % 11) - 5),
        )
        for index in range(count)
    )


def depth_ranking_batch(depth_losses, *, requires_grad=False):
    """Build one strict ranking state for each requested (depth, loss) pair."""
    depth_losses = tuple(depth_losses)
    samples = []
    q_rows = []
    for decision, (depth, loss) in zip(tiny_training_decisions(len(depth_losses)), depth_losses):
        if depth == 1:
            decision = replace(
                decision,
                case_a_pickup_action_groups=((0,),),
                case_a_placement_action_groups=((1,),),
            )
        else:
            decision = replace(
                decision,
                move_continuation_pickup_action_groups=((0,),),
                move_continuation_placement_action_groups=((1,),),
                move_continuation_pickup_depth=depth,
            )
        samples.append(decision)
        q_rows.append((0.0, float(loss) - 1.0, 0.0, 0.0))
    return tuple(samples), torch.tensor(q_rows, requires_grad=requires_grad)


def continuation_training_decision(depth, *, target=-500.0):
    """Build one selected-pickup state eligible for continuation ranking."""
    return replace(
        tiny_training_decisions(1)[0],
        reward_to_go=target,
        move_continuation_pickup_action_groups=((0,), (1,)),
        move_continuation_placement_action_groups=((2,), (3,)),
        move_continuation_pickup_depth=depth,
    )


def reference_case_a_family_ranking_losses(q_values, samples, margin=1.0):
    """Calculate the all-pickup/all-placement objective one state at a time."""
    losses = []
    violating_counts = []
    for row, sample in enumerate(samples):
        if not sample.case_a_pickup_action_groups or not sample.case_a_placement_action_groups:
            continue

        def semantic_scores(groups):
            return torch.stack(
                tuple(
                    q_values[row, torch.as_tensor(group, dtype=torch.long)].mean()
                    for group in groups
                )
            )

        pickups = semantic_scores(sample.case_a_pickup_action_groups)
        placements = semantic_scores(sample.case_a_placement_action_groups)
        violations = functional.relu(placements[:, None] - pickups[None, :] + margin)
        losses.append(violations.max())
        violating_counts.append((violations > 0).sum())
    return torch.stack(losses), torch.stack(violating_counts)


def reference_move_continuation_family_ranking_losses(q_values, samples, margin=1.0):
    """Calculate the best-pickup continuation boundary one state at a time."""
    losses = []
    for row, sample in enumerate(samples):
        if (
            not sample.move_continuation_pickup_action_groups
            or not sample.move_continuation_placement_action_groups
        ):
            continue

        def semantic_scores(groups):
            return torch.stack(
                tuple(
                    q_values[row, torch.as_tensor(group, dtype=torch.long)].mean()
                    for group in groups
                )
            )

        best_pickup = semantic_scores(sample.move_continuation_pickup_action_groups).max()
        best_placement = semantic_scores(sample.move_continuation_placement_action_groups).max()
        losses.append(functional.relu(best_placement - best_pickup + margin))
    return torch.stack(losses)


class SelfPlayTrainingTests(unittest.TestCase):
    def test_extra_action_marker_reward_only_tracks_actual_grants(self):
        for marker_type, grant, expected in (("3Actions", 3, 50.0), ("4Actions", 4, 75.0)):
            for phase in (
                TurnPhase.ACTIONS,
                TurnPhase.TURN_COMPLETE,
                TurnPhase.REPLACE_BONUS_MARKERS,
            ):
                with self.subTest(marker=marker_type, phase=phase):
                    game = create_headless_game(1, 3, seed=124)
                    player = game.current_player
                    marker = BonusMarker(marker_type, owner=player)
                    player.bonus_markers.append(marker)
                    game.selected_map.bonus_marker_pool.remove(marker_type)
                    if phase is not TurnPhase.ACTIONS:
                        player.forfeit_remaining_actions()
                    if phase is TurnPhase.REPLACE_BONUS_MARKERS:
                        game.pending_bonus_markers.append(game.selected_map.bonus_marker_pool.pop())
                        game.replace_bonus_marker = 1
                    action = BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[marker_type])
                    self.assertIs(game.turn_phase, phase)
                    before = player.actions_granted_this_turn
                    self.assertEqual(extra_action_marker_reward(action, phase, 0), 0.0)
                    game.apply_structured_action(action)
                    self.assertIn(marker, player.used_bonus_markers)
                    self.assertNotIn(marker, player.bonus_markers)
                    self.assertEqual(player.actions_granted_this_turn - before, grant)
                    self.assertEqual(
                        extra_action_marker_reward(
                            action, phase, player.actions_granted_this_turn - before
                        ),
                        expected,
                    )
                    self.assertEqual(player.paid_actions_spent_this_turn, 0)
                    self.assertEqual(extra_action_marker_reward(action, phase, grant - 1), 0.0)

            action = BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[marker_type])
            # Payment can share the same ID; exchanged markers are only acquired here.
            for phase in (TurnPhase.BUY_TILE_PAYMENT, TurnPhase.BONUS_MARKER_CHOICE):
                self.assertEqual(extra_action_marker_reward(action, phase, grant), 0.0)
            self.assertEqual(
                extra_action_marker_reward(RouteInteraction(0, 3), TurnPhase.ACTIONS, grant), 0.0
            )

    def _action_marker_finish_fixture(self, *, grant_types=("3Actions", "4Actions"), tile=False):
        game = create_headless_game(1, 3, seed=124, use_emperors_favour=tile)
        game.set_interactive_errors(False)
        player = game.current_player
        player.score = 19
        route = game.selected_map.routes[2]
        office = route.cities[1].offices[0]
        office.controller = player
        office.owner_piece_shape = office.shape
        office.color = player.color
        player.personal_supply_squares -= 1
        for post in route.posts:
            post.claim(player, "square")
            player.personal_supply_squares -= 1
        for kind in grant_types:
            game.selected_map.bonus_marker_pool.remove(kind)
            player.bonus_markers.append(BonusMarker(kind, owner=player))
        if tile:
            if "+1Action" in game.tile_pool:
                game.tile_pool.remove("+1Action")
            else:
                game.tile_pool.pop()
            player.tiles.append("+1Action")
            game.OneActionOwner = player
            player.start_turn(extra_actions=1)
        validate_game(game)
        return game

    def test_extra_action_marker_reward_requires_real_paid_use(self):
        cases = (
            ((595, 596, 258), (0.0, 0.0)),
            ((595, 0, 1, 258), (50.0 / 3,)),
            ((595, 0, 1, 576, 3, 258), (50.0,)),
            ((596, 0, 1, 576, 3, 4, 258), (75.0,)),
            ((595, 596, 0, 1, 576, 3, 4, 258), (50.0, 75.0 / 4)),
        )
        for script, expected in cases:
            with self.subTest(script=script):
                game = self._action_marker_finish_fixture()
                trajectory = self._collect_scripted_reward_trace(
                    game, script, completed=True, evaluation=False
                )
                receipts = [d for d in trajectory.decisions if d.action_index in (595, 596)]
                self.assertEqual(len(receipts), len(expected))
                for decision, reward in zip(receipts, expected, strict=True):
                    self.assertAlmostEqual(decision.immediate_reward, reward)
                    self.assertAlmostEqual(decision.player_reward_deltas[0], reward)
                    self.assertEqual(decision.receives_terminal_credit, bool(reward))
                    self.assertAlmostEqual(
                        decision.reward_to_go,
                        reward + trajectory.terminal_rewards[0] if reward else 0,
                    )
                self.assertEqual(trajectory.final_scores[0], 26)

    def test_extra_action_marker_consumption_counts_upgrade_grant_only_after_paid_upgrade(self):
        game = self._action_marker_finish_fixture(grant_types=("3Actions",))
        player = game.current_player
        for post in game.selected_map.routes[31].posts:
            post.claim(player, "square")
            player.general_stock_squares -= 1
        validate_game(game)
        # Two original paid placements, one marker-funded Actions upgrade,
        # then the newly unlocked ordinary action claims and ends the game.
        trajectory = self._collect_scripted_reward_trace(
            game, (595, 0, 1, 500, 258), completed=True, evaluation=False
        )
        self.assertEqual(trajectory.spent_action_count, 4)
        self.assertAlmostEqual(trajectory.decisions[0].immediate_reward, 50.0 / 3)
        # The leader has 19 VP; the first Actions advance still gets the
        # released piece and its one-twentieth future-use value.
        self.assertAlmostEqual(trajectory.decisions[3].immediate_reward, 50 + 25 + 1050 / 20)

    def test_extra_action_marker_tile_is_original_capacity_not_marker_use(self):
        game = self._action_marker_finish_fixture(grant_types=("3Actions",), tile=True)
        trajectory = self._collect_scripted_reward_trace(
            game, (595, 0, 1, 258), completed=True, evaluation=False
        )
        self.assertEqual(trajectory.spent_action_count, 3)
        self.assertEqual(trajectory.decisions[0].immediate_reward, 0)
        self.assertFalse(trajectory.decisions[0].receives_terminal_credit)

    def test_extra_action_marker_before_replacement_can_pay_for_real_extra_claim(self):
        game = self._action_marker_finish_fixture(grant_types=("3Actions",))
        player = game.current_player
        for post in game.selected_map.routes[23].posts:
            post.claim(player, "square")
            player.general_stock_squares -= 1
        validate_game(game)
        trajectory = self._collect_scripted_reward_trace(
            game, (279, 0, 595, 258), completed=True, evaluation=False
        )
        self.assertEqual(trajectory.spent_action_count, 3)
        self.assertAlmostEqual(trajectory.decisions[2].immediate_reward, 50.0 / 3)
        self.assertTrue(trajectory.decisions[2].receives_terminal_credit)

    def test_extra_action_marker_loaded_turn_does_not_invent_previous_activation(self):
        game = self._action_marker_finish_fixture()
        game.apply_ai_action(595)
        validate_game(game)
        # The preloaded +3 is existing capacity. Fresh +4 was unnecessary.
        trajectory = self._collect_scripted_reward_trace(
            game, (596, 0, 1, 258), completed=True, evaluation=False
        )
        self.assertEqual(trajectory.decisions[0].immediate_reward, 0)
        self.assertFalse(trajectory.decisions[0].receives_terminal_credit)

    def test_extra_action_marker_displacement_consumes_one_paid_action_not_response_clicks(self):
        game = self._action_marker_finish_fixture(grant_types=("3Actions",))
        defender = game.players[1]
        post_contexts_by_slot(game)[2][2].claim(defender, "square")
        defender.general_stock_squares -= 1
        validate_game(game)
        # Original Income+Place, one paid displacement with two response
        # clicks, and one paid winning claim. Only two marker actions used.
        trajectory = self._collect_scripted_reward_trace(
            game, (595, 576, 0, 2, 3, 4, 258), completed=True, evaluation=False
        )
        self.assertEqual(trajectory.spent_action_count, 4)
        self.assertAlmostEqual(trajectory.decisions[0].immediate_reward, 100.0 / 3)
        self.assertEqual([d.acting_player_index for d in trajectory.decisions[4:6]], [1, 1])

    def test_action_marker_and_defensive_displacement_credits_stay_separate(self):
        game = self._action_marker_finish_fixture(grant_types=("3Actions",))
        defender = game.players[1]
        contexts = post_contexts_by_slot(game)
        for slot in (0, 1, 2):
            contexts[slot][2].claim(defender, "square")
            defender.general_stock_squares -= 1
        validate_game(game)
        # Two ordinary paid actions, a marker-funded defensive displacement,
        # two defender response clicks, and a marker-funded winning claim.
        result = self._collect_scripted_reward_trace(
            game, (595, 576, 20, 0, 3, 4, 258), completed=True, evaluation=False
        )
        self.assertEqual(result.spent_action_count, 4)
        self.assertEqual(result.terminal_rewards, (2550, 0, 0))
        self.assertEqual([d.acting_player_index for d in result.decisions], [0, 0, 0, 0, 1, 1, 0])
        self.assertAlmostEqual(result.decisions[0].immediate_reward, 100 / 3)
        self.assertEqual([d.immediate_reward for d in result.decisions[1:]], [0, 0, 25, 0, 0, 150])
        self.assertEqual([d.reward_to_go for d in result.decisions[4:6]], [0, 0])

    def test_trader_swap_reward_only_for_higher_privilege_merchant_slot(self):
        for city_name, printed, controller_side, piece_shape, expected in (
            ("Groningen", ("square", "circle"), 0, "square", 75.0),
            ("Groningen", ("square", "circle"), 0, None, 75.0),
            ("Groningen", ("square", "circle"), 0, "circle", 0.0),
            ("Groningen", ("square", "circle"), 1, "circle", 0.0),
            ("Arnheim", ("square", "circle"), 0, "square", 0.0),
            ("Emden", ("circle", "square"), 0, "circle", 0.0),
        ):
            with self.subTest(city=city_name, side=controller_side, piece=piece_shape):
                game = create_headless_game(1, 3, seed=124)
                actor, rival = game.players[:2]
                city = next(city for city in game.selected_map.cities if city.name == city_name)
                index = next(
                    i
                    for i in range(len(city.offices) - 1)
                    if (city.offices[i].shape, city.offices[i + 1].shape) == printed
                )
                left, right = city.offices[index : index + 2]
                source = (left, right)[controller_side]
                opponent = (right, left)[controller_side]
                for slot, owner, actual in (
                    (source, actor, piece_shape),
                    (opponent, rival, opponent.shape),
                ):
                    stock = "circles" if (actual or slot.shape) == "circle" else "squares"
                    field = next(
                        name
                        for name in (f"general_stock_{stock}", f"personal_supply_{stock}")
                        if getattr(owner, name)
                    )
                    setattr(owner, field, getattr(owner, field) - 1)
                    slot.controller = owner
                    slot.owner_piece_shape = actual
                    slot.color = owner.color
                actor.bonus_markers.append(BonusMarker("SwapOffice", owner=actor))
                game.selected_map.bonus_marker_pool.remove("SwapOffice")
                marker = BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"])
                choice = CityInteraction(
                    city_pair_catalogue(game.selected_map.cities).index((city, (index, index + 1)))
                )
                self.assertIsNone(trader_swap_reward_destination(game, marker, actor))
                self.assertIsNone(trader_swap_reward_destination(game, choice, actor))
                game.apply_structured_action(marker)
                self.assertIn(choice, game.get_legal_actions())
                destination = trader_swap_reward_destination(game, choice, actor)
                self.assertEqual(resolved_trader_swap_reward(game, actor, destination), 0.0)
                game.apply_structured_action(choice)
                self.assertIs(opponent.controller, actor)
                self.assertEqual(opponent.owner_piece_shape, piece_shape or source.shape)
                self.assertEqual(resolved_trader_swap_reward(game, actor, destination), expected)
                self.assertEqual(actor.paid_actions_spent_this_turn, 0)

    def test_pointless_move_attribution_classifies_source_rank_depth_and_overlap(self):
        audit = PointlessMoveAttributionAudit()
        audit.record_completed_move(
            workflow_id=7,
            initiation_selection=MoveSelectionTelemetry("initial_pickup", False, 1),
            pointless_type="exact_restoration",
            pieces_moved=1,
            effective_capacity=4,
            immediate_q_undo=True,
            repeated_penalty=True,
            avoidable_extra_move=True,
        )
        audit.mark_all_move_turn((7, 8))
        audit.mark_consecutive_move1((6, 7))
        counters = audit.as_dict()

        self.assertEqual(counters["pointless_audit_all_ranked_top_k_moves"], 1)
        self.assertEqual(counters["pointless_audit_ranked_top_k_moves"], 1)
        self.assertEqual(counters["pointless_audit_q1_moves"], 1)
        self.assertEqual(counters["pointless_audit_exact_restoration_moves"], 1)
        self.assertEqual(counters["pointless_audit_move1_moves"], 1)
        self.assertEqual(counters["pointless_audit_effective_capacity_4_moves"], 1)
        self.assertEqual(counters["pointless_audit_immediate_q_undo_moves"], 1)
        self.assertEqual(counters["pointless_audit_repeated_penalty_moves"], 1)
        self.assertEqual(counters["pointless_audit_avoidable_extra_move_actions"], 1)
        self.assertEqual(counters["pointless_audit_all_move_turn_moves"], 1)
        self.assertEqual(counters["pointless_audit_consecutive_move1_moves"], 1)

    def test_pointless_move_attribution_uses_epsilon_and_preloaded_sources(self):
        audit = PointlessMoveAttributionAudit()
        audit.record_completed_move(
            workflow_id=1,
            initiation_selection=MoveSelectionTelemetry("initial_pickup", True, 8),
            pointless_type="equivalent_rearrangement",
            pieces_moved=2,
            effective_capacity=2,
            immediate_q_undo=False,
            repeated_penalty=False,
            avoidable_extra_move=False,
        )
        audit.record_completed_move(
            workflow_id=2,
            initiation_selection=None,
            pointless_type=None,
            pieces_moved=3,
            effective_capacity=3,
            immediate_q_undo=False,
            repeated_penalty=False,
            avoidable_extra_move=False,
        )
        counters = audit.as_dict()

        self.assertEqual(counters["pointless_audit_all_epsilon_random_moves"], 1)
        self.assertEqual(counters["pointless_audit_epsilon_random_moves"], 1)
        self.assertEqual(counters["pointless_audit_exploration_unranked_moves"], 1)
        self.assertEqual(counters["pointless_audit_equivalent_rearrangement_moves"], 1)
        self.assertEqual(counters["pointless_audit_all_other_moves"], 1)

    def test_movement_behavior_metric_rates_are_blank_without_denominators(self):
        metrics = MovementBehaviorMetrics()

        self.assertIsNone(metrics.move_ratio)
        self.assertIsNone(metrics.move_claim_conversion_rate)

        metrics.move_action_count = 3
        metrics.spent_action_count = 12
        metrics.moves_creating_claimable_route = 4
        metrics.move_claim_conversions = 3

        self.assertEqual(metrics.move_ratio, 0.25)
        self.assertEqual(metrics.move_claim_conversion_rate, 0.75)

    def test_pointless_movement_metrics_separate_normal_move_and_move_any2(self):
        metrics = MovementBehaviorMetrics()

        record_pointless_movement_workflow(
            metrics,
            -1000,
            normal_move_completed=True,
        )
        record_pointless_movement_workflow(
            metrics,
            -1000,
            permanent_move_any2_completed=True,
        )
        record_pointless_movement_workflow(
            metrics,
            0,
            normal_move_completed=True,
        )

        self.assertEqual(metrics.pointless_move_workflows, 2)
        self.assertEqual(metrics.pointless_normal_move_workflows, 1)
        self.assertEqual(metrics.pointless_move_any2_workflows, 1)

    def test_q_undo_metrics_classify_immediate_rank_and_exploration(self):
        epsilon_metrics = MovementBehaviorMetrics()
        record_q_undo_workflow(
            epsilon_metrics,
            -1000,
            (
                MoveSelectionTelemetry("initial_pickup", True, 4),
                MoveSelectionTelemetry("final_placement", False, 1),
            ),
        )
        self.assertEqual(epsilon_metrics.immediate_one_piece_q_undos, 1)
        self.assertEqual(epsilon_metrics.immediate_q_undo_epsilon_pickups, 1)
        self.assertEqual(epsilon_metrics.immediate_q1_restores, 1)
        self.assertEqual(epsilon_metrics.immediate_q1_pickup_q1_restores, 0)

        ranked_metrics = MovementBehaviorMetrics()
        record_q_undo_workflow(
            ranked_metrics,
            -1000,
            (
                MoveSelectionTelemetry("initial_pickup", False, 1),
                MoveSelectionTelemetry("final_placement", False, 1),
            ),
            valuable_origin=True,
        )
        self.assertEqual(ranked_metrics.immediate_q_undo_ranked_pickups, 1)
        self.assertEqual(ranked_metrics.immediate_q_undo_q1_pickups, 1)
        self.assertEqual(ranked_metrics.immediate_q1_pickup_q1_restores, 1)
        self.assertEqual(ranked_metrics.immediate_valuable_q1_pickup_q1_restores, 1)

    def test_q_undo_metrics_count_full_multi_piece_but_not_partial_return(self):
        full = (
            MoveSelectionTelemetry("initial_pickup", False, 1),
            MoveSelectionTelemetry("additional_pickup", False, 2),
            MoveSelectionTelemetry("intermediate_placement", False, 1),
            MoveSelectionTelemetry("final_placement", False, 1),
        )
        metrics = MovementBehaviorMetrics()
        record_q_undo_workflow(metrics, -1000, full)
        self.assertEqual(metrics.full_multi_piece_q_undos, 1)
        self.assertEqual(metrics.full_multi_piece_q_undo_entirely_ranked, 1)
        self.assertEqual(metrics.full_multi_piece_q_undo_any_exploration, 0)

        explored = replace(full[1], used_epsilon=True)
        record_q_undo_workflow(metrics, -1000, (full[0], explored, *full[2:]))
        self.assertEqual(metrics.full_multi_piece_q_undos, 2)
        self.assertEqual(metrics.full_multi_piece_q_undo_any_exploration, 1)

        blue = object()
        origin_route = mock.Mock(required_circles=0)
        productive_route = mock.Mock(required_circles=0)
        first_origin = mock.Mock(owner=blue, owner_piece_shape="square")
        second_origin = mock.Mock(owner=None, owner_piece_shape=None)
        productive_destination = mock.Mock(owner=blue, owner_piece_shape="square")
        partial_return_type = pointless_movement_type(
            [
                (first_origin, blue, "square"),
                (second_origin, blue, "square"),
            ],
            [first_origin, productive_destination],
            {
                first_origin: origin_route,
                second_origin: origin_route,
                productive_destination: productive_route,
            },
        )
        self.assertIsNone(partial_return_type)
        record_q_undo_workflow(metrics, 0, full)
        self.assertEqual(metrics.full_multi_piece_q_undos, 2)

    def test_q_undo_metrics_accept_exact_and_same_route_pointless_detection(self):
        self.assertEqual(POINTLESS_MOVEMENT_LOCAL_TARGET, -1000)
        blue = object()
        route = mock.Mock(required_circles=0)
        origin = mock.Mock(owner=blue, owner_piece_shape="square")
        equivalent = mock.Mock(owner=blue, owner_piece_shape="square")
        selections = (
            MoveSelectionTelemetry("initial_pickup", False, 1),
            MoveSelectionTelemetry("final_placement", False, 1),
        )
        metrics = MovementBehaviorMetrics()

        self.assertEqual(
            pointless_movement_type([(origin, blue, "square")], [origin]), "exact_restoration"
        )
        record_q_undo_workflow(metrics, POINTLESS_MOVEMENT_LOCAL_TARGET, selections)
        same_route_type = pointless_movement_type(
            [(origin, blue, "square")],
            [equivalent],
            {origin: route, equivalent: route},
        )
        self.assertEqual(same_route_type, "equivalent_rearrangement")
        record_q_undo_workflow(metrics, POINTLESS_MOVEMENT_LOCAL_TARGET, selections)

        self.assertEqual(metrics.immediate_one_piece_q_undos, 2)

    def test_immediate_exact_post_q_undo_keeps_normal_td_targets(self):
        owner = object()
        origin = mock.Mock(owner=owner, owner_piece_shape="square")
        self.assertEqual(
            pointless_movement_type([(origin, owner, "square")], [origin]), "exact_restoration"
        )
        penalty = POINTLESS_MOVEMENT_LOCAL_TARGET
        selections = (
            MoveSelectionTelemetry("initial_pickup", False, 1),
            MoveSelectionTelemetry("final_placement", False, 1),
        )
        decisions = [
            training_decision(1, 0, (0,), 0, movement_workflow_id=7),
            training_decision(2, 0, (300,), 300, movement_workflow_id=7),
        ]

        self.assertTrue(is_immediate_one_piece_q_undo(penalty, selections))
        completed = assign_training_targets(decisions, (0,), gamma=1.0)

        self.assertEqual(completed[0].reward_to_go, 0)
        self.assertEqual(completed[1].reward_to_go, 300)
        self.assertIsNone(completed[0].local_training_target)
        self.assertIsNone(completed[1].local_training_target)

    def test_immediate_same_route_q_undo_keeps_normal_targets_regardless_of_selection(self):
        owner = object()
        route = mock.Mock(required_circles=0)
        origin = mock.Mock(owner=owner, owner_piece_shape="square")
        equivalent = mock.Mock(owner=owner, owner_piece_shape="square")
        self.assertEqual(
            pointless_movement_type(
                [(origin, owner, "square")],
                [equivalent],
                {origin: route, equivalent: route},
            ),
            "equivalent_rearrangement",
        )
        penalty = POINTLESS_MOVEMENT_LOCAL_TARGET
        for used_epsilon, rank in ((True, 8), (False, 1)):
            with self.subTest(used_epsilon=used_epsilon, rank=rank):
                selections = (
                    MoveSelectionTelemetry("initial_pickup", used_epsilon, rank),
                    MoveSelectionTelemetry("final_placement", False, 1),
                )
                decisions = [
                    training_decision(1, 0, (0,), 0, movement_workflow_id=7),
                    training_decision(2, 0, (250,), 250, movement_workflow_id=7),
                ]

                self.assertTrue(is_immediate_one_piece_q_undo(penalty, selections))
                completed = assign_training_targets(decisions, (0,), gamma=1.0)

                self.assertEqual([item.reward_to_go for item in completed], [0, 250])

    def test_multi_piece_pointless_move_no_longer_gets_workflow_wide_hard_target(self):
        non_undo = (
            MoveSelectionTelemetry("initial_pickup", False, 1),
            MoveSelectionTelemetry("final_placement", False, 1),
        )
        multi = (
            MoveSelectionTelemetry("initial_pickup", False, 1),
            MoveSelectionTelemetry("additional_pickup", False, 2),
            MoveSelectionTelemetry("intermediate_placement", False, 1),
            MoveSelectionTelemetry("final_placement", False, 1),
        )
        self.assertFalse(is_immediate_one_piece_q_undo(0, non_undo))
        self.assertFalse(is_immediate_one_piece_q_undo(-1000, multi))

        decisions = [
            training_decision(1, 0, (0,), 0, movement_workflow_id=7),
            training_decision(2, 0, (0,), 0, movement_workflow_id=7),
            training_decision(3, 0, (0,), 0, movement_workflow_id=7),
            training_decision(4, 0, (0,), 0, movement_workflow_id=7),
        ]
        completed = assign_training_targets(decisions, (5000,), gamma=0.99)
        self.assertTrue(all(item.local_training_target is None for item in completed))
        self.assertTrue(all(item.reward_to_go != -1000 for item in completed))

    def test_single_piece_move_with_another_pickup_has_no_hard_target(self):
        role = single_piece_move_utilization_target(
            1,
            immediate_q_undo=False,
            legal_pickups_at_start=3,
        )
        self.assertIsNone(role)

    def test_case_a_detection_requires_pickup_and_placement_before_placement_begins(self):
        categories = (((1,), (2, 3)), ((4,), (5, 6)))

        self.assertEqual(
            case_a_move_action_families(7, 1, False, 2, categories),
            categories,
        )
        self.assertEqual(case_a_move_action_families(None, 1, False, 2, categories), ((), ()))
        self.assertEqual(case_a_move_action_families(7, 0, False, 2, categories), ((), ()))
        self.assertEqual(case_a_move_action_families(7, 1, False, 1, categories), ((), ()))
        self.assertEqual(case_a_move_action_families(7, 2, False, 3, categories), ((), ()))
        self.assertEqual(case_a_move_action_families(7, 1, True, 2, categories), ((), ()))
        self.assertEqual(
            case_a_move_action_families(7, 1, False, 2, (categories[0],)),
            ((), ()),
        )

    def test_move1_scaffold_masks_only_case_a_placements(self):
        categories = (((1,), (2, 3)), ((4,), (5, 6)))
        base_mask = torch.zeros(8, dtype=torch.bool)
        base_mask[list(range(1, 7))] = True
        case_a_groups = case_a_move_action_families(7, 1, False, 3, categories)

        scaffold_mask = move1_scaffold_action_mask(base_mask, *case_a_groups)

        self.assertEqual(scaffold_mask.nonzero().flatten().tolist(), [1, 2, 3])
        self.assertEqual(base_mask.nonzero().flatten().tolist(), [1, 2, 3, 4, 5, 6])

    def test_move1_scaffold_does_not_enable_illegal_pickups(self):
        base_mask = torch.zeros(8, dtype=torch.bool)
        base_mask[[1, 4, 5]] = True

        scaffold_mask = move1_scaffold_action_mask(
            base_mask,
            ((1,),),
            ((4,), (5,)),
        )

        self.assertEqual(scaffold_mask.nonzero().flatten().tolist(), [1])
        self.assertTrue(torch.all(scaffold_mask <= base_mask))

    def test_move1_scaffold_is_inactive_outside_exactly_one_pickup_boundary(self):
        categories = (((1,),), ((4,),))
        base_mask = torch.zeros(6, dtype=torch.bool)
        base_mask[[1, 4]] = True
        non_case_a_inputs = (
            (7, 1, False, 2, (categories[1],)),
            (7, 1, False, 1, categories),
            (7, 2, False, 3, categories),
            (7, 1, True, 3, categories),
            (None, 1, False, 3, categories),
        )

        for inputs in non_case_a_inputs:
            with self.subTest(inputs=inputs):
                groups = case_a_move_action_families(*inputs)
                self.assertIs(move1_scaffold_action_mask(base_mask, *groups), base_mask)

    def test_move1_scaffold_keeps_pre_scaffold_groups_for_family_loss(self):
        pickup_groups = ((0,), (1, 2))
        placement_groups = ((3,), (4, 5))
        base_mask = torch.ones(6, dtype=torch.bool)
        gameplay_mask = move1_scaffold_action_mask(
            base_mask,
            pickup_groups,
            placement_groups,
        )
        sample = replace(
            training_decision(3, 0, (0,), 0),
            legal_action_mask=base_mask.to(torch.uint8),
            case_a_pickup_action_groups=pickup_groups,
            case_a_placement_action_groups=placement_groups,
        )
        q_values = torch.tensor([[1.0, 2.0, 4.0, 5.0, 3.0, 3.0]])

        result = case_a_family_ranking_loss(q_values, (sample,))

        self.assertEqual(gameplay_mask.nonzero().flatten().tolist(), [0, 1, 2])
        self.assertEqual(sample.legal_action_mask.nonzero().flatten().tolist(), list(range(6)))
        self.assertEqual(result.sample_count, 1)
        self.assertAlmostEqual(result.loss.item(), 5.0)

    def test_training_move_scaffold_masks_every_eligible_effective_capacity_depth(self):
        categories = (((1,), (2, 3)), ((4,), (5, 6)))
        base_mask = torch.zeros(8, dtype=torch.bool)
        base_mask[list(range(1, 7))] = True

        for effective_capacity in (2, 3, 4, 5):
            for held_count in range(1, effective_capacity):
                with self.subTest(
                    effective_capacity=effective_capacity,
                    held_count=held_count,
                ):
                    groups = training_move_scaffold_action_families(
                        7,
                        held_count,
                        False,
                        effective_capacity,
                        categories,
                        evaluation=False,
                    )
                    scaffold_mask = move1_scaffold_action_mask(base_mask, *groups)

                    self.assertEqual(groups, categories)
                    self.assertEqual(scaffold_mask.nonzero().flatten().tolist(), [1, 2, 3])

        scores = torch.tensor([0.0, 2.0, 1.0, 3.0, 100.0, 99.0, 98.0, 0.0])
        groups = training_move_scaffold_action_families(
            7,
            4,
            False,
            5,
            categories,
            evaluation=False,
        )
        scaffold_mask = move1_scaffold_action_mask(base_mask, *groups)
        selection = self.trainer(seed=123)._select_workflow_action(
            scores,
            scaffold_mask.nonzero().flatten(),
            PolicyTier(1, 1, 0.0),
            (groups[0],),
            (2.0, 2.0),
        )

        self.assertIn(selection.action_index, (1, 2, 3))

    def test_move_scaffold_stops_at_effective_capacity_even_below_nominal_book(self):
        categories = (((1,), (2, 3)), ((4,), (5, 6)))

        self.assertEqual(
            training_move_scaffold_action_families(
                7,
                2,
                False,
                3,
                categories,
                evaluation=False,
            ),
            categories,
        )
        self.assertEqual(
            training_move_scaffold_action_families(
                7,
                3,
                False,
                3,
                categories,
                evaluation=False,
            ),
            ((), ()),
        )

    def test_move_scaffold_requires_eligible_preplacement_boundary(self):
        categories = (((1,), (2, 3)), ((4,), (5, 6)))
        ineligible_boundaries = (
            (7, 2, False, 2, categories),
            (7, 2, False, 5, (categories[1],)),
            (7, 2, True, 5, categories),
        )

        for inputs in ineligible_boundaries:
            with self.subTest(inputs=inputs):
                self.assertEqual(
                    training_move_scaffold_action_families(
                        *inputs,
                        evaluation=False,
                    ),
                    ((), ()),
                )

    def test_fixed_evaluation_has_no_move_pickup_scaffold(self):
        categories = (((1,), (2, 3)), ((4,), (5, 6)))

        for held_count in (1, 2, 3, 4):
            with self.subTest(held_count=held_count):
                self.assertEqual(
                    training_move_scaffold_action_families(
                        7,
                        held_count,
                        False,
                        5,
                        categories,
                        evaluation=True,
                    ),
                    ((), ()),
                )

    def test_continuation_scaffold_preserves_pre_scaffold_ranking_families(self):
        pickup_groups = ((0,), (1, 2))
        placement_groups = ((3,), (4, 5))
        categories = (pickup_groups, placement_groups)
        base_mask = torch.ones(6, dtype=torch.bool)
        q_values = torch.tensor([[1.0, 2.0, 4.0, 5.0, 3.0, 3.0]])

        for held_count in (2, 3, 4):
            with self.subTest(held_count=held_count):
                groups = training_move_scaffold_action_families(
                    7,
                    held_count,
                    False,
                    5,
                    categories,
                    evaluation=False,
                )
                gameplay_mask = move1_scaffold_action_mask(base_mask, *groups)
                sample = replace(
                    training_decision(3, 0, (0,), 0),
                    legal_action_mask=base_mask.to(torch.uint8),
                    move_continuation_pickup_action_groups=pickup_groups,
                    move_continuation_placement_action_groups=placement_groups,
                    move_continuation_pickup_depth=held_count,
                )
                result = move_continuation_family_ranking_loss(q_values, (sample,))

                self.assertEqual(groups, categories)
                self.assertEqual(gameplay_mask.nonzero().flatten().tolist(), [0, 1, 2])
                self.assertEqual(
                    sample.legal_action_mask.nonzero().flatten().tolist(),
                    list(range(6)),
                )
                self.assertEqual(result.sample_count, 1)
                self.assertAlmostEqual(result.loss.item(), 3.0)
                self.assertAlmostEqual(
                    result.worst_pickup_minus_best_placement_gap_sum.item(),
                    -4.0,
                )
                self.assertAlmostEqual(
                    result.best_pickup_minus_best_placement_gap_sum.item(),
                    -2.0,
                )

    def test_move1_scaffold_reports_unmasked_q1_and_selects_only_pickups(self):
        metrics = MovementBehaviorMetrics()
        pre_scaffold_scores = (4.0, 3.0, 9.0, 2.0)
        record_move1_scaffold_readiness(metrics, pre_scaffold_scores, 2, top_k=2)
        trainer = self.trainer(seed=123)
        selection = trainer._select_workflow_action(
            torch.tensor([4.0, 3.0, 9.0, 2.0]),
            [0, 1],
            PolicyTier(1, 1, 0.0),
            (((0,), (1,)),),
            pre_scaffold_scores[:2],
        )

        self.assertIn(selection.action_index, (0, 1))
        self.assertEqual(metrics.move1_scaffold_unmasked_q1_pickups, 0)
        self.assertEqual(metrics.move1_scaffold_unmasked_q1_placements, 1)
        self.assertEqual(metrics.move1_scaffold_unmasked_q1_pickup_fraction, 0.0)
        self.assertEqual(metrics.move1_scaffold_unmasked_q1_placement_fraction, 1.0)
        self.assertEqual(metrics.move1_scaffold_margin_satisfied_pair_fraction, 0.5)
        self.assertEqual(metrics.move1_scaffold_family_ranking_loss, 7.0)

    def test_move1_scaffold_readiness_uses_semantic_groups_and_pre_scaffold_scores(self):
        metrics = MovementBehaviorMetrics()

        record_move1_scaffold_readiness(metrics, (6.0, 5.0, 4.0, 3.0), 2, top_k=3)

        self.assertEqual(metrics.move1_scaffold_mask_states, 1)
        self.assertEqual(metrics.move1_scaffold_legal_pickup_semantic_actions, 2)
        self.assertEqual(metrics.move1_scaffold_masked_placement_semantic_actions, 2)
        self.assertEqual(metrics.move1_scaffold_unmasked_q1_pickups, 1)
        self.assertEqual(
            metrics.move1_scaffold_all_pickups_above_all_placements_fraction,
            1.0,
        )
        self.assertEqual(metrics.move1_scaffold_margin_satisfied_pair_fraction, 1.0)
        self.assertEqual(metrics.move1_scaffold_family_ranking_loss, 0.0)
        self.assertEqual(metrics.move1_scaffold_unmasked_top_k_pickup_fraction, 2 / 3)
        self.assertEqual(metrics.move1_scaffold_unmasked_top_k_has_pickup_fraction, 1.0)

    def test_case_a_family_loss_equals_maximum_pairwise_hinge(self):
        sample = replace(
            training_decision(3, 0, (0,), 0),
            case_a_pickup_action_groups=((0,), (1, 2)),
            case_a_placement_action_groups=((3,), (4, 5), (6,)),
        )
        q_values = torch.tensor(
            [[4.0, 5.0, 7.0, 8.0, 5.0, 5.0, 6.5]],
            requires_grad=True,
        )

        result = case_a_family_ranking_loss(q_values, (sample,))
        pickup_scores = torch.tensor([4.0, 6.0])
        placement_scores = torch.tensor([8.0, 5.0, 6.5])
        old_pairwise_hinges = functional.relu(
            placement_scores[:, None] - pickup_scores[None, :] + CASE_A_FAMILY_RANK_MARGIN
        )

        self.assertEqual(CASE_A_FAMILY_RANK_MARGIN, 1.0)
        self.assertAlmostEqual(result.loss.item(), old_pairwise_hinges.max().item())
        self.assertAlmostEqual(result.loss.item(), 5.0)
        self.assertEqual(result.sample_count, 1)
        self.assertEqual(result.violating_sample_count.item(), 1)
        self.assertEqual(result.violating_pair_count.item(), 5)
        self.assertEqual(result.pair_count.item(), 6)
        self.assertAlmostEqual(result.violating_pair_fraction_sum.item(), 5 / 6)
        self.assertEqual(result.all_pickups_above_all_placements_count.item(), 0)
        self.assertEqual(result.q1_pickup_count.item(), 0)
        self.assertAlmostEqual(result.worst_pickup_q_sum.item(), 4.0)
        self.assertAlmostEqual(result.best_placement_q_sum.item(), 8.0)
        self.assertAlmostEqual(
            result.worst_pickup_minus_best_placement_gap_sum.item(),
            -4.0,
        )
        self.assertEqual(result.margin_satisfied_count.item(), 0)

    def test_case_a_worst_pair_receives_full_undiluted_gradient(self):
        sample = replace(
            training_decision(3, 0, (0,), 0),
            case_a_pickup_action_groups=((0,), (1,), (2,)),
            case_a_placement_action_groups=((3,), (4,)),
        )
        q_values = torch.tensor(
            [[5.0, 2.0, 6.0, 3.0, 0.0]],
            requires_grad=True,
        )

        result = case_a_family_ranking_loss(q_values, (sample,))
        result.loss.backward()

        self.assertAlmostEqual(result.loss.item(), 2.0)
        self.assertEqual(result.violating_pair_count.item(), 1)
        self.assertEqual(q_values.grad[0, 1].item(), -1.0)
        self.assertEqual(q_values.grad[0, 3].item(), 1.0)
        self.assertEqual(q_values.grad[0, 0].item(), 0.0)
        self.assertEqual(q_values.grad[0, 2].item(), 0.0)
        self.assertEqual(q_values.grad[0, 4].item(), 0.0)

    def test_case_a_family_loss_is_meaned_per_state_not_per_pair_count(self):
        one_placement = replace(
            training_decision(1, 0, (0,), 0),
            case_a_pickup_action_groups=((0,),),
            case_a_placement_action_groups=((1,),),
        )
        three_placements = replace(
            training_decision(1, 0, (0,), 0),
            case_a_pickup_action_groups=((0,), (4,)),
            case_a_placement_action_groups=((1,), (2,), (3,)),
        )
        q_values = torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 1.0, 0.0]])

        result = case_a_family_ranking_loss(q_values, (one_placement, three_placements))

        self.assertAlmostEqual(result.loss.item(), 2.0)
        self.assertEqual(result.sample_count, 2)

    def test_case_a_semantic_aliases_do_not_multiply_placement_weight(self):
        sample = replace(
            training_decision(2, 0, (0,), 0),
            case_a_pickup_action_groups=((0,),),
            case_a_placement_action_groups=((2, 3, 4, 5), (6,)),
        )
        q_values = torch.tensor(
            [[3.0, 0.0, 4.0, 4.0, 4.0, 4.0, 2.0]],
            requires_grad=True,
        )

        result = case_a_family_ranking_loss(q_values, (sample,))

        self.assertAlmostEqual(result.loss.item(), 2.0)
        self.assertEqual(result.violating_pair_count.item(), 1)

        result.loss.backward()
        self.assertEqual(q_values.grad[0, 0].item(), -1.0)
        self.assertTrue(torch.equal(q_values.grad[0, 2:6], torch.full((4,), 0.25)))
        self.assertEqual(q_values.grad[0, 6].item(), 0.0)

    def test_case_a_family_loss_is_zero_when_every_pickup_clears_margin(self):
        sample = replace(
            training_decision(2, 0, (0,), 0),
            case_a_pickup_action_groups=((0,), (1,)),
            case_a_placement_action_groups=((2,), (3,)),
        )
        q_values = torch.tensor([[5.0, 4.0, 3.0, -2.0]], requires_grad=True)

        result = case_a_family_ranking_loss(q_values, (sample,))

        self.assertEqual(result.loss.item(), 0.0)
        self.assertEqual(result.violating_pair_count.item(), 0)
        self.assertEqual(result.all_pickups_above_all_placements_count.item(), 1)
        self.assertEqual(result.q1_pickup_count.item(), 1)
        self.assertEqual(result.margin_satisfied_count.item(), 1)

    def test_case_a_family_loss_backpropagates_through_q_outputs(self):
        self.assertEqual(CASE_A_FAMILY_RANK_WEIGHT, 1.00)
        sample = replace(
            training_decision(1, 0, (0,), 0),
            case_a_pickup_action_groups=((0,), (3,)),
            case_a_placement_action_groups=((1,), (2,)),
        )
        q_values = torch.tensor([[0.0, 2.0, -2.0, 1.0]], requires_grad=True)

        result = case_a_family_ranking_loss(q_values, (sample,))
        (CASE_A_FAMILY_RANK_WEIGHT * result.loss).backward()

        self.assertLess(q_values.grad[0, 0].item(), 0)
        self.assertGreater(q_values.grad[0, 1].item(), 0)
        self.assertEqual(q_values.grad[0, 2].item(), 0)
        self.assertEqual(q_values.grad[0, 3].item(), 0)

    def test_undo_initial_preference_marks_only_completed_paid_restore_start(self):
        game = Game(3, 5, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        route = game.selected_map.routes[14]
        other = game.selected_map.routes[15]
        player.perform_upgrade("actions")
        office = route.cities[0].offices[0]
        office.controller = player
        office.owner_piece_shape = "square"
        office.color = player.color
        player.personal_supply_squares -= 1
        player.score = 19
        for post in (*route.posts[:2], *other.posts[:2]):
            post.claim(player, "square")
            player.personal_supply_squares -= 1
        validate_game(game)

        contexts = post_contexts_by_slot(game)
        indices = tuple(index for index, allowed in enumerate(game.ai_action_mask()) if allowed)
        groups = action_phase_selection_groups(game, indices, contexts)
        alternatives = undo_initial_direct_placement_groups(game, groups, contexts)
        self.assertEqual(set(alternatives), {(40,), (161,)})
        game.current_player.actions_remaining = 1
        self.assertEqual(undo_initial_direct_placement_groups(game, groups, contexts), ())
        game.current_player.actions_remaining = 3

        script = (41, 42, 41, 42, 40, 270)
        trajectories = []
        for enabled, evaluation in ((False, False), (True, False), (True, True)):
            with self.subTest(enabled=enabled, evaluation=evaluation):
                trainer = SelfPlayTrainer(
                    model=TinyDualHead(),
                    config=TrainingConfig(
                        max_actions=len(script),
                        disable_move_action=False,
                        learn_avoidable_move_undos=enabled,
                    ),
                )
                choices = iter(script)

                def select(_scores, legal_indices, *_args):
                    index = next(choices)
                    self.assertIn(index, legal_indices)
                    return ActionSelection(index, False, 1, len(legal_indices))

                scores = torch.zeros((1, ACTION_SPACE_SIZE))
                with (
                    mock.patch("training.self_play.load_game", return_value=deepcopy(game)),
                    mock.patch.object(
                        trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
                    ),
                    mock.patch.object(trainer, "_select_action", side_effect=select),
                    mock.patch.object(trainer, "_select_workflow_action", side_effect=select),
                    mock.patch("training.self_play.record_shadow_policy_metrics"),
                ):
                    trajectory = trainer.collect_game(STATE, evaluation=evaluation)
                self.assertTrue(trajectory.completed)
                self.assertEqual(trajectory.action_trace, script)
                self.assertEqual(trajectory.winner_indices, (0,))
                recorded = [
                    (index, set(decision.undo_initial_alternative_groups))
                    for index, decision in enumerate(trajectory.decisions)
                    if decision.undo_initial_alternative_groups
                ]
                self.assertEqual(
                    recorded, [(0, set(alternatives))] if enabled and not evaluation else []
                )
                trajectories.append(trajectory)

        unchanged, learned, _evaluation = trajectories
        self.assertEqual(learned.final_scores, unchanged.final_scores)
        self.assertEqual(learned.terminal_rewards, unchanged.terminal_rewards)
        self.assertEqual(
            [
                (decision.reward_to_go, decision.local_training_target)
                for decision in learned.decisions
            ],
            [
                (decision.reward_to_go, decision.local_training_target)
                for decision in unchanged.decisions
            ],
        )

    def test_undo_initial_preference_has_gradient_only_on_selected_pickup_group(self):
        sample = replace(
            training_decision(1, 0, (0,), 0, equivalent_action_indices=(1, 2)),
            undo_initial_alternative_groups=((3, 4), (5,)),
        )
        q_values = torch.tensor([9.0, 4.0, 6.0, 3.0, 1.0, 4.0], requires_grad=True)
        loss = undo_initial_preference_loss(q_values, sample)
        self.assertEqual(loss.item(), 2.0)
        loss.backward()
        self.assertEqual(q_values.grad.tolist(), [0.0, 0.5, 0.5, 0.0, 0.0, 0.0])
        satisfied = torch.tensor([9.0, 1.0, 1.0, 3.0, 1.0, 4.0], requires_grad=True)
        zero = undo_initial_preference_loss(satisfied, sample)
        self.assertEqual(zero.item(), 0.0)
        zero.backward()
        self.assertEqual(satisfied.grad.tolist(), [0.0] * 6)

    def test_pointless_final_placement_loss_uses_best_nonpointless_semantic_finish(self):
        sample = replace(
            training_decision(0, 0, (0,), 0),
            model_rank=1,
            pointless_final_restorative_action_group=(0, 1),
            pointless_final_nonpointless_action_groups=((2, 3), (4,)),
            pointless_final_placement_type="exact_restoration",
            pointless_final_placement_piece_count=2,
        )
        q_values = torch.tensor(
            [[5.0, 3.0, 1.0, 3.0, 3.5]],
            requires_grad=True,
        )

        result = pointless_final_placement_ranking_loss(q_values, (sample,))

        self.assertEqual(POINTLESS_FINAL_PLACEMENT_RANK_MARGIN, 1.0)
        self.assertEqual(POINTLESS_FINAL_PLACEMENT_RANK_WEIGHT, 0.25)
        self.assertEqual(result.sample_count, 1)
        self.assertAlmostEqual(result.loss.item(), 1.5)
        self.assertAlmostEqual(result.q_gap_sum.item(), 0.5)
        self.assertEqual(result.violating_sample_count.item(), 1)
        self.assertEqual(result.margin_satisfied_count.item(), 0)
        self.assertEqual(result.restorative_q1_count, 1)
        self.assertEqual(result.immediate_q_undo_count, 0)
        self.assertEqual(result.multi_piece_count, 1)
        self.assertEqual(result.exact_restoration_count, 1)

        result.loss.backward()
        self.assertGreater(q_values.grad[0, 0].item(), 0)
        self.assertGreater(q_values.grad[0, 1].item(), 0)
        self.assertEqual(q_values.grad[0, 2].item(), 0)
        self.assertEqual(q_values.grad[0, 3].item(), 0)
        self.assertLess(q_values.grad[0, 4].item(), 0)

    def test_pointless_final_placement_loss_is_zero_when_margin_is_satisfied(self):
        sample = replace(
            training_decision(0, 0, (0,), 0),
            pointless_final_restorative_action_group=(0,),
            pointless_final_nonpointless_action_groups=((1,),),
            pointless_final_placement_type="equivalent_rearrangement",
            pointless_final_placement_piece_count=1,
        )
        q_values = torch.tensor([[2.0, 3.0]], requires_grad=True)

        result = pointless_final_placement_ranking_loss(q_values, (sample,))

        self.assertEqual(result.loss.item(), 0.0)
        self.assertEqual(result.margin_satisfied_count.item(), 1)
        self.assertEqual(result.immediate_q_undo_count, 1)
        self.assertEqual(result.multi_piece_count, 0)
        self.assertEqual(result.equivalent_rearrangement_count, 1)

    def test_pointless_final_placement_loss_is_meaned_per_eligible_state(self):
        first = replace(
            training_decision(0, 0, (0,), 0),
            pointless_final_restorative_action_group=(0,),
            pointless_final_nonpointless_action_groups=((1,),),
            pointless_final_placement_type="exact_restoration",
            pointless_final_placement_piece_count=1,
        )
        second = replace(
            training_decision(0, 0, (0,), 0),
            pointless_final_restorative_action_group=(0,),
            pointless_final_nonpointless_action_groups=((1,), (2,), (3,), (4,)),
            pointless_final_placement_type="exact_restoration",
            pointless_final_placement_piece_count=3,
        )
        q_values = torch.tensor([[2.0, 1.0, 0.0, 0.0, 0.0], [4.0, 0.0, 1.0, 2.0, 3.0]])

        result = pointless_final_placement_ranking_loss(q_values, (first, second))

        self.assertEqual(result.sample_count, 2)
        self.assertAlmostEqual(result.per_state_losses[0].item(), 2.0)
        self.assertAlmostEqual(result.per_state_losses[1].item(), 2.0)
        self.assertAlmostEqual(result.loss.item(), 2.0)

    def test_pointless_final_placement_loss_requires_a_nonpointless_alternative(self):
        sample = replace(
            training_decision(0, 0, (0,), 0),
            pointless_final_restorative_action_group=(0,),
            pointless_final_nonpointless_action_groups=(),
            pointless_final_placement_type="exact_restoration",
            pointless_final_placement_piece_count=1,
        )
        q_values = torch.tensor([[2.0]], requires_grad=True)

        result = pointless_final_placement_ranking_loss(q_values, (sample,))

        self.assertEqual(result.sample_count, 0)
        self.assertEqual(result.loss.item(), 0.0)

    def test_pointless_move3_restoration_receives_final_placement_lesson(self):
        owner = object()
        origin_route = mock.Mock(required_circles=0)
        other_route = mock.Mock(required_circles=0)
        first = mock.Mock(owner=owner, owner_piece_shape="square")
        second = mock.Mock(owner=owner, owner_piece_shape="square")
        final = mock.Mock(owner=None, owner_piece_shape=None)
        alternative = mock.Mock(owner=None, owner_piece_shape=None)
        for post in (first, second, final, alternative):
            post.is_owned.side_effect = lambda post=post: post.owner is not None
        contexts = (
            (0, origin_route, first),
            (0, origin_route, second),
            (0, origin_route, final),
            (1, other_route, alternative),
        )
        post_routes = {post: route for _slot, route, post in contexts}
        restorative_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(2, PieceShape.TRADER))
        alternative_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(3, PieceShape.TRADER))

        restorative, nonpointless, selected_type = pointless_final_placement_action_groups(
            (
                (first, owner, "square"),
                (second, owner, "square"),
                (final, owner, "square"),
            ),
            (first, second),
            post_routes,
            contexts,
            ((restorative_action,), (alternative_action,)),
            restorative_action,
        )

        self.assertTrue(
            pointless_final_placement_lesson_eligible(
                evaluation=False,
                normal_move_in_progress=True,
                selected_empty_placement=True,
                held_piece_count=1,
                legal_pickup_post_slots=frozenset(),
            )
        )
        self.assertEqual(restorative, (restorative_action,))
        self.assertEqual(nonpointless, ((alternative_action,),))
        self.assertEqual(selected_type, "exact_restoration")
        sample = replace(
            training_decision(restorative_action, 0, (0,), 0),
            pointless_final_restorative_action_group=restorative,
            pointless_final_nonpointless_action_groups=nonpointless,
            pointless_final_placement_type=selected_type,
            pointless_final_placement_piece_count=3,
        )
        result = pointless_final_placement_ranking_loss(
            torch.zeros((1, ACTION_SPACE_SIZE)),
            (sample,),
        )
        self.assertEqual(result.sample_count, 1)
        self.assertEqual(result.multi_piece_count, 1)

    def test_nonpointless_move3_finish_does_not_receive_restoration_lesson(self):
        owner = object()
        origin_route = mock.Mock(required_circles=0)
        other_route = mock.Mock(required_circles=0)
        first = mock.Mock(owner=owner, owner_piece_shape="square")
        second = mock.Mock(owner=owner, owner_piece_shape="square")
        final_origin = mock.Mock(owner=None, owner_piece_shape=None)
        different_destination = mock.Mock(owner=None, owner_piece_shape=None)
        for post in (first, second, final_origin, different_destination):
            post.is_owned.side_effect = lambda post=post: post.owner is not None
        contexts = (
            (0, origin_route, first),
            (0, origin_route, second),
            (0, origin_route, final_origin),
            (1, other_route, different_destination),
        )
        post_routes = {post: route for _slot, route, post in contexts}
        restorative_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(2, PieceShape.TRADER))
        different_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(3, PieceShape.TRADER))

        selected, alternatives, selected_type = pointless_final_placement_action_groups(
            (
                (first, owner, "square"),
                (second, owner, "square"),
                (final_origin, owner, "square"),
            ),
            (first, second),
            post_routes,
            contexts,
            ((restorative_action,), (different_action,)),
            different_action,
        )
        completed_type = pointless_movement_type(
            (
                (first, owner, "square"),
                (second, owner, "square"),
                (final_origin, owner, "square"),
            ),
            (first, second, different_destination),
            post_routes,
        )

        self.assertEqual(selected, (different_action,))
        self.assertEqual(alternatives, ((different_action,),))
        self.assertIsNone(selected_type)
        self.assertIsNone(completed_type)
        self.assertFalse(completed_type and selected_type == completed_type)
        sample = training_decision(different_action, 0, (0,), 0)
        result = pointless_final_placement_ranking_loss(
            torch.zeros((1, ACTION_SPACE_SIZE)),
            (sample,),
        )
        self.assertEqual(result.sample_count, 0)

    def test_pointless_final_lesson_has_no_gradient_on_move3_pickups(self):
        decisions = [
            training_decision(index, 0, (0,), 0, movement_workflow_id=7) for index in range(4)
        ]
        decisions[-1] = replace(
            decisions[-1],
            pointless_final_restorative_action_group=(0,),
            pointless_final_nonpointless_action_groups=((1,),),
            pointless_final_placement_type="exact_restoration",
            pointless_final_placement_piece_count=3,
        )
        q_values = torch.tensor(
            [[4.0, 0.0], [3.0, 1.0], [2.0, 1.0], [3.0, 0.0]],
            requires_grad=True,
        )

        result = pointless_final_placement_ranking_loss(q_values, decisions)
        (POINTLESS_FINAL_PLACEMENT_RANK_WEIGHT * result.loss).backward()

        self.assertEqual(result.sample_count, 1)
        self.assertTrue(torch.equal(q_values.grad[:3], torch.zeros_like(q_values.grad[:3])))
        self.assertGreater(q_values.grad[3, 0].item(), 0)
        self.assertLess(q_values.grad[3, 1].item(), 0)

    def test_pointless_final_lesson_requires_no_remaining_legal_pickup(self):
        common = {
            "evaluation": False,
            "normal_move_in_progress": True,
            "selected_empty_placement": True,
            "held_piece_count": 1,
        }

        self.assertTrue(
            pointless_final_placement_lesson_eligible(
                **common,
                legal_pickup_post_slots=frozenset(),
            )
        )
        self.assertFalse(
            pointless_final_placement_lesson_eligible(
                **common,
                legal_pickup_post_slots=frozenset({17}),
            )
        )

    def test_pointless_final_placement_loss_is_a_separate_q_auxiliary(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=8_153),
        )
        sample = replace(
            tiny_training_decisions(1)[0],
            pointless_final_restorative_action_group=(0,),
            pointless_final_nonpointless_action_groups=((1,), (2, 3)),
            pointless_final_placement_type="exact_restoration",
            pointless_final_placement_piece_count=2,
        )

        base_q, policy, case_a, continuation, pointless_final = (
            trainer._decision_batch_loss_components((sample,))
        )
        q_loss, actual_policy, total = trainer._decision_batch_losses((sample,))

        self.assertEqual(case_a.sample_count, 0)
        self.assertEqual(continuation.sample_count, 0)
        self.assertEqual(pointless_final.sample_count, 1)
        self.assertTrue(
            torch.allclose(
                q_loss,
                base_q + POINTLESS_FINAL_PLACEMENT_RANK_WEIGHT * pointless_final.loss,
            )
        )
        self.assertTrue(torch.equal(actual_policy, policy))
        self.assertTrue(torch.allclose(total, q_loss + trainer.config.policy_loss_weight * policy))

    def test_pointless_final_ranking_does_not_replace_an_independent_hard_target(self):
        decisions = [
            training_decision(0, 0, (0,), 0, movement_workflow_id=7),
            replace(
                training_decision(1, 0, (0,), 0, movement_workflow_id=7),
                pointless_final_restorative_action_group=(1,),
                pointless_final_nonpointless_action_groups=((2,),),
                pointless_final_placement_type="exact_restoration",
                pointless_final_placement_piece_count=2,
            ),
        ]
        mark_movement_workflow_target(decisions, 7, -1500)

        completed = assign_training_targets(decisions, (5000,), gamma=0.99)
        q_values = torch.tensor([[0.0, 0.0, 0.0], [0.0, 3.0, 1.0]])
        ranking = pointless_final_placement_ranking_loss(q_values, completed)

        self.assertEqual([decision.reward_to_go for decision in completed], [-1500, -1500])
        self.assertEqual(ranking.sample_count, 1)
        self.assertEqual(ranking.loss.item(), 3.0)

    def test_move_continuation_detection_requires_unused_capacity_and_both_families(self):
        categories = (((1,), (2, 3)), ((4,), (5, 6)))

        for held_count in (1, 2, 3, 4):
            with self.subTest(held_count=held_count):
                self.assertEqual(
                    preplacement_move_action_families(
                        7,
                        held_count,
                        False,
                        5,
                        categories,
                    ),
                    categories,
                )

        self.assertEqual(
            move_continuation_action_families(7, 2, False, 4, categories),
            categories,
        )
        self.assertEqual(
            move_continuation_action_families(7, 3, False, 4, categories),
            categories,
        )
        self.assertEqual(
            move_continuation_action_families(7, 1, False, 4, categories),
            ((), ()),
        )
        self.assertEqual(
            move_continuation_action_families(7, 4, False, 4, categories),
            ((), ()),
        )
        self.assertEqual(
            move_continuation_action_families(7, 2, True, 4, categories),
            ((), ()),
        )
        self.assertEqual(
            move_continuation_action_families(7, 2, False, 4, (categories[1],)),
            ((), ()),
        )

    def test_h1_stays_strict_while_h2_h3_h4_use_the_best_pickup_boundary(self):
        base_samples = tiny_training_decisions(4)
        samples = (
            replace(
                base_samples[0],
                case_a_pickup_action_groups=((0,), (1,)),
                case_a_placement_action_groups=((2,), (3,)),
            ),
            *(
                replace(
                    base_samples[depth - 1],
                    move_continuation_pickup_action_groups=((0,), (1,)),
                    move_continuation_placement_action_groups=((2,), (3,)),
                    move_continuation_pickup_depth=depth,
                )
                for depth in (2, 3, 4)
            ),
        )
        q_values = torch.tensor([[6.0, 2.0, 5.0, 4.0]] * 4)

        case_a = case_a_family_ranking_loss(q_values, samples)
        continuation = move_continuation_family_ranking_loss(q_values, samples)
        combined = combined_move_pickup_ranking_loss(case_a, continuation, q_values)

        self.assertEqual(case_a.per_state_losses.tolist(), [4.0])
        self.assertEqual(continuation.per_state_losses.tolist(), [0.0, 0.0, 0.0])
        self.assertAlmostEqual(combined.loss.item(), 1.0)
        self.assertEqual(continuation.margin_satisfied_count.item(), 0)
        self.assertEqual(continuation.best_pickup_margin_satisfied_count.item(), 3)
        self.assertEqual(
            (continuation.depth_2_count, continuation.depth_3_count, continuation.depth_4_count),
            (1, 1, 1),
        )

    def test_move_pickup_ranking_pools_all_present_depth_samples(self):
        scenarios = (
            (((1, 2.0),), 2.0),
            (((1, 2.0), (2, 4.0)), 3.0),
            (((1, 2.0), (2, 4.0), (3, 6.0)), 4.0),
            (((1, 2.0), (2, 4.0), (3, 6.0), (4, 8.0)), 5.0),
            (((1, 2.0), (3, 6.0)), 4.0),
        )

        for depth_losses, expected_loss in scenarios:
            with self.subTest(depths=tuple(depth for depth, _loss in depth_losses)):
                samples, q_values = depth_ranking_batch(depth_losses)
                case_a = case_a_family_ranking_loss(q_values, samples)
                continuation = move_continuation_family_ranking_loss(q_values, samples)
                result = combined_move_pickup_ranking_loss(case_a, continuation, q_values)

                self.assertEqual(result.present_depth_count, len(depth_losses))
                self.assertAlmostEqual(result.loss.item(), expected_loss, places=6)
                actual_contributions = tuple(
                    result.depth_contributions[depth - 1].item() for depth, _loss in depth_losses
                )
                expected_contributions = tuple(
                    loss / len(depth_losses) for _depth, loss in depth_losses
                )
                for actual, expected in zip(actual_contributions, expected_contributions):
                    self.assertAlmostEqual(actual, expected, places=6)
                self.assertAlmostEqual(
                    sum(actual_contributions),
                    result.loss.item(),
                    places=6,
                )

    def test_move_pickup_ranking_is_sample_weighted_across_depths(self):
        balanced_samples, balanced_q = depth_ranking_batch(((1, 2.0), (4, 8.0)))
        repeated_samples, repeated_q = depth_ranking_batch(
            ((1, 2.0), (1, 2.0), (1, 2.0), (1, 2.0), (1, 2.0), (4, 8.0))
        )

        def result(samples, q_values):
            return combined_move_pickup_ranking_loss(
                case_a_family_ranking_loss(q_values, samples),
                move_continuation_family_ranking_loss(q_values, samples),
                q_values,
            )

        balanced = result(balanced_samples, balanced_q)
        repeated = result(repeated_samples, repeated_q)

        self.assertAlmostEqual(balanced.loss.item(), 5.0)
        self.assertAlmostEqual(repeated.loss.item(), 3.0)
        self.assertAlmostEqual(repeated.depth_contributions[0].item(), 10 / 6)
        self.assertAlmostEqual(repeated.depth_contributions[3].item(), 8 / 6)

    def test_move_pickup_depth_weighting_has_differentiable_zero_without_samples(self):
        samples = tiny_training_decisions(1)
        q_values = torch.zeros((1, 4), requires_grad=True)
        result = combined_move_pickup_ranking_loss(
            case_a_family_ranking_loss(q_values, samples),
            move_continuation_family_ranking_loss(q_values, samples),
            q_values,
        )

        self.assertEqual(result.present_depth_count, 0)
        self.assertEqual(result.loss.item(), 0.0)
        self.assertTrue(
            all(contribution.item() == 0.0 for contribution in result.depth_contributions)
        )
        result.loss.backward()
        self.assertTrue(torch.equal(q_values.grad, torch.zeros_like(q_values)))

    def test_move_pickup_depth_weighting_backpropagates_through_each_present_depth(self):
        samples, ranking_q = depth_ranking_batch(
            ((1, 2.0), (2, 3.0), (3, 4.0), (4, 5.0)),
            requires_grad=True,
        )
        ordinary_q = torch.tensor([[3.0, 2.0, 1.0, 0.0]], requires_grad=True)
        q_values = torch.cat((ranking_q, ordinary_q))
        samples = (*samples, tiny_training_decisions(1)[0])
        result = combined_move_pickup_ranking_loss(
            case_a_family_ranking_loss(q_values, samples),
            move_continuation_family_ranking_loss(q_values, samples),
            q_values,
        )

        result.loss.backward()

        for row in range(4):
            self.assertLess(ranking_q.grad[row, 0].item(), 0.0)
            self.assertGreater(ranking_q.grad[row, 1].item(), 0.0)
        self.assertTrue(torch.equal(ordinary_q.grad, torch.zeros_like(ordinary_q)))

    def test_q_gradient_streams_are_clipped_independently_and_added(self):
        first = torch.nn.Parameter(torch.zeros(2, device=device))
        second = torch.nn.Parameter(torch.zeros(1, device=device))
        first.grad = torch.tensor([3.0, 4.0], device=device)
        second.grad = torch.tensor([0.0], device=device)
        move_gradients = (
            torch.tensor([-8.0, 6.0], device=device),
            torch.tensor([0.0], device=device),
        )

        metrics = independently_clip_and_combine_q_gradients(
            (first, second),
            move_gradients,
            1.0,
        )

        expected = torch.tensor([-0.2, 1.4], device=device)
        self.assertTrue(torch.allclose(first.grad, expected, atol=1e-6))
        self.assertTrue(torch.equal(second.grad, torch.zeros_like(second.grad)))
        self.assertAlmostEqual(metrics.primary_norm_preclip, 5.0)
        self.assertAlmostEqual(metrics.primary_norm_postclip, 1.0, places=5)
        self.assertAlmostEqual(metrics.move_ranking_norm_preclip, 10.0)
        self.assertAlmostEqual(metrics.move_ranking_norm_postclip, 1.0, places=5)
        self.assertGreater(metrics.combined_norm, 1.0)
        self.assertAlmostEqual(metrics.combined_norm, math.sqrt(2.0), places=5)

    def test_huge_primary_stream_does_not_scale_small_move_ranking_stream(self):
        parameter = torch.nn.Parameter(torch.zeros(2, device=device))
        parameter.grad = torch.tensor([300.0, 400.0], device=device)
        move_gradient = torch.tensor([0.3, 0.4], device=device)

        metrics = independently_clip_and_combine_q_gradients(
            (parameter,),
            (move_gradient,),
            1.0,
        )

        self.assertAlmostEqual(metrics.primary_clip_scale, 1.0 / 500.000001)
        self.assertEqual(metrics.move_ranking_clip_scale, 1.0)
        self.assertTrue(
            torch.allclose(parameter.grad, torch.tensor([0.9, 1.2], device=device), atol=1e-6)
        )

    def test_huge_move_ranking_stream_does_not_scale_small_primary_stream(self):
        parameter = torch.nn.Parameter(torch.zeros(2, device=device))
        parameter.grad = torch.tensor([0.3, 0.4], device=device)
        move_gradient = torch.tensor([300.0, 400.0], device=device)

        metrics = independently_clip_and_combine_q_gradients(
            (parameter,),
            (move_gradient,),
            1.0,
        )

        self.assertEqual(metrics.primary_clip_scale, 1.0)
        self.assertAlmostEqual(metrics.move_ranking_clip_scale, 1.0 / 500.000001)
        self.assertTrue(
            torch.allclose(parameter.grad, torch.tensor([0.9, 1.2], device=device), atol=1e-6)
        )

    def test_zero_q_gradient_stream_is_safe_and_leaves_other_stream_normal(self):
        parameter = torch.nn.Parameter(torch.zeros(2, device=device))
        parameter.grad = torch.tensor([0.6, 0.8], device=device)

        metrics = independently_clip_and_combine_q_gradients(
            (parameter,),
            (None,),
            1.0,
        )

        self.assertTrue(torch.allclose(parameter.grad, torch.tensor([0.6, 0.8], device=device)))
        self.assertEqual(metrics.move_ranking_norm_preclip, 0.0)
        self.assertEqual(metrics.move_ranking_clip_scale, 1.0)
        self.assertIsNone(metrics.primary_move_ranking_cosine)
        self.assertFalse(torch.isnan(parameter.grad).any())

    def test_h2_h3_h4_receive_base_q_and_ranking_gradients(self):
        for depth in (2, 3, 4):
            with self.subTest(depth=depth):
                trainer = SelfPlayTrainer(
                    model=TinyDualHead().to(device),
                    config=TrainingConfig(seed=9_100 + depth),
                )
                for parameter in trainer.model.parameters():
                    torch.nn.init.zeros_(parameter)
                sample = continuation_training_decision(depth)

                trainer.optimizer.zero_grad(set_to_none=True)
                base_q, _policy, _case_a, continuation, _pointless = (
                    trainer._decision_batch_loss_components((sample,))
                )
                base_q.backward(retain_graph=True)
                self.assertGreater(base_q.item(), 0.0)
                self.assertGreater(trainer.model.q_head.bias.grad.abs().sum().item(), 0.0)

                trainer.optimizer.zero_grad(set_to_none=True)
                continuation.loss.backward()
                self.assertEqual(continuation.sample_count, 1)
                self.assertGreater(trainer.model.q_head.bias.grad.abs().sum().item(), 0.0)

    def test_h1_and_noneligible_states_keep_base_q_training(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=9_105),
        )
        for parameter in trainer.model.parameters():
            torch.nn.init.zeros_(parameter)
        ordinary = replace(tiny_training_decisions(1)[0], reward_to_go=5.0)
        samples = (
            replace(
                ordinary,
                case_a_pickup_action_groups=((0,),),
                case_a_placement_action_groups=((1,),),
            ),
            replace(ordinary, move_continuation_pickup_depth=2),
            replace(ordinary, move_continuation_pickup_depth=3),
            replace(ordinary, move_continuation_pickup_depth=4),
        )

        for label, sample in zip(
            ("holding_1", "effective_capacity", "placement_begun", "bonus_move"),
            samples,
        ):
            with self.subTest(state=label):
                trainer.optimizer.zero_grad(set_to_none=True)
                base_q, *_rest = trainer._decision_batch_loss_components((sample,))
                base_q.backward()
                self.assertGreater(base_q.item(), 0.0)
                self.assertGreater(trainer.model.q_head.bias.grad.abs().sum().item(), 0.0)

    def test_continuations_share_normal_base_q_denominator(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=9_106),
        )
        for parameter in trainer.model.parameters():
            torch.nn.init.zeros_(parameter)
        included = replace(tiny_training_decisions(1)[0], reward_to_go=5.0)
        excluded = tuple(continuation_training_decision(depth) for depth in (2, 3, 4))

        individual_losses = []
        individual_gradients = []
        for sample in (included, *excluded):
            trainer.optimizer.zero_grad(set_to_none=True)
            individual_loss, *_rest = trainer._decision_batch_loss_components((sample,))
            individual_loss.backward()
            individual_losses.append(individual_loss.detach())
            individual_gradients.append(trainer.model.q_head.bias.grad.detach().clone())

        trainer.optimizer.zero_grad(set_to_none=True)
        mixed_loss, *_rest = trainer._decision_batch_loss_components((included, *excluded))
        mixed_loss.backward()
        mixed_gradient = trainer.model.q_head.bias.grad.detach().clone()

        expected_loss = torch.stack(individual_losses).mean()
        expected_gradient = torch.stack(individual_gradients).mean(0)
        self.assertTrue(torch.allclose(mixed_loss, expected_loss))
        self.assertTrue(torch.allclose(mixed_gradient, expected_gradient))

    def test_continuation_metadata_does_not_remove_policy_training(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=9_107),
        )
        ordinary = replace(tiny_training_decisions(1)[0], reward_to_go=5.0)
        continuation_sample = replace(
            ordinary,
            move_continuation_pickup_action_groups=((0,), (1,)),
            move_continuation_placement_action_groups=((2,), (3,)),
            move_continuation_pickup_depth=2,
        )

        _ordinary_q, ordinary_policy, *_ordinary_aux = trainer._decision_batch_loss_components(
            (ordinary,)
        )
        _continuation_q, continuation_policy, *_continuation_aux = (
            trainer._decision_batch_loss_components((continuation_sample,))
        )

        self.assertTrue(torch.equal(continuation_policy, ordinary_policy))
        trainer.optimizer.zero_grad(set_to_none=True)
        continuation_policy.backward()
        self.assertGreater(trainer.model.policy_head.bias.grad.abs().sum().item(), 0.0)

    def test_move_continuation_loss_uses_best_pickup_and_best_placement(self):
        sample = replace(
            training_decision(3, 0, (0,), 0),
            move_continuation_pickup_action_groups=((0, 1), (2,)),
            move_continuation_placement_action_groups=((3,), (4, 5), (6,)),
            move_continuation_pickup_depth=2,
        )
        q_values = torch.tensor(
            [[3.0, 5.0, 6.0, 8.0, 5.0, 5.0, 6.5]],
            requires_grad=True,
        )

        result = move_continuation_family_ranking_loss(q_values, (sample,))
        semantic_pickups = torch.stack((q_values[0, :2].mean(), q_values[0, 2]))
        semantic_placements = torch.stack((q_values[0, 3], q_values[0, 4:6].mean(), q_values[0, 6]))
        expected = functional.relu(
            semantic_placements.max()
            - semantic_pickups.max()
            + MOVE_CONTINUATION_FAMILY_RANK_MARGIN
        )

        self.assertEqual(MOVE_CONTINUATION_FAMILY_RANK_MARGIN, 1.0)
        self.assertEqual(CASE_A_FAMILY_RANK_WEIGHT, 1.0)
        self.assertAlmostEqual(result.loss.item(), 3.0)
        self.assertTrue(torch.equal(result.loss, expected))
        self.assertEqual(result.sample_count, 1)
        self.assertEqual(result.violating_sample_count.item(), 1)
        self.assertEqual(result.all_pickups_above_all_placements_count.item(), 0)
        self.assertEqual(result.margin_satisfied_count.item(), 0)
        self.assertEqual(result.best_pickup_margin_satisfied_count.item(), 0)
        self.assertAlmostEqual(
            result.worst_pickup_minus_best_placement_gap_sum.item(),
            -4.0,
        )
        self.assertAlmostEqual(
            result.best_pickup_minus_best_placement_gap_sum.item(),
            -2.0,
        )
        self.assertEqual(result.depth_2_count, 1)
        self.assertEqual(result.depth_3_count, 0)
        self.assertEqual(result.depth_4_count, 0)

        result.loss.backward()
        self.assertEqual(q_values.grad[0, 0].item(), 0)
        self.assertEqual(q_values.grad[0, 1].item(), 0)
        self.assertLess(q_values.grad[0, 2].item(), 0)
        self.assertGreater(q_values.grad[0, 3].item(), 0)
        self.assertEqual(q_values.grad[0, 4].item(), 0)
        self.assertEqual(q_values.grad[0, 5].item(), 0)
        self.assertEqual(q_values.grad[0, 6].item(), 0)

    def test_move_continuation_loss_is_zero_when_best_pickup_clears_margin(self):
        sample = replace(
            training_decision(3, 0, (0,), 0),
            move_continuation_pickup_action_groups=((0,), (1, 2)),
            move_continuation_placement_action_groups=((3,), (4,)),
            move_continuation_pickup_depth=4,
        )
        q_values = torch.tensor([[5.0, -100.0, -100.0, 4.0, 3.0]], requires_grad=True)

        result = move_continuation_family_ranking_loss(q_values, (sample,))

        self.assertEqual(result.loss.item(), 0.0)
        self.assertEqual(result.best_pickup_margin_satisfied_count.item(), 1)
        self.assertEqual(result.margin_satisfied_count.item(), 0)
        self.assertEqual(result.all_pickups_above_all_placements_count.item(), 0)
        self.assertEqual(result.worst_pickup_minus_best_placement_gap_sum.item(), -104.0)
        self.assertEqual(result.best_pickup_minus_best_placement_gap_sum.item(), 1.0)

    def test_move_continuation_loss_ignores_a_poor_tail_pickup(self):
        sample = replace(
            training_decision(3, 0, (0,), 0),
            move_continuation_pickup_action_groups=((0,), (1,)),
            move_continuation_placement_action_groups=((2,),),
            move_continuation_pickup_depth=3,
        )
        first = move_continuation_family_ranking_loss(
            torch.tensor([[4.0, -100.0, 5.0]]),
            (sample,),
        )
        second = move_continuation_family_ranking_loss(
            torch.tensor([[4.0, -10_000.0, 5.0]]),
            (sample,),
        )

        self.assertEqual(first.loss.item(), 2.0)
        self.assertEqual(second.loss.item(), first.loss.item())
        self.assertNotEqual(
            first.worst_pickup_minus_best_placement_gap_sum.item(),
            second.worst_pickup_minus_best_placement_gap_sum.item(),
        )

    def test_move_continuation_loss_is_meaned_per_state_and_preserves_aliases(self):
        one_placement = replace(
            training_decision(1, 0, (0,), 0),
            move_continuation_pickup_action_groups=((0,),),
            move_continuation_placement_action_groups=((1,),),
            move_continuation_pickup_depth=2,
        )
        three_placements = replace(
            training_decision(1, 0, (0,), 0),
            move_continuation_pickup_action_groups=((0,), (4, 5)),
            move_continuation_placement_action_groups=((1, 2), (3,), (6,)),
            move_continuation_pickup_depth=3,
        )
        q_values = torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]] * 2)

        result = move_continuation_family_ranking_loss(
            q_values,
            (one_placement, three_placements),
        )

        self.assertAlmostEqual(result.loss.item(), 2.0)
        self.assertEqual(result.sample_count, 2)
        self.assertEqual(result.depth_2_count, 1)
        self.assertEqual(result.depth_3_count, 1)

    def test_vectorized_move_continuation_loss_matches_reference_and_gradients(self):
        samples = (
            replace(
                training_decision(3, 0, (0,), 0),
                move_continuation_pickup_action_groups=((0, 1), (2,)),
                move_continuation_placement_action_groups=((3,), (4, 5), (6,)),
                move_continuation_pickup_depth=2,
            ),
            training_decision(0, 0, (0,), 0),
            replace(
                training_decision(8, 0, (0,), 0),
                move_continuation_pickup_action_groups=((7,), (11,)),
                move_continuation_placement_action_groups=((8, 9, 10), (12,)),
                move_continuation_pickup_depth=4,
            ),
        )
        torch.manual_seed(9_002)
        optimized_q = torch.randn(3, 13, dtype=torch.float64, requires_grad=True)
        reference_q = optimized_q.detach().clone().requires_grad_()

        optimized = move_continuation_family_ranking_loss(optimized_q, samples)
        reference_losses = reference_move_continuation_family_ranking_losses(
            reference_q,
            samples,
        )

        self.assertTrue(
            torch.allclose(optimized.per_state_losses, reference_losses, atol=1e-12, rtol=1e-12)
        )
        self.assertTrue(
            torch.allclose(optimized.loss, reference_losses.mean(), atol=1e-12, rtol=1e-12)
        )
        optimized.loss.backward()
        reference_losses.mean().backward()
        self.assertTrue(torch.allclose(optimized_q.grad, reference_q.grad, atol=1e-12, rtol=1e-12))

    def test_vectorized_case_a_loss_matches_reference_values_and_gradients(self):
        samples = (
            replace(
                training_decision(3, 0, (0,), 0),
                case_a_pickup_action_groups=((0, 1), (2,)),
                case_a_placement_action_groups=((3,), (4, 5), (6,)),
            ),
            training_decision(0, 0, (0,), 0),
            replace(
                training_decision(8, 0, (0,), 0),
                case_a_pickup_action_groups=((7,),),
                case_a_placement_action_groups=((8, 9, 10), (11,)),
            ),
            replace(
                training_decision(4, 0, (0,), 0),
                case_a_pickup_action_groups=((0,), (1, 2)),
                case_a_placement_action_groups=((3, 4), (5,), (6, 7, 8)),
            ),
        )
        torch.manual_seed(9_001)
        optimized_q = torch.randn(4, 12, dtype=torch.float64, requires_grad=True)
        with torch.no_grad():
            optimized_q[3, 0] = optimized_q[3, 1:3].mean()
        reference_q = optimized_q.detach().clone().requires_grad_()

        optimized = case_a_family_ranking_loss(optimized_q, samples)
        reference_losses, reference_counts = reference_case_a_family_ranking_losses(
            reference_q,
            samples,
        )

        self.assertTrue(
            torch.allclose(
                optimized.per_state_losses,
                reference_losses,
                atol=1e-12,
                rtol=1e-12,
            )
        )
        self.assertTrue(
            torch.allclose(
                optimized.loss,
                reference_losses.mean(),
                atol=1e-12,
                rtol=1e-12,
            )
        )
        self.assertEqual(optimized.sample_count, len(reference_losses))
        self.assertEqual(
            optimized.violating_sample_count.item(),
            (reference_counts > 0).sum().item(),
        )
        self.assertEqual(
            optimized.violating_pair_count.item(),
            reference_counts.sum().item(),
        )

        optimized.loss.backward()
        reference_losses.mean().backward()
        self.assertTrue(
            torch.allclose(
                optimized_q.grad,
                reference_q.grad,
                atol=1e-12,
                rtol=1e-12,
            )
        )

    def test_case_a_family_loss_is_added_to_q_loss_before_policy_loss(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=8_150),
        )
        sample = replace(
            tiny_training_decisions(1)[0],
            case_a_pickup_action_groups=((0,),),
            case_a_placement_action_groups=((1,), (2, 3)),
        )

        (
            base_q_loss,
            policy_loss,
            case_a_result,
            _continuation_result,
            _pointless_final_result,
        ) = trainer._decision_batch_loss_components((sample,))
        q_loss, actual_policy_loss, total_loss = trainer._decision_batch_losses((sample,))

        self.assertTrue(
            torch.allclose(
                q_loss,
                base_q_loss + CASE_A_FAMILY_RANK_WEIGHT * case_a_result.loss,
            )
        )
        self.assertTrue(torch.allclose(actual_policy_loss, policy_loss))
        self.assertTrue(
            torch.allclose(
                total_loss,
                q_loss + trainer.config.policy_loss_weight * policy_loss,
            )
        )

    def test_case_a_metadata_does_not_change_base_q_or_policy_losses(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=8_151),
        )
        ordinary = tiny_training_decisions(1)[0]
        case_a = replace(
            ordinary,
            case_a_pickup_action_groups=((0,),),
            case_a_placement_action_groups=((1,), (2, 3)),
        )

        (
            ordinary_q_loss,
            ordinary_policy_loss,
            _ordinary_case_a,
            _ordinary_continuation,
            _ordinary_pointless_final,
        ) = trainer._decision_batch_loss_components((ordinary,))
        (
            case_a_q_loss,
            case_a_policy_loss,
            _case_a,
            _case_a_continuation,
            _case_a_pointless_final,
        ) = trainer._decision_batch_loss_components((case_a,))

        self.assertTrue(torch.equal(ordinary_q_loss, case_a_q_loss))
        self.assertTrue(torch.equal(ordinary_policy_loss, case_a_policy_loss))

    def test_move_continuation_loss_keeps_the_same_ranking_coefficient(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=8_152),
        )
        sample = replace(
            tiny_training_decisions(1)[0],
            move_continuation_pickup_action_groups=((0,), (1,)),
            move_continuation_placement_action_groups=((2,), (3,)),
            move_continuation_pickup_depth=2,
        )

        (
            base_q_loss,
            policy_loss,
            case_a_result,
            continuation_result,
            pointless_final_result,
        ) = trainer._decision_batch_loss_components((sample,))
        q_loss, actual_policy_loss, total_loss = trainer._decision_batch_losses((sample,))

        self.assertEqual(case_a_result.sample_count, 0)
        self.assertEqual(pointless_final_result.sample_count, 0)
        self.assertEqual(continuation_result.sample_count, 1)
        self.assertTrue(
            torch.allclose(
                q_loss,
                base_q_loss + CASE_A_FAMILY_RANK_WEIGHT * continuation_result.loss,
            )
        )
        self.assertTrue(torch.allclose(actual_policy_loss, policy_loss))
        self.assertTrue(
            torch.allclose(
                total_loss,
                q_loss + trainer.config.policy_loss_weight * policy_loss,
            )
        )

    def test_pickup_depth_families_form_one_depth_weighted_auxiliary(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=8_154),
        )
        first, second = tiny_training_decisions(2)
        samples = (
            replace(
                first,
                case_a_pickup_action_groups=((0,),),
                case_a_placement_action_groups=((1,),),
            ),
            replace(
                second,
                move_continuation_pickup_action_groups=((0,), (1,)),
                move_continuation_placement_action_groups=((2,), (3,)),
                move_continuation_pickup_depth=3,
            ),
        )

        base_q, policy, case_a, continuation, pointless = trainer._decision_batch_loss_components(
            samples
        )
        q_loss, actual_policy, total = trainer._decision_batch_losses(samples)
        combined = combined_move_pickup_ranking_loss(case_a, continuation, base_q)

        self.assertEqual(case_a.sample_count, 1)
        self.assertEqual(continuation.sample_count, 1)
        self.assertEqual(pointless.sample_count, 0)
        self.assertTrue(torch.allclose(q_loss, base_q + CASE_A_FAMILY_RANK_WEIGHT * combined.loss))
        self.assertTrue(torch.equal(actual_policy, policy))
        self.assertTrue(torch.allclose(total, q_loss + trainer.config.policy_loss_weight * policy))

    def test_multi_piece_move_has_no_utilization_target(self):
        self.assertIsNone(
            single_piece_move_utilization_target(
                2,
                immediate_q_undo=False,
                legal_pickups_at_start=4,
            )
        )

    def test_single_piece_move_with_only_one_legal_piece_targets_pickup(self):
        role = single_piece_move_utilization_target(
            1,
            immediate_q_undo=False,
            legal_pickups_at_start=1,
        )
        decisions = [
            training_decision(1, 0, (300,), 300, movement_workflow_id=7),
            training_decision(2, 0, (0,), 0, movement_workflow_id=7),
        ]

        set_single_piece_move_utilization_target(
            decisions,
            7,
            MOVE1_UTILIZATION_LOCAL_TARGET,
            target_role=role,
        )
        completed = assign_training_targets(decisions, (0,), gamma=1.0)

        self.assertEqual(role, "initial_pickup")
        self.assertEqual([item.reward_to_go for item in completed], [-500, 0])
        self.assertEqual(decisions[0].local_training_adjustment, 0)
        self.assertEqual(decisions[0].local_training_target, -500)
        self.assertEqual(decisions[1].local_training_adjustment, 0)
        self.assertEqual(decisions[0].move1_utilization_penalty_role, "initial_pickup")

    def test_immediate_q_undo_does_not_receive_move_utilization_target(self):
        selections = (
            MoveSelectionTelemetry("initial_pickup", True, 8),
            MoveSelectionTelemetry("final_placement", False, 1),
        )
        role = single_piece_move_utilization_target(
            1,
            immediate_q_undo=is_immediate_one_piece_q_undo(-1000, selections),
            legal_pickups_at_start=3,
        )
        decisions = [
            training_decision(1, 0, (0,), 0, movement_workflow_id=7),
            training_decision(2, 0, (250,), 250, movement_workflow_id=7),
        ]
        completed = assign_training_targets(decisions, (0,), gamma=1.0)

        self.assertIsNone(role)
        self.assertEqual([item.reward_to_go for item in completed], [0, 250])
        self.assertEqual(decisions[1].local_training_adjustment, 0)
        self.assertIsNone(decisions[1].move1_utilization_penalty_role)

    def test_single_piece_utilization_rule_is_not_applied_to_permanent_move_workflow(self):
        decisions = [
            training_decision(1, 0, (0,), 0, movement_workflow_id=9),
            training_decision(2, 0, (200,), 200, movement_workflow_id=9),
        ]

        completed = assign_training_targets(decisions, (0,), gamma=1.0)

        self.assertEqual([item.reward_to_go for item in completed], [0, 200])
        self.assertTrue(all(item.local_training_adjustment == 0 for item in decisions))

    def test_move1_telemetry_counts_only_hard_targets_present_in_final_targets(self):
        metrics = MovementBehaviorMetrics()
        applied = replace(
            training_decision(1, 0, (0,), 0),
            local_training_target=-500,
            move1_utilization_penalty_role="first_placement",
            reward_to_go=-500,
        )
        overridden = replace(
            training_decision(2, 0, (0,), 0),
            local_training_target=-1500,
            move1_utilization_penalty_role="initial_pickup",
            reward_to_go=-1500,
        )

        record_applied_move1_utilization_penalties(metrics, (applied, overridden))

        self.assertEqual(metrics.move1_utilization_penalties_applied, 1)
        self.assertEqual(metrics.move1_penalties_on_placement, 1)
        self.assertEqual(metrics.move1_penalties_on_single_available_initiation, 0)

    def test_case_b_move1_hard_target_is_prioritized_and_passed_to_q_loss(self):
        base = tiny_training_decisions(20)
        pickup = replace(
            base[5],
            movement_workflow_id=7,
            reward_to_go=-500,
            local_training_target=-500,
            move1_utilization_penalty_role="initial_pickup",
        )
        placement = replace(
            base[6],
            movement_workflow_id=7,
            immediate_reward=300,
            reward_to_go=300,
        )
        decisions = (*base[:5], pickup, placement, *base[7:])
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(
                seed=8_201,
                normal_max_training_decisions=6,
                decision_batch_size=2,
            ),
        )
        batches = trainer._training_batches(decisions, max_training_decisions=6)
        sampled = tuple(decision for batch in batches for decision in batch)

        self.assertTrue(any(decision is pickup for decision in sampled))
        self.assertTrue(any(decision is placement for decision in sampled))

        for parameter in trainer.model.parameters():
            parameter.data.zero_()
        q_loss, _policy_loss, _total_loss = trainer._decision_batch_losses((pickup,))

        self.assertEqual(pickup.reward_to_go, -500)
        self.assertEqual(pickup.local_training_target, -500)
        self.assertAlmostEqual(q_loss.item(), 500.0**2 / 2000.0, places=5)

    def test_move_capacity_utilization_uses_effective_available_capacity(self):
        metrics = MovementBehaviorMetrics()

        # Move4 with one movable piece: full use, not an avoidable Move1.
        record_move_capacity_utilization(metrics, 4, 1, 1)
        # Move4 with three movable pieces: effective capacity 3, moved only two.
        record_move_capacity_utilization(metrics, 4, 3, 2)
        # Move5 with four movable pieces: effective capacity 4, moved all four.
        record_move_capacity_utilization(metrics, 5, 4, 4)
        # Move3 with three movable pieces: effective capacity 3, avoidable Move1.
        record_move_capacity_utilization(metrics, 3, 3, 1)

        self.assertEqual(metrics.normal_move_nominal_capacity_total, 16)
        self.assertEqual(metrics.normal_move_movable_pieces_available_total, 11)
        self.assertEqual(metrics.normal_move_effective_capacity_total, 11)
        self.assertEqual(metrics.normal_move_pieces_moved_total, 8)
        self.assertEqual(metrics.normal_move_unused_capacity_total, 3)
        self.assertEqual(metrics.single_piece_moves, 2)
        self.assertEqual(metrics.single_piece_moves_with_multiple_available, 1)
        self.assertEqual(metrics.full_effective_capacity_moves, 2)
        self.assertEqual(metrics.under_effective_capacity_moves, 2)
        self.assertEqual(metrics.normal_move_effective_capacity_1_moves, 1)
        self.assertEqual(metrics.normal_move_effective_capacity_3_moves, 2)
        self.assertEqual(metrics.normal_move_effective_capacity_4_moves, 1)
        self.assertEqual(metrics.normal_move_capacity_1_moved_1, 1)
        self.assertEqual(metrics.normal_move_capacity_3_moved_1, 1)
        self.assertEqual(metrics.normal_move_capacity_3_moved_2, 1)
        self.assertEqual(metrics.normal_move_capacity_4_moved_4, 1)

    def test_move_capacity_matrix_counts_every_effective_capacity_and_completion_depth(self):
        metrics = MovementBehaviorMetrics()

        for effective_capacity in range(1, 6):
            for pieces_moved in range(1, effective_capacity + 1):
                record_move_capacity_utilization(
                    metrics,
                    nominal_capacity=5,
                    available_pieces=effective_capacity,
                    pieces_moved=pieces_moved,
                )

        for effective_capacity in range(1, 6):
            self.assertEqual(
                getattr(metrics, f"normal_move_effective_capacity_{effective_capacity}_moves"),
                effective_capacity,
            )
            for pieces_moved in range(1, effective_capacity + 1):
                self.assertEqual(
                    getattr(
                        metrics,
                        f"normal_move_capacity_{effective_capacity}_moved_{pieces_moved}",
                    ),
                    1,
                )

    def test_consecutive_move1_telemetry_tracks_pairs_capacity_and_avoidable_action(self):
        metrics = MovementBehaviorMetrics()
        previous = None
        for capacity, pickup, next_pickup in (
            (2, 10, 11),
            (3, 11, 12),
            (4, 12, 13),
            (5, 13, 14),
            (2, 14, 15),
        ):
            previous = update_consecutive_move1_telemetry(
                metrics,
                previous,
                normal_move_completed=True,
                pieces_moved=1,
                nominal_capacity=capacity,
                initial_pickup_post_slot=pickup,
                additional_pickup_post_slots={next_pickup},
            )

        self.assertEqual(metrics.consecutive_move1_pairs, 4)
        self.assertEqual(metrics.consecutive_move1_pairs_with_multiple_available, 4)
        self.assertEqual(metrics.consecutive_move1_pairs_move2_capacity, 1)
        self.assertEqual(metrics.consecutive_move1_pairs_move3_capacity, 1)
        self.assertEqual(metrics.consecutive_move1_pairs_move4_capacity, 1)
        self.assertEqual(metrics.consecutive_move1_pairs_move5_capacity, 1)
        self.assertEqual(metrics.avoidable_extra_move_actions, 4)

    def test_avoidable_extra_move_requires_second_pickup_to_match_prior_legal_pickup(self):
        metrics = MovementBehaviorMetrics()
        previous = Move1CompletionTelemetry(4, 2, frozenset({7, 8}))

        update_consecutive_move1_telemetry(
            metrics,
            previous,
            normal_move_completed=True,
            pieces_moved=1,
            nominal_capacity=4,
            initial_pickup_post_slot=9,
            additional_pickup_post_slots=(),
        )

        self.assertEqual(metrics.consecutive_move1_pairs, 1)
        self.assertEqual(metrics.consecutive_move1_pairs_with_multiple_available, 1)
        self.assertEqual(metrics.avoidable_extra_move_actions, 0)

    def test_non_move_or_multi_piece_action_breaks_move1_pair_tracking(self):
        metrics = MovementBehaviorMetrics()
        previous = Move1CompletionTelemetry(4, 2, frozenset({7}))

        after_non_move = update_consecutive_move1_telemetry(
            metrics,
            previous,
            normal_move_completed=False,
            pieces_moved=0,
            nominal_capacity=0,
            initial_pickup_post_slot=0,
            additional_pickup_post_slots=(),
        )
        after_move2 = update_consecutive_move1_telemetry(
            metrics,
            previous,
            normal_move_completed=True,
            pieces_moved=2,
            nominal_capacity=4,
            initial_pickup_post_slot=7,
            additional_pickup_post_slots=(),
        )

        self.assertIsNone(after_non_move)
        self.assertIsNone(after_move2)
        self.assertEqual(metrics.consecutive_move1_pairs, 0)

    def test_single_piece_route_creation_and_next_claim_conversion_are_counted(self):
        metrics = MovementBehaviorMetrics()
        record_move_route_creation(metrics, 1, frozenset({4}))
        pending, converted = update_single_piece_move_claim_routes(
            frozenset(),
            action=PostInteraction(0, PieceShape.TRADER),
            turn_phase=TurnPhase.MOVE_PIECES,
            normal_move_completed=True,
            pieces_moved=1,
            newly_completed_routes=frozenset({4}),
        )
        pending, converted = update_single_piece_move_claim_routes(
            pending,
            action=RouteInteraction(4, 0),
            turn_phase=TurnPhase.ACTIONS,
            normal_move_completed=False,
            pieces_moved=0,
        )
        metrics.single_piece_move_claim_conversions += int(converted)

        self.assertEqual(metrics.moves_creating_claimable_route, 1)
        self.assertEqual(metrics.single_piece_moves_creating_claimable_route, 1)
        self.assertEqual(metrics.single_piece_move_claim_conversions, 1)
        self.assertEqual(pending, frozenset())

        record_move_route_creation(metrics, 2, frozenset({7}))
        self.assertEqual(metrics.moves_creating_claimable_route, 2)
        self.assertEqual(metrics.single_piece_moves_creating_claimable_route, 1)

    def test_completed_game_reason_reports_authoritative_end_conditions(self):
        game = mock.Mock()
        game.players = [mock.Mock(score=20), mock.Mock(score=12)]
        game.bonus_pool_exhausted_during_claim = True
        game.current_full_cities_count = 10
        game.selected_map.max_full_cities = 10

        self.assertEqual(
            completed_game_reason(game),
            "20_points+bonus_markers_exhausted+full_cities",
        )

    def test_completed_game_reason_reports_each_condition_individually(self):
        game = mock.Mock()
        game.players = [mock.Mock(score=19)]
        game.bonus_pool_exhausted_during_claim = False
        game.current_full_cities_count = 9
        game.selected_map.max_full_cities = 10

        game.players[0].score = 20
        self.assertEqual(completed_game_reason(game), "20_points")
        game.players[0].score = 19
        game.bonus_pool_exhausted_during_claim = True
        self.assertEqual(completed_game_reason(game), "bonus_markers_exhausted")
        game.bonus_pool_exhausted_during_claim = False
        game.current_full_cities_count = 10
        self.assertEqual(completed_game_reason(game), "full_cities")

    def test_valuable_completed_routes_include_marker_upgrade_and_two_point_routes(self):
        player = mock.Mock()
        player.actions = 2
        city1 = mock.Mock(upgrade_city_type=[], determine_controller=lambda: None)
        city2 = mock.Mock(upgrade_city_type=[], determine_controller=lambda: None)
        route = mock.Mock(
            posts=(),
            cities=(city1, city2),
            bonus_marker=object(),
            permanent_bonus_marker=None,
        )
        route.is_controlled_by.return_value = True
        game = mock.Mock(
            selected_map=mock.Mock(routes=(route,), east_west_cities=("A", "B")),
            players_who_completed_east_west={player},
        )

        self.assertEqual(valuable_completed_route_slots(game, player), {0})

        route.bonus_marker = None
        city1.upgrade_city_type = ["Actions"]
        self.assertEqual(valuable_completed_route_slots(game, player), {0})

        city1.upgrade_city_type = []
        city1.determine_controller = lambda: player
        city2.determine_controller = lambda: player
        self.assertEqual(valuable_completed_route_slots(game, player), {0})

    def test_full_validation_runs_periodically_and_at_workflow_boundaries(self):
        game = mock.Mock(turn_number=4, turn_phase=TurnPhase.ACTIONS, game_end=False)
        self.assertFalse(should_fully_validate(1, 50, 4, TurnPhase.ACTIONS, game))
        self.assertTrue(should_fully_validate(50, 50, 4, TurnPhase.ACTIONS, game))
        self.assertTrue(should_fully_validate(1, 50, 3, TurnPhase.ACTIONS, game))
        self.assertTrue(should_fully_validate(1, 50, 4, TurnPhase.DISPLACEMENT, game))

    @staticmethod
    def trainer_config(seed=124):
        return TrainingConfig(
            learning_rate=0.0001,
            max_actions=100,
            disable_move_action=True,
            move_general_stock_threshold=0,
            seed=seed,
        )

    def trainer(self, seed=124):
        return SelfPlayTrainer(config=self.trainer_config(seed))

    def test_move_filter_leaves_the_winning_route_interaction(self):
        game = load_game(STATE)

        mask = training_action_mask(game, disable_move_action=True, move_general_stock_threshold=0)

        self.assertEqual(mask.numel(), ACTION_SPACE_SIZE)
        legal_indices = mask.nonzero(as_tuple=False).flatten().tolist()
        self.assertTrue(legal_indices)
        self.assertTrue(
            all(
                isinstance(DEFAULT_ACTION_CODEC.decode(index), RouteInteraction)
                for index in legal_indices
            )
        )

    def test_training_mask_reuses_observation_mask(self):
        game = mock.Mock()
        game.ai_action_mask.side_effect = AssertionError("legality was recalculated")
        base_mask = torch.zeros(ACTION_SPACE_SIZE, dtype=torch.uint8)
        base_mask[285] = 1

        mask = training_action_mask(
            game,
            disable_move_action=False,
            base_mask=base_mask,
        )

        self.assertEqual(mask.nonzero(as_tuple=False).flatten().tolist(), [285])
        game.ai_action_mask.assert_not_called()

    def test_route_claim_penalizes_opponent_points_given(self):
        adjusted = apply_opponent_route_score_penalty(
            (200.0, -100.0, 100.0),
            action=RouteInteraction(0, 0),
            turn_phase=TurnPhase.ACTIONS,
            acting_player_index=0,
            projected_reward_deltas=(200.0, -100.0, 100.0),
        )

        self.assertEqual(adjusted, (100.0, -100.0, 100.0))

    def test_route_completion_adds_small_incentive_before_opponent_costs(self):
        action = RouteInteraction(0, 0)
        rewarded = apply_route_completion_reward(
            (0.0, 0.0, 100.0),
            action=action,
            turn_phase=TurnPhase.ACTIONS,
            acting_player_index=0,
        )
        adjusted = apply_opponent_route_score_penalty(
            rewarded,
            action=action,
            turn_phase=TurnPhase.ACTIONS,
            acting_player_index=0,
            projected_reward_deltas=(0.0, 0.0, 100.0),
        )

        self.assertEqual(rewarded, (50.0, 0.0, 100.0))
        self.assertEqual(adjusted, (-50.0, 0.0, 100.0))

    def test_non_route_action_does_not_penalize_opponent_score_changes(self):
        original = (100.0, 100.0, 200.0)

        adjusted = apply_opponent_route_score_penalty(
            original,
            action=PostInteraction(0, "square"),
            turn_phase=TurnPhase.ACTIONS,
            acting_player_index=0,
            projected_reward_deltas=(100.0, 100.0, 200.0),
        )

        self.assertEqual(adjusted, original)

    def test_full_income_has_no_efficiency_penalty(self):
        for capacity in (3, 5, 7):
            with self.subTest(capacity=capacity):
                self.assertEqual(income_efficiency_penalty(capacity, capacity, 100), 0)

    def test_partial_income_penalty_is_proportional(self):
        examples = (
            (3, 2, -100 / 3),
            (3, 1, -200 / 3),
            (5, 4, -20),
            (5, 2, -60),
            (7, 6, -100 / 7),
            (7, 3, -400 / 7),
        )
        for capacity, received, expected in examples:
            with self.subTest(capacity=capacity, received=received):
                self.assertAlmostEqual(income_efficiency_penalty(capacity, received, 100), expected)
        self.assertLess(
            income_efficiency_penalty(3, 1, 100),
            income_efficiency_penalty(3, 2, 100),
        )

    def test_bank_all_has_no_efficiency_penalty(self):
        self.assertEqual(income_efficiency_penalty(50, 1, 100), 0)

    def test_income_penalty_scale_is_configurable(self):
        self.assertEqual(income_efficiency_penalty(5, 2, 50), -30)
        self.assertEqual(income_efficiency_penalty(5, 2, 0), 0)

    def test_income_penalty_changes_only_its_acting_players_reward(self):
        original = (100.0, 200.0, 300.0)
        adjusted = apply_income_efficiency_penalty(
            original,
            action=IncomeInteraction(0),
            turn_phase=TurnPhase.ACTIONS,
            acting_player_index=1,
            bank_capacity=5,
            pieces_received=2,
            scale=100,
        )

        self.assertEqual(adjusted, (100.0, 140.0, 300.0))
        self.assertEqual(original, (100.0, 200.0, 300.0))
        self.assertEqual(
            apply_income_efficiency_penalty(
                original,
                action=PostInteraction(0, "square"),
                turn_phase=TurnPhase.ACTIONS,
                acting_player_index=1,
                bank_capacity=5,
                pieces_received=2,
                scale=100,
            ),
            original,
        )
        self.assertEqual(
            apply_income_efficiency_penalty(
                original,
                action=IncomeInteraction(0),
                turn_phase=TurnPhase.TRIBUTE_INCOME_RESPONSE,
                acting_player_index=1,
                bank_capacity=5,
                pieces_received=2,
                scale=100,
            ),
            original,
        )

    def test_move_filter_allows_moves_when_only_moves_exist(self):
        class Player:
            pass

        class Post:
            def __init__(self, owner):
                self.owner = owner
                self.required_shape = None
                self.region = None

            def is_owned(self):
                return self.owner is not None

        class Route:
            def __init__(self, posts):
                self.posts = posts

        class Game:
            def __init__(self, active_player, mask):
                self.players = [Player()]
                self.active_player = active_player
                self.turn_phase = TurnPhase.ACTIONS
                self.selected_map = type("Map", (), {"routes": [Route([Post(self.players[0])])]})()
                self._mask = mask

            @property
            def current_player(self):
                return self.players[self.active_player]

            def ai_action_mask(self):
                return self._mask

        base_mask = [False] * ACTION_SPACE_SIZE
        base_mask[0] = True
        base_mask[MAX_POSTS] = True
        game = Game(active_player=0, mask=base_mask)

        mask = training_action_mask(game, disable_move_action=True)

        self.assertEqual(mask.nonzero(as_tuple=False).flatten().tolist(), [0, MAX_POSTS])

    def test_move_filter_allows_moves_with_fewer_than_three_general_stock_pieces(self):
        game = load_game(STATE)
        player = game.current_player
        player.general_stock_squares = 1
        player.general_stock_circles = 1
        owned_post = next(
            post
            for route in game.selected_map.routes
            for post in route.posts
            if post.owner == player
        )
        post_slot = next(
            index
            for index, post in enumerate(
                post for route in game.selected_map.routes for post in route.posts
            )
            if post is owned_post
        )

        mask = training_action_mask(game, disable_move_action=True)

        self.assertTrue(mask[post_slot] or mask[MAX_POSTS + post_slot])

    def test_normal_move_efficiency_penalties(self):
        self.assertEqual(MOVE1_UTILIZATION_LOCAL_TARGET, -500)
        self.assertEqual(movement_efficiency_penalty(1, 2), 0)
        self.assertEqual(movement_efficiency_penalty(1, 5), 0)
        self.assertEqual(movement_efficiency_penalty(2, 2), 0)
        self.assertEqual(movement_efficiency_penalty(2, 3), -100)
        self.assertEqual(movement_efficiency_penalty(2, 5), -100)
        self.assertEqual(movement_efficiency_penalty(3, 5), 0)
        self.assertEqual(movement_efficiency_penalty(4, 5), 0)

    def test_consecutive_move_penalties_follow_book_capacity(self):
        self.assertEqual(consecutive_move_penalty(2, 1), 0)
        self.assertEqual(consecutive_move_penalty(2, 2), 0)
        self.assertEqual(consecutive_move_penalty(2, 3), -1500)
        self.assertEqual(consecutive_move_penalty(3, 3), -1500)
        self.assertEqual(consecutive_move_penalty(4, 1), 0)
        self.assertEqual(consecutive_move_penalty(4, 2), -200)
        self.assertEqual(consecutive_move_penalty(4, 3), -1500)
        self.assertEqual(consecutive_move_penalty(4, 4), -1500)
        self.assertEqual(consecutive_move_penalty(5, 3), -1500)

    def test_normal_move_tracking_uses_the_held_piece_phase(self):
        player = type("Player", (), {"holding_pieces": [("square", None, None)]})()

        self.assertTrue(_is_normal_move_in_progress(TurnPhase.MOVE_PIECES, player))
        self.assertFalse(_is_normal_move_in_progress(TurnPhase.ACTIONS, player))
        self.assertFalse(_is_normal_move_in_progress(TurnPhase.BONUS_MARKER_CHOICE, player))

    def test_pointless_movement_type_requires_an_unchanged_board(self):
        blue = object()
        green = object()
        first_post = mock.Mock(owner=blue, owner_piece_shape="square")
        second_post = mock.Mock(owner=blue, owner_piece_shape="square")

        self.assertEqual(
            pointless_movement_type(
                [(first_post, blue, "square")],
                [first_post],
            ),
            "exact_restoration",
        )
        self.assertEqual(
            pointless_movement_type(
                [(first_post, blue, "square"), (second_post, blue, "square")],
                [second_post, first_post],
            ),
            "exact_restoration",
        )
        first_post.owner_piece_shape = "circle"
        second_post.owner_piece_shape = "square"
        self.assertEqual(
            pointless_movement_type(
                [(first_post, blue, "square"), (second_post, blue, "circle")],
                [second_post, first_post],
            ),
            None,
        )
        first_post.owner = green
        first_post.owner_piece_shape = "square"
        second_post.owner = blue
        self.assertEqual(
            pointless_movement_type(
                [(first_post, blue, "square"), (second_post, green, "square")],
                [second_post, first_post],
            ),
            None,
        )
        third_post = mock.Mock(owner=blue, owner_piece_shape="square")
        self.assertEqual(
            pointless_movement_type(
                [(first_post, blue, "square")],
                [third_post],
            ),
            None,
        )

    def test_pointless_movement_type_treats_land_route_posts_as_equivalent(self):
        blue = object()
        land_route = mock.Mock(required_circles=0)
        other_route = mock.Mock(required_circles=0)
        maritime_route = mock.Mock(required_circles=1)
        land_origin = mock.Mock(owner=None, owner_piece_shape=None)
        land_destination = mock.Mock(owner=blue, owner_piece_shape="square")
        other_destination = mock.Mock(owner=blue, owner_piece_shape="square")
        maritime_origin = mock.Mock(owner=None, owner_piece_shape=None)
        maritime_destination = mock.Mock(owner=blue, owner_piece_shape="square")
        post_routes = {
            land_origin: land_route,
            land_destination: land_route,
            other_destination: other_route,
            maritime_origin: maritime_route,
            maritime_destination: maritime_route,
        }

        self.assertEqual(
            pointless_movement_type(
                [(land_origin, blue, "square")],
                [land_destination],
                post_routes,
            ),
            "equivalent_rearrangement",
        )
        self.assertEqual(
            pointless_movement_type(
                [(land_origin, blue, "square")],
                [other_destination],
                post_routes,
            ),
            None,
        )
        self.assertEqual(
            pointless_movement_type(
                [(maritime_origin, blue, "square")],
                [maritime_destination],
                post_routes,
            ),
            None,
        )

    def test_pointless_movement_type_distinguishes_exact_restoration(self):
        owner = object()
        origin = mock.Mock(owner=owner, owner_piece_shape="square")

        self.assertEqual(
            pointless_movement_type([(origin, owner, "square")], [origin]),
            "exact_restoration",
        )

    def test_route_equivalence_distinguishes_distinct_piece_swaps(self):
        blue = object()
        green = object()
        land_route = mock.Mock(required_circles=0)
        first_post = mock.Mock(owner=blue, owner_piece_shape="circle")
        second_post = mock.Mock(owner=blue, owner_piece_shape="square")
        post_routes = {first_post: land_route, second_post: land_route}

        self.assertEqual(
            pointless_movement_type(
                [(first_post, blue, "square"), (second_post, blue, "circle")],
                [first_post, second_post],
                post_routes,
            ),
            None,
        )

        first_post.owner = green
        first_post.owner_piece_shape = "square"
        second_post.owner = blue
        second_post.owner_piece_shape = "square"
        self.assertEqual(
            pointless_movement_type(
                [(first_post, blue, "square"), (second_post, green, "square")],
                [first_post, second_post],
                post_routes,
            ),
            None,
        )

        first_post.owner = blue
        first_post.owner_piece_shape = "square"
        second_post.owner = blue
        second_post.owner_piece_shape = "circle"
        self.assertEqual(
            pointless_movement_type(
                [(first_post, blue, "square"), (second_post, blue, "circle")],
                [first_post, second_post],
                post_routes,
            ),
            "exact_restoration",
        )

    def test_pointless_final_placement_groups_find_exact_and_nonpointless_finishes(self):
        owner = object()
        origin_route = mock.Mock(required_circles=0)
        other_route = mock.Mock(required_circles=0)
        first_origin = mock.Mock(owner=owner, owner_piece_shape="square")
        first_origin.is_owned.side_effect = lambda: first_origin.owner is not None
        final_origin = mock.Mock(owner=None, owner_piece_shape=None)
        final_origin.is_owned.side_effect = lambda: final_origin.owner is not None
        same_route_alias = mock.Mock(owner=None, owner_piece_shape=None)
        same_route_alias.is_owned.side_effect = lambda: same_route_alias.owner is not None
        nonpointless = mock.Mock(owner=None, owner_piece_shape=None)
        nonpointless.is_owned.side_effect = lambda: nonpointless.owner is not None
        contexts = (
            (0, origin_route, first_origin),
            (0, origin_route, final_origin),
            (0, origin_route, same_route_alias),
            (1, other_route, nonpointless),
        )
        post_routes = {post: route for _slot, route, post in contexts}
        exact_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(1, PieceShape.TRADER))
        alias_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(2, PieceShape.TRADER))
        alternative_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(3, PieceShape.TRADER))

        selected, alternatives, selected_type = pointless_final_placement_action_groups(
            (
                (first_origin, owner, "square"),
                (final_origin, owner, "square"),
            ),
            (first_origin,),
            post_routes,
            contexts,
            ((exact_action, alias_action), (alternative_action,)),
            exact_action,
        )

        self.assertEqual(selected, (exact_action, alias_action))
        self.assertEqual(alternatives, ((alternative_action,),))
        self.assertEqual(selected_type, "exact_restoration")

    def test_pointless_final_placement_preserves_unrelated_snapshot_restoration(self):
        owner = object()
        origin = mock.Mock(owner=owner, owner_piece_shape="square")
        unrelated = mock.Mock(owner=None, owner_piece_shape=None)
        restored = mock.Mock(owner=None, owner_piece_shape=None)
        posts = (origin, unrelated, restored)
        routes = tuple(mock.Mock(required_circles=0, posts=[post]) for post in posts)
        for post in posts:
            post.is_owned.side_effect = lambda post=post: post.owner is not None
        contexts = tuple(
            (index, route, post) for index, (route, post) in enumerate(zip(routes, posts))
        )
        post_routes = dict(zip(posts, routes))
        route_indices = {post: index for index, post in enumerate(posts)}
        snapshot = (((owner, "square"),), ((None, None),), ((owner, "square"),))
        unrelated_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(1, PieceShape.TRADER))
        restoration_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(2, PieceShape.TRADER))

        def classify(*, original_snapshot=snapshot, indices=route_indices, groups=None):
            if groups is None:
                groups = ((unrelated_action,), (restoration_action,))
            return pointless_final_placement_action_groups(
                ((origin, owner, "square"),),
                (),
                post_routes,
                contexts,
                groups,
                restoration_action,
                snapshot=original_snapshot,
                post_route_indices=indices,
            )

        self.assertEqual(
            classify(),
            ((restoration_action,), ((unrelated_action,),), "exact_restoration"),
        )
        self.assertIsNone(
            _predicted_pointless_final_placement_type(
                ((origin, owner, "square"),),
                (),
                post_routes,
                unrelated,
                "square",
                snapshot=snapshot,
                post_route_indices=route_indices,
            )
        )
        self.assertEqual(
            _predicted_pointless_final_placement_type(
                ((origin, owner, "square"),),
                (),
                post_routes,
                restored,
                "square",
                snapshot=snapshot,
                post_route_indices=route_indices,
            ),
            "exact_restoration",
        )
        self.assertEqual(
            classify(groups=((unrelated_action, restoration_action),)),
            ((unrelated_action, restoration_action), (), "exact_restoration"),
        )
        self.assertEqual(
            classify(indices=None),
            ((restoration_action,), ((unrelated_action,), (restoration_action,)), None),
        )
        incomplete = {origin: 0, unrelated: 1}
        with self.assertRaises(KeyError):
            classify(indices=incomplete)

    def test_pointless_final_placement_groups_find_equivalent_land_restoration(self):
        owner = object()
        origin_route = mock.Mock(required_circles=0)
        other_route = mock.Mock(required_circles=0)
        origin = mock.Mock(owner=None, owner_piece_shape=None)
        origin.is_owned.side_effect = lambda: origin.owner is not None
        equivalent = mock.Mock(owner=None, owner_piece_shape=None)
        equivalent.is_owned.side_effect = lambda: equivalent.owner is not None
        nonpointless = mock.Mock(owner=None, owner_piece_shape=None)
        nonpointless.is_owned.side_effect = lambda: nonpointless.owner is not None
        contexts = (
            (0, origin_route, origin),
            (0, origin_route, equivalent),
            (1, other_route, nonpointless),
        )
        post_routes = {post: route for _slot, route, post in contexts}
        equivalent_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(1, PieceShape.TRADER))
        alternative_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(2, PieceShape.TRADER))

        selected, alternatives, selected_type = pointless_final_placement_action_groups(
            ((origin, owner, "square"),),
            (),
            post_routes,
            contexts,
            ((equivalent_action,), (alternative_action,)),
            equivalent_action,
        )

        self.assertEqual(selected, (equivalent_action,))
        self.assertEqual(alternatives, ((alternative_action,),))
        self.assertEqual(selected_type, "equivalent_rearrangement")

    def test_pointless_final_placement_groups_allow_no_nonpointless_alternative(self):
        owner = object()
        route = mock.Mock(required_circles=0)
        origin = mock.Mock(owner=None, owner_piece_shape=None)
        origin.is_owned.side_effect = lambda: origin.owner is not None
        contexts = ((0, route, origin),)
        action = DEFAULT_ACTION_CODEC.encode(PostInteraction(0, PieceShape.TRADER))

        selected, alternatives, selected_type = pointless_final_placement_action_groups(
            ((origin, owner, "square"),),
            (),
            {origin: route},
            contexts,
            ((action,),),
            action,
        )

        self.assertEqual(selected, (action,))
        self.assertEqual(alternatives, ())
        self.assertEqual(selected_type, "exact_restoration")

    def test_pointless_final_placement_does_not_split_mixed_semantic_alias_group(self):
        owner = object()
        origin_route = mock.Mock(required_circles=0)
        other_route = mock.Mock(required_circles=0)
        first_origin = mock.Mock(owner=owner, owner_piece_shape="circle")
        first_origin.is_owned.side_effect = lambda: first_origin.owner is not None
        final_origin = mock.Mock(owner=None, owner_piece_shape=None)
        final_origin.is_owned.side_effect = lambda: final_origin.owner is not None
        same_route_alias = mock.Mock(owner=None, owner_piece_shape=None)
        same_route_alias.is_owned.side_effect = lambda: same_route_alias.owner is not None
        nonpointless = mock.Mock(owner=None, owner_piece_shape=None)
        nonpointless.is_owned.side_effect = lambda: nonpointless.owner is not None
        contexts = (
            (0, origin_route, first_origin),
            (0, origin_route, final_origin),
            (0, origin_route, same_route_alias),
            (1, other_route, nonpointless),
        )
        post_routes = {post: route for _slot, route, post in contexts}
        exact_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(1, PieceShape.TRADER))
        mixed_alias_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(2, PieceShape.TRADER))
        alternative_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(3, PieceShape.TRADER))

        selected, alternatives, selected_type = pointless_final_placement_action_groups(
            (
                (first_origin, owner, "circle"),
                (final_origin, owner, "square"),
            ),
            (first_origin,),
            post_routes,
            contexts,
            ((exact_action, mixed_alias_action), (alternative_action,)),
            exact_action,
        )

        self.assertEqual(selected, (exact_action, mixed_alias_action))
        self.assertEqual(alternatives, ((alternative_action,),))
        self.assertEqual(selected_type, "exact_restoration")

    def test_pointless_final_placement_matches_live_detector_after_reusing_destination(self):
        owner = object()
        origin_route = mock.Mock(required_circles=0)
        other_route = mock.Mock(required_circles=0)
        first_origin = mock.Mock(owner=None, owner_piece_shape=None)
        reused_destination = mock.Mock(owner=None, owner_piece_shape=None)
        alternative = mock.Mock(owner=None, owner_piece_shape=None)
        for post in (first_origin, reused_destination, alternative):
            post.is_owned.side_effect = lambda post=post: post.owner is not None
        contexts = (
            (0, origin_route, first_origin),
            (0, origin_route, reused_destination),
            (1, other_route, alternative),
        )
        post_routes = {post: route for _slot, route, post in contexts}
        restorative_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(1, PieceShape.TRADER))
        alternative_action = DEFAULT_ACTION_CODEC.encode(PostInteraction(2, PieceShape.TRADER))

        selected, alternatives, selected_type = pointless_final_placement_action_groups(
            (
                (first_origin, owner, "square"),
                (reused_destination, owner, "square"),
            ),
            (reused_destination,),
            post_routes,
            contexts,
            ((restorative_action,), (alternative_action,)),
            restorative_action,
        )

        reused_destination.owner = owner
        reused_destination.owner_piece_shape = "square"
        completed_type = pointless_movement_type(
            (
                (first_origin, owner, "square"),
                (reused_destination, owner, "square"),
            ),
            (reused_destination, reused_destination),
            post_routes,
        )

        self.assertEqual(selected, (restorative_action,))
        self.assertEqual(alternatives, ((alternative_action,),))
        self.assertEqual(selected_type, "equivalent_rearrangement")
        self.assertEqual(selected_type, completed_type)

    def test_unclaimed_route_completion_cannot_farm_reward_through_move_loop(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        for _ in range(5):
            player.perform_upgrade("Actions")
        player.start_turn()
        contexts = post_contexts_by_slot(game)
        for slot in (0, 3, 4):
            contexts[slot][2].claim(player, "square")
            player.general_stock_squares -= 1
        validate_game(game)
        # Place, complete a route, restore it unchanged, then dismantle.
        # The third consecutive Move receives a hard local target. Previously
        # that suppressed the negative completion delta but not the first +50.
        script = (5, 3, 4, 1, 2, 1, 2, 1, 2, 1, 2, 3, 4)
        trial = deepcopy(game)
        for index in script:
            self.assertTrue(trial.ai_action_mask()[index])
            trial.apply_ai_action(index)
            validate_game(trial)
        trajectory = self._collect_scripted_reward_trace(game, script)
        self.assertEqual(trajectory.move_action_count, 3)
        self.assertEqual(trajectory.moves_creating_claimable_route, 1)
        self.assertEqual(trajectory.move_claim_conversions, 0)
        self.assertEqual(trajectory.decisions[0].immediate_reward, 0)
        self.assertEqual(trajectory.decisions[4].immediate_reward, 0)
        self.assertEqual(trajectory.decisions[8].immediate_reward, 0)
        self.assertEqual(trajectory.decisions[12].immediate_reward, 0)
        self.assertEqual(trajectory.decisions[12].local_training_target, REPEATED_MOVE_LOCAL_TARGET)

    def test_route_focus_metadata_is_retained_across_moves(self):
        focused = update_move_route_focus((), {4: 2})
        self.assertEqual(focused, frozenset({4}))
        focused = update_move_route_focus(focused, {4: 3, 5: 1, 6: 2})
        self.assertEqual(focused, frozenset({4, 6}))

    def test_move_claim_combo_requires_the_next_paid_action_to_claim_that_route(self):
        pending, reward = update_move_claim_combo(
            {4},
            action=RouteInteraction(4, 1),
            turn_phase=TurnPhase.ACTIONS,
            action_was_spent=True,
        )
        self.assertEqual(pending, frozenset())
        self.assertEqual(reward, 250)

        pending, reward = update_move_claim_combo(
            {4},
            action=RouteInteraction(3, 1),
            turn_phase=TurnPhase.ACTIONS,
            action_was_spent=True,
        )
        self.assertEqual(pending, frozenset())
        self.assertEqual(reward, 0)

    def test_move_claim_reward_telemetry_counts_actual_award(self):
        metrics = MovementBehaviorMetrics()
        _pending, reward = update_move_claim_combo(
            {4},
            action=RouteInteraction(4, 1),
            turn_phase=TurnPhase.ACTIONS,
            action_was_spent=True,
        )

        record_move_claim_reward_outcome(
            metrics,
            reward,
            action=RouteInteraction(4, 1),
            turn_phase=TurnPhase.ACTIONS,
            blocked_already_claimable_routes=(),
        )

        self.assertEqual(metrics.move_claim_reward_awarded, 1)
        self.assertEqual(metrics.move_claim_reward_blocked_already_claimable, 0)

    def test_move_claim_reward_telemetry_counts_only_matching_blocked_claim(self):
        metrics = MovementBehaviorMetrics()
        record_move_claim_reward_outcome(
            metrics,
            0,
            action=RouteInteraction(4, 1),
            turn_phase=TurnPhase.ACTIONS,
            blocked_already_claimable_routes={4},
        )
        record_move_claim_reward_outcome(
            metrics,
            0,
            action=RouteInteraction(3, 1),
            turn_phase=TurnPhase.ACTIONS,
            blocked_already_claimable_routes={4},
        )

        self.assertEqual(metrics.move_claim_reward_awarded, 0)
        self.assertEqual(metrics.move_claim_reward_blocked_already_claimable, 1)

    def test_move_claim_combo_tracks_every_route_filled_by_the_move(self):
        pending, reward = update_move_claim_combo(
            (),
            action=PostInteraction(0, PieceShape.TRADER),
            turn_phase=TurnPhase.ACTIONS,
            action_was_spent=True,
            newly_completed_routes={2, 7},
        )
        self.assertEqual(pending, frozenset({2, 7}))
        self.assertEqual(reward, 0)

        unchanged, reward = update_move_claim_combo(
            pending,
            action=PostInteraction(1, PieceShape.TRADER),
            turn_phase=TurnPhase.MOVE_PIECES,
            action_was_spent=False,
        )
        self.assertEqual(unchanged, pending)
        self.assertEqual(reward, 0)

    def test_move_claim_combo_excludes_route_claimable_before_pickup(self):
        observed = set()
        already_claimable = set()
        record_move_pickup_route_claimability(observed, already_claimable, 4, True)
        eligible = move_claim_eligible_routes({4}, already_claimable)
        pending, _reward = update_move_claim_combo(
            (),
            action=PostInteraction(0, PieceShape.TRADER),
            turn_phase=TurnPhase.MOVE_PIECES,
            action_was_spent=True,
            newly_completed_routes=eligible,
        )
        _pending, reward = update_move_claim_combo(
            pending,
            action=RouteInteraction(4, 0),
            turn_phase=TurnPhase.ACTIONS,
            action_was_spent=True,
        )

        self.assertEqual(eligible, frozenset())
        self.assertEqual(reward, 0)

    def test_move_claim_combo_keeps_genuinely_completed_route(self):
        observed = set()
        already_claimable = set()
        record_move_pickup_route_claimability(observed, already_claimable, 2, False)
        eligible = move_claim_eligible_routes({4}, already_claimable)
        pending, _reward = update_move_claim_combo(
            (),
            action=PostInteraction(0, PieceShape.TRADER),
            turn_phase=TurnPhase.MOVE_PIECES,
            action_was_spent=True,
            newly_completed_routes=eligible,
        )
        _pending, reward = update_move_claim_combo(
            pending,
            action=RouteInteraction(4, 0),
            turn_phase=TurnPhase.ACTIONS,
            action_was_spent=True,
        )

        self.assertEqual(eligible, frozenset({4}))
        self.assertEqual(reward, MOVE_CLAIM_COMBO_REWARD)
        self.assertEqual(reward, 250)

    def test_move_pickup_route_claimability_preserves_first_observation(self):
        observed = set()
        already_claimable = set()

        record_move_pickup_route_claimability(observed, already_claimable, 4, True)
        record_move_pickup_route_claimability(observed, already_claimable, 4, False)
        record_move_pickup_route_claimability(observed, already_claimable, 5, False)
        record_move_pickup_route_claimability(observed, already_claimable, 5, True)

        self.assertEqual(observed, {4, 5})
        self.assertEqual(already_claimable, {4})
        self.assertEqual(move_claim_eligible_routes({4}, already_claimable), frozenset())

    def test_disturbed_claimable_route_does_not_block_other_move_claim_combo(self):
        observed = set()
        already_claimable = set()
        record_move_pickup_route_claimability(observed, already_claimable, 4, True)
        eligible = move_claim_eligible_routes({4, 7}, already_claimable)
        pending, _reward = update_move_claim_combo(
            (),
            action=PostInteraction(0, PieceShape.TRADER),
            turn_phase=TurnPhase.MOVE_PIECES,
            action_was_spent=True,
            newly_completed_routes=eligible,
        )
        _pending, reward = update_move_claim_combo(
            pending,
            action=RouteInteraction(7, 0),
            turn_phase=TurnPhase.ACTIONS,
            action_was_spent=True,
        )

        self.assertEqual(eligible, frozenset({7}))
        self.assertEqual(reward, MOVE_CLAIM_COMBO_REWARD)

    def test_office_snapshot_only_counts_a_normal_route_claim(self):
        game, player = object(), object()
        claim = RouteInteraction(4, 0)
        with mock.patch("training.self_play._office_count", return_value=0) as count:
            self.assertIsNone(
                _office_count_before_claim(game, player, claim, TurnPhase.REPLACE_BONUS_MARKERS)
            )
            self.assertIsNone(
                _office_count_before_claim(
                    game, player, PostInteraction(0, PieceShape.TRADER), TurnPhase.ACTIONS
                )
            )
            count.assert_not_called()
            self.assertEqual(_office_count_before_claim(game, player, claim, TurnPhase.ACTIONS), 0)
            count.assert_called_once_with(game, player)

    def test_route_claim_without_an_outcome_is_penalized(self):
        penalty = pointless_route_claim_penalty(
            action=RouteInteraction(4, 0),
            turn_phase=TurnPhase.ACTIONS,
            action_was_spent=True,
            gained_office=False,
            gained_upgrade=False,
            gained_marker=False,
            gained_points=False,
            route_had_permanent_marker=False,
        )
        self.assertEqual(penalty, POINTLESS_ROUTE_CLAIM_PENALTY)

    def test_any_useful_route_claim_outcome_avoids_the_penalty(self):
        outcomes = (
            "gained_office",
            "gained_upgrade",
            "gained_marker",
            "gained_points",
            "route_had_permanent_marker",
        )
        for outcome in outcomes:
            values = {name: name == outcome for name in outcomes}
            with self.subTest(outcome=outcome):
                self.assertEqual(
                    pointless_route_claim_penalty(
                        action=RouteInteraction(4, 0),
                        turn_phase=TurnPhase.ACTIONS,
                        action_was_spent=True,
                        **values,
                    ),
                    0,
                )

    def _collect_scripted_reward_trace(
        self,
        game,
        script,
        *,
        completed=False,
        evaluation=True,
        full_income_square_green_city=False,
        automatic_trace_positions=(),
    ):
        trainer = SelfPlayTrainer(
            model=TinyDualHead(),
            config=TrainingConfig(
                max_actions=len(script),
                disable_move_action=False,
                full_income_square_green_city=full_income_square_green_city,
            ),
        )
        choices = iter(
            index for pos, index in enumerate(script) if pos not in automatic_trace_positions
        )

        def select(_scores, legal_indices, *_args):
            index = next(choices)
            self.assertIn(index, legal_indices)
            return ActionSelection(index, False, 1, len(legal_indices))

        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        with (
            mock.patch("training.self_play.load_game", return_value=deepcopy(game)),
            mock.patch.object(
                trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
            ),
            mock.patch.object(trainer, "_select_action", side_effect=select),
            mock.patch.object(trainer, "_select_workflow_action", side_effect=select),
            mock.patch("training.self_play.record_shadow_policy_metrics"),
            mock.patch.object(trainer.optimizer, "step") as update,
        ):
            result = trainer.collect_game(STATE, evaluation=evaluation, capture_action_limit=True)
        update.assert_not_called()
        self.assertEqual(result.action_trace, script)
        self.assertEqual(result.completed, completed)
        if not completed:
            self.assertEqual(result.completion_reason, "action_limit")
            self.assertEqual(result.terminal_rewards, (0.0,) * len(game.players))
        self.assertEqual(trainer.progress.training_updates, 0)
        return result

    def test_free_green_city_game_end_is_not_an_extra_paid_action(self):
        for player_count in (3, 4, 5):
            for tribute in (False, True):
                with self.subTest(player_count=player_count, tribute=tribute):
                    game = create_headless_game(2, player_count, seed=124)
                    game.set_interactive_errors(False)
                    player = game.current_player
                    cities = {city.name: city for city in game.selected_map.cities}
                    used_shapes = []
                    for name in (
                        "Lubeck",
                        "Mismar",
                        "Stettin",
                        "Kulm",
                        "Elbing",
                        "Braunsberg",
                        "Danzig",
                    ):
                        office = cities[name].offices[0]
                        office.controller = player
                        office.owner_piece_shape = office.shape
                        office.color = player.color
                        used_shapes.append(office.shape)
                    player.score = 13
                    route = next(
                        route
                        for route in game.selected_map.routes
                        if route.has_permanent_bm_type == "ClaimGreenCity"
                    )
                    for post in route.posts:
                        shape = post.required_shape or "square"
                        post.claim(player, shape)
                        used_shapes.append(shape)
                    for shape in used_shapes:
                        suffix = "circles" if shape == "circle" else "squares"
                        stock = f"general_stock_{suffix}"
                        supply = f"personal_supply_{suffix}"
                        attr = stock if getattr(player, stock) else supply
                        setattr(player, attr, getattr(player, attr) - 1)
                    if tribute:
                        recipient = game.players[1]
                        recipient.personal_supply_squares -= 1
                        cities["Waren"].routes[0].establish_tribute_on_route(recipient)
                    validate_loaded_game(game)

                    # Paid Malmo-Visby claim, free Waren office completing East-West,
                    # and optionally a mandatory opponent Tribute income response.
                    script = (259, 704, 576) if tribute else (259, 704)
                    replay = deepcopy(game)
                    payer = replay.current_player
                    for index in script:
                        self.assertTrue(replay.ai_action_mask()[index])
                        replay.apply_ai_action(index)
                        validate_loaded_game(replay)
                    self.assertTrue(replay.game_end)
                    self.assertEqual(payer.paid_actions_spent_this_turn, 1)
                    self.assertEqual(payer.actions_remaining, 0)
                    self.assertEqual(payer.final_score, 44)
                    result = self._collect_scripted_reward_trace(game, script, completed=True)
                    self.assertEqual(result.spent_action_count, 1)
                    self.assertEqual(result.winner_indices, (0,))
                    self.assertEqual(
                        result.terminal_rewards, (4550.0,) + (0.0,) * (player_count - 1)
                    )
                    self.assertEqual(result.decisions[0].immediate_reward, 0)
                    self.assertTrue(result.decisions[0].receives_terminal_credit)
                    self.assertEqual(result.decisions[0].reward_to_go, 4550)
                    self.assertEqual(result.decisions[1].immediate_reward, 1200)
                    if tribute:
                        self.assertEqual(result.decisions[2].acting_player_index, 1)
                        self.assertEqual(result.decisions[2].immediate_reward, 0)
                        self.assertEqual(result.decisions[2].reward_to_go, 0)

    @staticmethod
    def _permanent_claim_fixture(player_count, marker_type):
        game = create_headless_game(2, player_count, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        player.perform_upgrade("Book")
        route = next(
            route
            for route in game.selected_map.routes
            if route.has_permanent_bm_type == marker_type
        )
        for post in route.posts:
            shape = post.required_shape or "square"
            suffix = "circles" if shape == "circle" else "squares"
            stock = f"general_stock_{suffix}"
            supply = f"personal_supply_{suffix}"
            source = stock if getattr(player, stock) else supply
            setattr(player, source, getattr(player, source) - 1)
            post.claim(player, shape)
        validate_loaded_game(game)
        return game

    def test_permanent_claims_keep_generic_penalty_exemption_even_when_inert(self):
        for player_count in (3, 4, 5):
            for marker_type, index, useful_reward in (
                ("+1Priv", 258, 500),
                ("ClaimGreenCity", 259, 50),
                ("MoveAny2", 257, 50),
            ):
                for useful in (False, True):
                    with self.subTest(player_count=player_count, marker=marker_type, useful=useful):
                        game = self._permanent_claim_fixture(player_count, marker_type)
                        player = game.current_player
                        if marker_type == "+1Priv" and not useful:
                            for _ in range(3):
                                self.assertTrue(player.perform_upgrade("Privilege"))
                        elif marker_type == "ClaimGreenCity" and not useful:
                            player.general_stock_squares += player.personal_supply_squares
                            player.general_stock_circles += player.personal_supply_circles
                            player.personal_supply_squares = player.personal_supply_circles = 0
                        elif marker_type == "MoveAny2" and useful:
                            opponent = game.players[1]
                            game.selected_map.routes[0].posts[0].claim(opponent, "square")
                            opponent.personal_supply_squares -= 1
                        validate_loaded_game(game)
                        replay = deepcopy(game)
                        projected_before = replay.projected_scores()
                        self.assertTrue(replay.ai_action_mask()[index])
                        replay.apply_ai_action(index)
                        validate_loaded_game(replay)
                        self.assertEqual(replay.current_player.paid_actions_spent_this_turn, 1)
                        self.assertEqual(replay.projected_scores(), projected_before)
                        if marker_type == "+1Priv":
                            self.assertEqual(
                                replay.current_player.privilege, "ORANGE" if useful else "BLACK"
                            )
                        elif marker_type == "ClaimGreenCity":
                            self.assertEqual(replay.waiting_for_bm_green_city, useful)
                        elif marker_type == "MoveAny2":
                            self.assertEqual(any(replay.ai_action_mask()[: 2 * MAX_POSTS]), useful)
                        result = self._collect_scripted_reward_trace(game, (index,))
                        self.assertEqual(result.spent_action_count, 1)
                        self.assertEqual(
                            result.decisions[0].immediate_reward,
                            useful_reward if useful and marker_type == "+1Priv" else 0,
                        )

    def test_inert_permanent_claim_does_not_earn_move_claim_combo(self):
        for player_count in (3, 4, 5):
            for marker_type, script, useful_reward in (
                ("+1Priv", (0, 1, 127, 128, 258), 650),
                ("MoveAny2", (0, 1, 124, 125, 257), 200),
                ("ClaimGreenCity", (0, 1, 130, 10, 259), 200),
            ):
                for useful in (False, True):
                    with self.subTest(player_count=player_count, marker=marker_type, useful=useful):
                        game = self._permanent_claim_fixture(player_count, marker_type)
                        player, opponent = game.players[:2]
                        route = next(
                            route
                            for route in game.selected_map.routes
                            if route.has_permanent_bm_type == marker_type
                        )
                        for source, target in zip(
                            game.selected_map.routes[0].posts, route.posts[:2]
                        ):
                            shape = target.owner_piece_shape
                            target.reset_post()
                            source.claim(player, shape)
                        if marker_type == "+1Priv" and not useful:
                            for _ in range(3):
                                self.assertTrue(player.perform_upgrade("Privilege"))
                        elif marker_type == "ClaimGreenCity" and not useful:
                            player.general_stock_squares += player.personal_supply_squares
                            player.general_stock_circles += player.personal_supply_circles
                            player.personal_supply_squares = player.personal_supply_circles = 0
                        elif marker_type == "MoveAny2" and useful:
                            game.selected_map.routes[0].posts[2].claim(opponent, "square")
                            opponent.personal_supply_squares -= 1
                        office = route.cities[0].offices[0]
                        suffix = "circles" if office.shape == "circle" else "squares"
                        stock = f"general_stock_{suffix}"
                        supply = f"personal_supply_{suffix}"
                        source = stock if getattr(opponent, stock) else supply
                        setattr(opponent, source, getattr(opponent, source) - 1)
                        office.controller = opponent
                        office.owner_piece_shape = office.shape
                        office.color = opponent.color
                        validate_loaded_game(game)
                        replay = deepcopy(game)
                        before = replay.projected_scores()
                        for index in script:
                            self.assertTrue(replay.ai_action_mask()[index])
                            replay.apply_ai_action(index)
                            validate_loaded_game(replay)
                        self.assertEqual(replay.players[0].paid_actions_spent_this_turn, 2)
                        after = replay.projected_scores()
                        self.assertEqual(after[0], before[0])
                        self.assertEqual(after[1], before[1] + 1)
                        result = self._collect_scripted_reward_trace(game, script)
                        self.assertEqual(result.spent_action_count, 2)
                        self.assertEqual(result.move_action_count, 1)
                        self.assertEqual(
                            result.move_claim_conversions, int(useful and marker_type == "+1Priv")
                        )
                        self.assertEqual(
                            result.decisions[-1].immediate_reward,
                            useful_reward if useful and marker_type == "+1Priv" else -100,
                        )
                        self.assertEqual(result.decisions[-1].player_reward_deltas[1], 100)
                        self.assertEqual(
                            [d.receives_terminal_credit for d in result.decisions[:4]],
                            [useful and marker_type == "+1Priv"] * 4,
                        )
                        # Pending deferred permission is not proof of a benefit.
                        # A resolved upgrade is; other marker effects gain credit
                        # only on their actual subsequent resolution.
                        self.assertEqual(
                            result.decisions[-1].receives_terminal_credit,
                            useful and marker_type == "+1Priv",
                        )

    def test_britannia_place_two_claim_combo_requires_feasible_destinations(self):
        for player_count in (3, 4, 5):
            for useful in (False, True):
                with self.subTest(player_count=player_count, useful=useful):
                    game = create_headless_game(3, player_count, seed=124)
                    player, opponent = game.players[:2]
                    player.perform_upgrade("Book")
                    routes = game.selected_map.routes
                    route = next(
                        item
                        for item in routes
                        if item.has_permanent_bm_type == "Place2ScotlandOrWales"
                    )
                    posts = list(enumerate((item, post) for item in routes for post in item.posts))
                    sources = [
                        (slot, post)
                        for slot, (item, post) in posts
                        if item is not route and post.region is None and post.required_shape is None
                    ][:3]
                    targets = [(slot, post) for slot, (item, post) in posts if item is route]
                    shapes = ("circle", "circle", "square")
                    for (_, post), shape in zip(sources, shapes, strict=True):
                        _occupy(post, shape, (player,))
                    office = route.cities[0].offices[0]
                    suffix = "circles" if office.shape == "circle" else "squares"
                    supply = f"personal_supply_{suffix}"
                    setattr(opponent, supply, getattr(opponent, supply) - 1)
                    office.controller = opponent
                    office.owner_piece_shape = office.shape
                    office.color = opponent.color
                    regional_circle_slots = [
                        slot
                        for slot, (_, post) in posts
                        if post.region in ("Scotland", "Wales") and post.required_shape == "circle"
                    ]
                    # Four-player Britannia cannot fill every mandatory circle post
                    # with this fixture; one vacancy still cannot accept a pair.
                    vacancies = set(
                        regional_circle_slots[: 2 if useful else int(player_count == 4)]
                    )
                    for slot, (_, post) in sorted(
                        posts, key=lambda item: item[1][1].required_shape is None
                    ):
                        if post.region in ("Scotland", "Wales") and slot not in vacancies:
                            _occupy(
                                post, post.required_shape or "square", (*game.players[1:], player)
                            )
                    validate_loaded_game(game)
                    actions = [
                        PostInteraction(
                            slot, PieceShape.MERCHANT if shape == "circle" else PieceShape.TRADER
                        )
                        for spots in (sources, targets)
                        for (slot, _), shape in zip(spots, shapes, strict=True)
                    ]
                    actions.append(RouteInteraction(routes.index(route), 0))
                    script = tuple(DEFAULT_ACTION_CODEC.encode(action) for action in actions)
                    replay = deepcopy(game)
                    before = replay.projected_scores()
                    for index in script:
                        self.assertTrue(replay.ai_action_mask()[index])
                        self.assertTrue(
                            training_action_mask(replay, disable_move_action=False)[index]
                        )
                        replay.apply_ai_action(index)
                        validate_loaded_game(replay)
                    after = replay.projected_scores()
                    self.assertEqual(after[0], before[0])
                    self.assertEqual(after[1], before[1] + 1)
                    self.assertTrue(replay.pending_britannia_place2)
                    self.assertEqual(
                        any(
                            isinstance(action, IncomeInteraction)
                            for action in replay.get_legal_actions()
                        ),
                        useful,
                    )
                    result = self._collect_scripted_reward_trace(game, script)
                    self.assertEqual(result.spent_action_count, 2)
                    self.assertEqual(result.move_action_count, 1)
                    self.assertEqual(result.move_claim_conversions, 0)
                    self.assertEqual(result.decisions[-1].immediate_reward, -100)
                    self.assertEqual(result.decisions[-1].player_reward_deltas[1], 100)

    def test_inert_permanent_claim_can_end_the_game_in_a_win(self):
        for player_count in (3, 4, 5):
            for marker_type, script in (("+1Priv", (258,)), ("MoveAny2", (257, 736))):
                with self.subTest(player_count=player_count, marker=marker_type):
                    game = self._permanent_claim_fixture(player_count, marker_type)
                    player, opponent = game.players[:2]
                    for _ in range(3):
                        self.assertTrue(player.perform_upgrade("Privilege"))
                    for owner, city_name in ((player, "Danzig"), (opponent, "Stralsund")):
                        city = next(
                            city for city in game.selected_map.cities if city.name == city_name
                        )
                        office = city.offices[0]
                        suffix = "circles" if office.shape == "circle" else "squares"
                        stock = f"general_stock_{suffix}"
                        supply = f"personal_supply_{suffix}"
                        source = stock if getattr(owner, stock) else supply
                        setattr(owner, source, getattr(owner, source) - 1)
                        office.controller = owner
                        office.owner_piece_shape = office.shape
                        office.color = owner.color
                    player.score = opponent.score = 19
                    validate_loaded_game(game)
                    replay = deepcopy(game)
                    self.assertEqual(
                        replay.projected_scores(), (26, 22) + (0,) * (player_count - 2)
                    )
                    self.assertTrue(replay.ai_action_mask()[script[0]])
                    replay.apply_ai_action(script[0])
                    validate_loaded_game(replay)
                    if len(script) == 2:
                        self.assertTrue(replay.game_end_pending_immediate_resolution)
                        self.assertFalse(replay.game_end)
                        self.assertEqual(
                            [
                                index
                                for index, allowed in enumerate(replay.ai_action_mask())
                                if allowed
                            ],
                            [736],
                        )
                        replay.apply_ai_action(script[1])
                        validate_loaded_game(replay)
                    self.assertTrue(replay.game_end)
                    self.assertEqual(replay.end_the_game(), [replay.players[0]])
                    self.assertEqual(
                        replay.projected_scores(), (26, 23) + (0,) * (player_count - 2)
                    )
                    result = self._collect_scripted_reward_trace(game, script, completed=True)
                    self.assertEqual(result.spent_action_count, 1)
                    # A maxed +1Priv points-only claim has no base bonus even
                    # when it wins; the separate winner reward is unchanged.
                    self.assertEqual(
                        result.decisions[0].immediate_reward,
                        -100 if marker_type == "+1Priv" else -50,
                    )
                    self.assertEqual(
                        result.terminal_rewards, (2750.0,) + (0.0,) * (player_count - 1)
                    )
                    self.assertEqual(result.winner_indices, (0,))

    def test_green_city_circle_only_claim_uses_active_training_policy(self):
        game = self._permanent_claim_fixture(3, "ClaimGreenCity")
        player = game.current_player
        player.general_stock_squares += player.personal_supply_squares
        player.personal_supply_squares = 0
        route = game.selected_map.routes[0]
        for post in route.posts:
            post.claim(player, "square")
            player.general_stock_squares -= 1
        office = route.cities[0].offices[0]
        office.controller = player
        office.owner_piece_shape = "square"
        office.color = player.color
        player.general_stock_squares -= 1
        player.score = 19
        validate_loaded_game(game)
        replay = deepcopy(game)
        replay.apply_ai_action(259)
        validate_loaded_game(replay)
        self.assertTrue(replay.waiting_for_bm_green_city)
        self.assertEqual(replay.current_player.personal_supply_squares, 0)
        self.assertGreater(replay.current_player.personal_supply_circles, 0)
        replay.decline_green_city_bonus()
        replay.apply_ai_action(256)
        validate_loaded_game(replay)
        self.assertTrue(replay.game_end)

        ordinary = self._collect_scripted_reward_trace(game, (259,))
        self.assertEqual(ordinary.decisions[0].immediate_reward, 0)
        observed_facts = []
        build = ObservationEncoder.build

        def check_build(encoder, position, *, public_facts=None):
            observed_facts.append(public_facts)
            if public_facts is not None:
                self.assertEqual(public_facts, public_seat_facts(position))
            return build(encoder, position, public_facts=public_facts)

        with mock.patch.object(ObservationEncoder, "build", autospec=True, side_effect=check_build):
            restricted = self._collect_scripted_reward_trace(
                game,
                (259, 736, 256),
                completed=True,
                evaluation=False,
                full_income_square_green_city=True,
                automatic_trace_positions=(1,),
            )
        self.assertEqual(len(observed_facts), 3)
        self.assertIsNotNone(observed_facts[0])
        self.assertIsNotNone(observed_facts[1])
        self.assertIsNone(observed_facts[2])
        self.assertEqual(restricted.spent_action_count, 2)
        self.assertEqual([item.action_index for item in restricted.decisions], [259, 256])
        self.assertEqual(restricted.decisions[0].immediate_reward, 0)
        self.assertEqual(restricted.winner_indices, (0,))
        self.assertEqual(restricted.terminal_rewards, (2450.0, 0.0, 0.0))

    def _displacement_reward_game(self, *, last_action=False):
        game = Game(1, 3, seed=124, interactive_errors=False)
        player, defender, _other = game.players
        if not last_action:
            player.perform_upgrade("actions")
        player.perform_upgrade("privilege")
        player.start_turn()
        for route_index, post_index, owner in (
            (0, 0, player),
            (0, 1, player),
            (7, 0, defender),
            (7, 1, defender),
            (7, 2, defender),
        ):
            game.selected_map.routes[route_index].posts[post_index].claim(owner, "square")
            owner.personal_supply_squares -= 1
        office = game.selected_map.routes[2].cities[0].offices[0]
        office.controller = player
        office.owner_piece_shape = "square"
        office.color = player.color
        player.personal_supply_squares -= 1
        player.score = 19
        validate_game(game)
        return game

    def test_paid_displacement_breaks_combo_but_preserves_retained_move_credit(self):
        game = self._displacement_reward_game()
        # Pick up two pieces, fill Kampen–Osnabruck, displace the next player's
        # Osnabruck–Bremen route, let that player place both pieces, then claim.
        script = (0, 1, 7, 8, 20, 3, 4, 258)
        replay = deepcopy(game)
        for index in script:
            self.assertTrue(replay.ai_action_mask()[index])
            replay.apply_ai_action(index)
            validate_game(replay)
        self.assertTrue(replay.game_end)
        self.assertEqual(replay.players[0].paid_actions_spent_this_turn, 3)
        self.assertEqual(replay.players[1].paid_actions_spent_this_turn, 0)
        for evaluation in (False, True):
            with self.subTest(evaluation=evaluation):
                result = self._collect_scripted_reward_trace(
                    game, script, completed=True, evaluation=evaluation
                )
                self.assertEqual(result.winner_indices, (0,))
                self.assertEqual(result.spent_action_count, 3)
                self.assertEqual(result.move_action_count, 1)
                self.assertEqual(result.move_claim_conversions, 0)
                self.assertTrue(all(item.receives_terminal_credit for item in result.decisions[:4]))
                self.assertEqual(
                    [item.acting_player_index for item in result.decisions],
                    [0, 0, 0, 0, 0, 1, 1, 0],
                )
                response = result.decisions[6]
                self.assertEqual(response.immediate_reward, 0)
                self.assertEqual(response.player_reward_deltas, (0.0, 0.0, 0.0))
                self.assertEqual(response.reward_to_go, 0)
                # The verified defense delta belongs only to the paid displace,
                # never its forced response or the unrelated preceding Move.
                displace = result.decisions[4]
                self.assertEqual(displace.immediate_reward, 25.0)
                self.assertEqual(displace.player_reward_deltas, (25.0, 0.0, 0.0))
                self.assertTrue(displace.receives_terminal_credit)
                self.assertGreater(result.terminal_rewards[0], 0)
                self.assertEqual(
                    displace.reward_to_go,
                    displace.immediate_reward + result.terminal_rewards[0],
                )
                self.assertEqual(
                    [d.reward_to_go for d in result.decisions[:4]],
                    [
                        d.immediate_reward + result.terminal_rewards[0] + 6.25
                        for d in result.decisions[:4]
                    ],
                )

    def _retained_move_credit_game(self, *, extra_action=False, score=19):
        game = Game(1, 3, seed=124, interactive_errors=False)
        player = game.players[0]
        player.perform_upgrade("privilege")
        if extra_action:
            player.perform_upgrade("actions")
        player.start_turn()
        for post in game.selected_map.routes[0].posts[:2]:
            post.claim(player, "square")
            player.general_stock_squares -= 1
        office = game.selected_map.routes[2].cities[0].offices[0]
        office.controller = player
        office.owner_piece_shape = "square"
        office.color = player.color
        player.personal_supply_squares -= 1
        player.score = score
        validate_game(game)
        return game

    def test_retained_move_earns_existing_winner_credit_after_income_or_next_turn(self):
        place = self._collect_scripted_reward_trace(
            self._retained_move_credit_game(),
            (7, 8, 3, 4, 5, 6, 258),
            completed=True,
            evaluation=False,
        )
        for same_turn, script, move_slice, expected in (
            (True, (0, 1, 7, 8, 576, 258), slice(0, 4), 2450.0),
            (False, (576, 0, 1, 7, 8, 3, 4, 5, 6, 258), slice(1, 5), 2425.5),
        ):
            with self.subTest(same_turn=same_turn):
                result = self._collect_scripted_reward_trace(
                    self._retained_move_credit_game(extra_action=same_turn),
                    script,
                    completed=True,
                    evaluation=False,
                )
                self.assertEqual(result.final_scores, place.final_scores)
                self.assertEqual(result.terminal_rewards, place.terminal_rewards)
                self.assertEqual(result.move_claim_conversions, 0)
                self.assertEqual(result.decisions[-1].immediate_reward, 150)
                self.assertTrue(
                    all(d.receives_terminal_credit for d in result.decisions[move_slice])
                )
                self.assertEqual(
                    [d.reward_to_go for d in result.decisions[move_slice]], [expected + 6.25] * 4
                )
        self.assertEqual(place.decisions[0].reward_to_go, 2438.0)

    def test_retained_move_does_not_duplicate_immediate_combo_or_terminal_credit(self):
        with mock.patch(
            "training.self_play.grant_movement_workflow_terminal_credit",
            wraps=grant_movement_workflow_terminal_credit,
        ) as grant:
            result = self._collect_scripted_reward_trace(
                self._retained_move_credit_game(),
                (0, 1, 7, 8, 258),
                completed=True,
                evaluation=False,
            )
        self.assertEqual(grant.call_count, 1)
        self.assertEqual(result.move_claim_conversions, 1)
        self.assertEqual(result.decisions[-1].immediate_reward, 400)
        self.assertEqual(result.terminal_rewards, (2450.0, 0.0, 0.0))

    def test_retained_move_credit_cannot_survive_abandonment_or_displacement(self):
        for displaced, script, move_slice in (
            (False, (0, 1, 7, 8, 7, 8, 0, 1, 576, 3, 4, 5, 6, 7, 8, 258), slice(0, 4)),
            (True, (576, 0, 1, 7, 8, 7, 3, 4, 0, 5, 6, 7, 9, 10, 258), slice(1, 5)),
        ):
            with self.subTest(displaced=displaced):
                result = self._collect_scripted_reward_trace(
                    self._retained_move_credit_game(extra_action=not displaced),
                    script,
                    completed=True,
                    evaluation=False,
                )
                self.assertEqual(result.winner_indices, (0,))
                self.assertEqual(result.move_claim_conversions, 0)
                self.assertFalse(
                    any(d.receives_terminal_credit for d in result.decisions[move_slice])
                )

    def test_delayed_useless_or_maxed_claim_does_not_restore_move_terminal_credit(self):
        for maxed, target, claim, expected in (
            (True, (0, 1, 2), 256, 0),
            (False, (12, 13, 14), 260, -200),
        ):
            with self.subTest(maxed=maxed):
                game = Game(1, 3, seed=124, interactive_errors=False)
                player = game.players[0]
                player.perform_upgrade("privilege")
                player.perform_upgrade("book")
                if maxed:
                    while player.book != 5:
                        player.perform_upgrade("book")
                player.start_turn()
                for route_index, post_index in ((1, 0), (1, 1), (1, 2), (2, 0), (2, 1)):
                    game.selected_map.routes[route_index].posts[post_index].claim(player, "square")
                    player.general_stock_squares -= 1
                office = game.selected_map.routes[2].cities[0].offices[0]
                office.controller = player
                office.owner_piece_shape = "square"
                office.color = player.color
                player.personal_supply_squares -= 1
                player.score = 19
                validate_game(game)
                # At Book 5 the training scaffold requires both remaining
                # pickups; restore those two traders to the preexisting full
                # scoring route, which must not qualify as newly completed.
                move = (3, 4, 5, 7, 8) + target + (7, 8) if maxed else (3, 4, 5) + target
                result = self._collect_scripted_reward_trace(
                    game,
                    (576,) + move + (9, 10, 11, 15, claim, 258),
                    completed=True,
                    evaluation=False,
                )
                self.assertEqual(result.winner_indices, (0,))
                self.assertFalse(
                    any(d.receives_terminal_credit for d in result.decisions[1 : 1 + len(move)])
                )
                self.assertEqual(result.decisions[-2].immediate_reward, expected)
                self.assertEqual(result.move_claim_conversions, 0)

    def test_same_turn_claim_restores_terminal_credit_only_for_realized_benefit(self):
        # Three complete, rules-valid wins: pointless claim, maxed upgrade
        # points-only with zero gain, and the same maxed route yielding a VP.
        # The final winning claim always retains its legitimate score/reward;
        # the preceding useless Move and its useless claim lose separate winner credit.
        for maxed, points, claim, claim_reward, expected_terminal, expected_move in (
            (False, False, 260, -200, 2450, 0),
            (True, False, 256, 0, 2850, 0),
            (True, True, 256, 100, 3050, 3050),
        ):
            with self.subTest(maxed=maxed, points=points):
                game = Game(1, 3, seed=124, interactive_errors=False)
                player = game.players[0]
                player.perform_upgrade("privilege")
                player.perform_upgrade("book")
                if maxed:
                    while player.book != 5:
                        player.perform_upgrade("book")
                player.perform_upgrade("actions")
                player.start_turn()
                for route_index, post_index in ((1, 0), (1, 1), (1, 2), (2, 0), (2, 1)):
                    game.selected_map.routes[route_index].posts[post_index].claim(player, "square")
                    player.general_stock_squares -= 1
                scoring_city = game.selected_map.routes[2].cities[0]
                office = scoring_city.offices[0]
                office.controller = player
                office.owner_piece_shape = "square"
                office.color = player.color
                player.personal_supply_squares -= 1
                if points:
                    endpoint = next(
                        city
                        for city in game.selected_map.routes[0].cities
                        if city is not scoring_city
                    )
                    office = endpoint.offices[0]
                    self.assertEqual(office.shape, "square")
                    office.controller = player
                    office.owner_piece_shape = "square"
                    office.color = player.color
                    player.general_stock_squares -= 1
                player.score = 19
                validate_game(game)
                # Book5 must pick up both remaining traders and restore that
                # pre-existing scoring route to comply with Move scaffolding.
                move = (3, 4, 5, 7, 8, 0, 1, 2, 7, 8) if maxed else (3, 4, 5, 12, 13, 14)
                script = move + ((claim,) if points else (claim, 258))
                replay = deepcopy(game)
                for action in script:
                    self.assertTrue(replay.ai_action_mask()[action])
                    replay.apply_ai_action(action)
                    validate_game(replay)
                self.assertTrue(replay.game_end)
                with mock.patch(
                    "training.self_play.grant_movement_workflow_terminal_credit",
                    wraps=grant_movement_workflow_terminal_credit,
                ) as grant:
                    result = self._collect_scripted_reward_trace(
                        game, script, completed=True, evaluation=False
                    )
                self.assertEqual(result.winner_indices, (0,))
                self.assertEqual(result.terminal_rewards, (float(expected_terminal), 0.0, 0.0))
                self.assertEqual(result.move_claim_conversions, 0)
                self.assertEqual(result.decisions[len(move)].immediate_reward, claim_reward)
                self.assertEqual(result.decisions[len(move)].receives_terminal_credit, points)
                self.assertEqual(
                    result.decisions[len(move)].reward_to_go,
                    claim_reward + (expected_terminal if points else 0),
                )
                self.assertEqual(grant.call_count, int(points))
                self.assertEqual(
                    [d.receives_terminal_credit for d in result.decisions[: len(move)]],
                    [points] * len(move),
                )
                self.assertEqual(
                    [d.reward_to_go for d in result.decisions[: len(move)]],
                    [float(expected_move)] * len(move),
                )
                self.assertEqual(
                    result.decisions[-1].reward_to_go,
                    expected_terminal + (100 if points else 150),
                )

    def test_retained_move_cannot_award_terminal_bonus_to_loser(self):
        game = self._retained_move_credit_game(score=0)
        opponent = game.players[1]
        for post in game.selected_map.routes[6].posts:
            post.claim(opponent, "square")
            opponent.general_stock_squares -= 1
        office = game.selected_map.routes[6].cities[0].offices[0]
        office.controller = opponent
        office.owner_piece_shape = "square"
        office.color = opponent.color
        opponent.personal_supply_squares -= 1
        opponent.score = 19
        validate_game(game)
        result = self._collect_scripted_reward_trace(
            game,
            (576, 0, 1, 7, 8, 3, 4, 5, 6, 258, 0, 262),
            completed=True,
            evaluation=False,
        )
        self.assertEqual(result.winner_indices, (1,))
        self.assertEqual(result.terminal_rewards, (0.0, 2450.0, 0.0))
        self.assertTrue(all(d.receives_terminal_credit for d in result.decisions[1:5]))
        self.assertEqual([d.reward_to_go for d in result.decisions[1:5]], [6.25] * 4)

    def test_retained_move_credit_does_not_override_all_move_turn_hard_target(self):
        game = self._retained_move_credit_game()
        player = game.players[0]
        for post in game.selected_map.routes[0].posts[:2]:
            post.reset_post()
            player.general_stock_squares += 1
        for post in game.selected_map.routes[1].posts:
            post.claim(player, "square")
            player.general_stock_squares -= 1
        validate_game(game)
        result = self._collect_scripted_reward_trace(
            game,
            (3, 4, 7, 8, 5, 6, 18, 19, 9, 10, 11, 12, 258),
            completed=True,
            evaluation=False,
        )
        self.assertEqual(result.winner_indices, (0,))
        self.assertTrue(all(d.receives_terminal_credit for d in result.decisions[:4]))
        self.assertFalse(any(d.receives_terminal_credit for d in result.decisions[4:8]))
        self.assertEqual(
            [d.reward_to_go for d in result.decisions[:8]], [ALL_MOVE_TURN_LOCAL_TARGET] * 8
        )
        self.assertEqual(result.move_claim_conversions, 0)

    def test_displacement_counts_only_after_final_response_even_on_turn_handoff(self):
        game = self._displacement_reward_game(last_action=True)
        script = (0, 1, 7, 8, 20, 3, 4)
        replay = deepcopy(game)
        for index in script:
            replay.apply_ai_action(index)
            validate_game(replay)
        self.assertEqual(replay.current_player_index, 1)
        self.assertEqual(replay.players[0].paid_actions_spent_this_turn, 2)
        self.assertEqual(replay.players[1].paid_actions_spent_this_turn, 0)
        for length, expected in ((5, 1), (6, 1), (7, 2)):
            with self.subTest(length=length):
                result = self._collect_scripted_reward_trace(game, script[:length])
                self.assertEqual(result.spent_action_count, expected)
                self.assertEqual(result.move_claim_conversions, 0)
                self.assertFalse(
                    any(item.receives_terminal_credit for item in result.decisions[:4])
                )
        unfinished = self._collect_scripted_reward_trace(game, script, evaluation=False)
        self.assertEqual(unfinished.spent_action_count, 2)
        self.assertFalse(unfinished.decisions)

    def test_real_keys_claims_are_useful_even_without_projected_points(self):
        game = create_headless_game(3, 3, seed=124)
        game.set_interactive_errors(False)
        prefix = (58, 59, 576, 576, 576, 576, 60)
        for index in prefix:
            game.apply_ai_action(index)
            validate_game(game)

        # York–Durham: no markers and no score or network points.
        self.assertEqual(game.projected_scores(), (0, 0, 0))
        for index, expected in ((275, -200), (334, 350), (452, 75)):
            with self.subTest(index=index):
                trajectory = self._collect_scripted_reward_trace(game, (index,))
                self.assertEqual(trajectory.decisions[0].immediate_reward, expected)
                self.assertEqual(trajectory.spent_action_count, 1)

        player = game.current_player
        game.apply_ai_action(452)
        self.assertEqual((player.keys, player.keys_index), (2, 1))
        for index in (2, 3, 4, 5, 58, 59, 6, 28, 29, 30, 60):
            game.apply_ai_action(index)
            validate_game(game)
        self.assertIs(game.current_player, player)
        self.assertEqual(game.projected_scores(), (0, 0, 0))
        self.assertEqual((player.keys, player.keys_index), (2, 1))
        trajectory = self._collect_scripted_reward_trace(game, (452,))
        self.assertEqual(trajectory.decisions[0].immediate_reward, 75)
        game.apply_ai_action(452)
        validate_game(game)
        self.assertEqual((player.keys, player.keys_index), (2, 2))

        # A marker-only claim retains its original +100 projected / +50 route reward.
        marked_game = create_headless_game(3, 3, seed=124)
        marked_game.set_interactive_errors(False)
        for index in (35, 36, 576, 576, 576, 576):
            marked_game.apply_ai_action(index)
            validate_game(marked_game)
        trajectory = self._collect_scripted_reward_trace(marked_game, (267,))
        self.assertEqual(trajectory.decisions[0].immediate_reward, 150)
        self.assertEqual(trajectory.spent_action_count, 1)

    def test_keys_track_advance_preserves_actual_network_reward_and_released_trader(self):
        # Each step on the Keys track is real, even when its multiplier stays 2.
        for prior, expected in enumerate((375, 75, 375, 375)):
            with self.subTest(prior=prior):
                game = create_headless_game(1, 3, seed=124)
                game.set_interactive_errors(False)
                player = game.current_player
                for _ in range(prior):
                    self.assertTrue(player.perform_upgrade("Keys"))
                # Three connected unmarked white square offices, away from the
                # Keys route (Halle–Quedlinburg), isolate the network multiplier.
                for city in game.selected_map.cities:
                    if city.name in ("Paderborn", "Minden", "Hildesheim"):
                        office = city.offices[0]
                        office.controller = player
                        office.owner_piece_shape = "square"
                        office.color = player.color
                        player.personal_supply_squares -= 1
                route = game.selected_map.routes[30]
                for post in route.posts:
                    post.claim(player, "square")
                    player.general_stock_squares -= 1
                game.current_full_cities_count = sum(
                    city.city_is_full() for city in game.selected_map.cities
                )
                validate_game(game)
                self.assertTrue(validate_loaded_game(game))
                self.assertEqual(game.calculate_largest_network(player), 3)
                self.assertTrue(game.ai_action_mask()[496])
                before_score = game.projected_scores()[0]
                personal_before = player.personal_supply_squares
                general_before = player.general_stock_squares

                result = self._collect_scripted_reward_trace(game, (496,))
                self.assertEqual(result.decisions[0].immediate_reward, expected)
                self.assertEqual(result.spent_action_count, 1)
                game.apply_ai_action(496)
                validate_game(game)
                self.assertEqual(player.keys_index, prior + 1)
                self.assertEqual(player.personal_supply_squares, personal_before + 1)
                self.assertEqual(player.general_stock_squares, general_before + 4)
                self.assertEqual(game.projected_scores()[0] - before_score, 0 if prior == 1 else 3)

    def test_free_keys_upgrade_marker_rewards_only_actual_track_advance(self):
        # At maxed Keys the legal alternate is Privilege, whose future
        # value uses the remaining 11/12 public replacement-marker pool.
        for prior, choice, expected in ((0, 720, 25), (4, 721, 450 - 100 / 12)):
            with self.subTest(prior=prior):
                game = create_headless_game(1, 3, seed=124)
                game.set_interactive_errors(False)
                player = game.current_player
                for _ in range(prior):
                    self.assertTrue(player.perform_upgrade("Keys"))
                game.selected_map.bonus_marker_pool.remove("UpgradeAbility")
                player.bonus_markers.append(BonusMarker("UpgradeAbility", owner=player))
                validate_game(game)
                game.apply_ai_action(594)
                validate_game(game)
                self.assertEqual(bool(game.ai_action_mask()[720]), prior < 4)
                self.assertTrue(game.ai_action_mask()[choice])
                personal_before = player.personal_supply_squares
                result = self._collect_scripted_reward_trace(game, (choice,))
                self.assertAlmostEqual(result.decisions[0].immediate_reward, expected)
                self.assertEqual(result.spent_action_count, 0)
                game.apply_ai_action(choice)
                validate_game(game)
                self.assertEqual(player.keys_index, min(prior + 1, 4))
                self.assertEqual(player.personal_supply_squares, personal_before + 1)

    def test_additional_trading_post_combo_requires_nonisolated_or_direct_benefit(self):
        # Each case fills the same two empty posts and spends the same marker
        # on Belgard. Preserve even a secondary-network extension with no points yet.
        cases = (
            (("Lubeck",), True, (0, 1, 0), -50),
            (("Lubeck",), False, (2, 0, 0), 500),
            (("Kulm",), True, (1, 1, 0), 300),
            (("Lubeck", "Mismar", "Kulm"), True, (0, 1, 0), 200),
        )
        script = (0, 1, 24, 25, 600, 404)
        for own_cities, opponent_controls_belgard, projected_delta, expected in cases:
            with self.subTest(own_cities=own_cities, opponent=opponent_controls_belgard):
                game = create_headless_game(2, 3, seed=124)
                game.set_interactive_errors(False)
                player, opponent = game.players[:2]
                cities = {city.name: city for city in game.selected_map.cities}
                for name, owner in (
                    *((name, player) for name in own_cities),
                    *((("Belgard", opponent),) if opponent_controls_belgard else ()),
                ):
                    office = cities[name].offices[0]
                    office.controller = owner
                    office.owner_piece_shape = office.shape
                    if office.shape == "square":
                        owner.general_stock_squares -= 1
                    else:
                        owner.general_stock_circles -= 1
                contexts = post_contexts_by_slot(game)
                for slot in (0, 1, 26):
                    contexts[slot][2].claim(player, "square")
                    player.general_stock_squares -= 1
                game.selected_map.bonus_marker_pool.remove("PlaceAdjacent")
                player.bonus_markers.append(BonusMarker("PlaceAdjacent", owner=player))
                validate_game(game)

                trial = deepcopy(game)
                before = trial.projected_scores()
                for index in script:
                    self.assertTrue(trial.ai_action_mask()[index])
                    trial.apply_ai_action(index)
                    validate_game(trial)
                self.assertEqual(
                    tuple(after - old for after, old in zip(trial.projected_scores(), before)),
                    projected_delta,
                )
                trajectory = self._collect_scripted_reward_trace(game, script)
                self.assertEqual(trajectory.spent_action_count, 2)
                self.assertEqual(trajectory.move_action_count, 1)
                self.assertEqual(trajectory.move_claim_conversions, int(expected != -50))
                self.assertEqual(trajectory.move_claim_reward_awarded, int(expected != -50))
                self.assertEqual(
                    [item.receives_terminal_credit for item in trajectory.decisions[:4]],
                    [expected != -50] * 4,
                )
                self.assertEqual(trajectory.decisions[-2].immediate_reward, 0)
                self.assertEqual(trajectory.decisions[-1].immediate_reward, expected)

    def test_additional_trading_post_claim_keeps_normal_paid_claim_credit(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        for index in (98, 0, 576, 576, 576, 576, 1, 576, 3, 4, 5, 6):
            game.apply_ai_action(index)
            validate_game(game)

        # The opponent controls Göttingen. A full-capacity Move creates a route,
        # then the free marker opens a distinct paid additional-office claim.
        player, opponent = game.players[:2]
        route = game.selected_map.routes[31]
        office = route.cities[0].offices[0]
        self.assertIsNone(office.controller)
        office.controller = opponent
        office.owner_piece_shape = "square"
        opponent.personal_supply_squares -= 1
        game.selected_map.bonus_marker_pool.remove("PlaceAdjacent")
        player.bonus_markers.append(BonusMarker("PlaceAdjacent", owner=player))
        validate_game(game)

        script = (0, 1, 99, 100, 600, 500)
        trajectory = self._collect_scripted_reward_trace(game, script)
        self.assertEqual(trajectory.spent_action_count, 2)
        self.assertEqual(trajectory.move_action_count, 1)
        self.assertEqual(trajectory.move_claim_conversions, 1)
        self.assertEqual(trajectory.move_claim_reward_awarded, 1)
        self.assertTrue(all(item.receives_terminal_credit for item in trajectory.decisions[:4]))
        self.assertEqual(trajectory.decisions[-2].immediate_reward, 0)
        # +100 projected actor, -100 opponent gain, +50 claim, +250 existing combo.
        self.assertEqual(trajectory.decisions[-1].player_reward_deltas, (300, 100, 0))
        self.assertEqual(trajectory.decisions[-1].immediate_reward, 300)

    def test_replacement_marker_is_not_a_paid_route_claim(self):
        action = RouteInteraction(4, 0)
        phase = TurnPhase.REPLACE_BONUS_MARKERS
        self.assertEqual(
            apply_route_completion_reward(
                (0, 100), action=action, turn_phase=phase, acting_player_index=0
            ),
            (0, 100),
        )
        self.assertEqual(
            apply_opponent_route_score_penalty(
                (0, 100),
                action=action,
                turn_phase=phase,
                acting_player_index=0,
                projected_reward_deltas=(0, 100),
            ),
            (0, 100),
        )
        self.assertEqual(
            update_move_claim_combo((4,), action=action, turn_phase=phase, action_was_spent=True),
            (frozenset(), 0.0),
        )

    def test_move_claim_bonus_and_terminal_credit_require_useful_outcome(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        contexts = post_contexts_by_slot(game)
        for slot in (0, 3):
            contexts[slot][2].claim(player, "square")
            player.general_stock_squares -= 1
        validate_game(game)
        # The same Move fills Kampen–Osnabruck. The plain claim gains nothing;
        # the office claim gains an office and three projected points.
        for claim, useful, expected in ((258, False, -200), (301, True, 600)):
            with self.subTest(claim=claim):
                script = (0, 3, 7, 8, claim)
                trial = deepcopy(game)
                for index in script:
                    self.assertTrue(trial.ai_action_mask()[index])
                    trial.apply_ai_action(index)
                    validate_game(trial)
                self.assertEqual(trial.projected_scores(), (3 if useful else 0, 0, 0))
                trajectory = self._collect_scripted_reward_trace(game, script)
                self.assertEqual(trajectory.spent_action_count, 2)
                self.assertEqual(trajectory.move_action_count, 1)
                self.assertEqual(trajectory.decisions[3].immediate_reward, 0)
                self.assertEqual(trajectory.decisions[4].immediate_reward, expected)
                self.assertEqual(trajectory.move_claim_conversions, int(useful))
                self.assertEqual(trajectory.move_claim_reward_awarded, int(useful))
                self.assertEqual(
                    [item.receives_terminal_credit for item in trajectory.decisions[:4]],
                    [useful] * 4,
                )
                self.assertEqual(trajectory.decisions[4].receives_terminal_credit, useful)

    def test_move_block_reward_requires_a_new_block_still_present_at_completion(self):
        # Kampen–Osnabruck's post 7 is owned by the next player. Post 8 can
        # be newly blocked, restored to an already-blocked state, or freed again.
        cases = (
            ((0, 3), (0, 3, 8, 4), 25, True),
            ((8, 0), (8, 0, 8, 3), 0, True),
            ((0, 3, 9), (0, 3, 8, 8, 4, 5), 0, False),
        )
        for own_posts, script, expected, blocked in cases:
            with self.subTest(script=script):
                game = create_headless_game(1, 3, seed=124)
                game.set_interactive_errors(False)
                player = game.current_player
                if len(script) == 6:
                    player.perform_upgrade("Book")
                contexts = post_contexts_by_slot(game)
                for slot in own_posts:
                    contexts[slot][2].claim(player, "square")
                    player.general_stock_squares -= 1
                next_player = game.players[1]
                contexts[7][2].claim(next_player, "square")
                next_player.general_stock_squares -= 1
                validate_game(game)
                trial = deepcopy(game)
                acting_player = trial.current_player
                for index in script:
                    self.assertTrue(trial.ai_action_mask()[index])
                    trial.apply_ai_action(index)
                    validate_game(trial)
                self.assertEqual(post_contexts_by_slot(trial)[8][2].owner is acting_player, blocked)
                self.assertEqual(acting_player.paid_actions_spent_this_turn, 1)
                trajectory = self._collect_scripted_reward_trace(game, script)
                self.assertEqual(trajectory.move_action_count, 1)
                self.assertEqual(sum(d.immediate_reward for d in trajectory.decisions), expected)
                if expected:
                    self.assertEqual(trajectory.decisions[2].immediate_reward, expected)
                    self.assertEqual(trajectory.decisions[-1].immediate_reward, 0)

    def test_defensive_reward_ledger_is_shared_and_resets_only_on_matching_claim(self):
        rewarded = set()
        self.assertEqual(defensive_route_reward(rewarded, 0, 1, (2, 3)), 25)
        self.assertEqual(defensive_route_reward(rewarded, 0, 1, (2,)), 0)
        self.assertEqual(defensive_route_reward(rewarded, 0, 1, (3,)), 0)
        self.assertEqual(defensive_route_reward(rewarded, 0, 1, (4,)), 25)
        self.assertEqual(defensive_route_reward(rewarded, 0, 2, (2,)), 25)
        self.assertEqual(defensive_route_reward(rewarded, 3, 1, (2,)), 25)
        reset_defensive_route_rewards(rewarded, 0, 2)
        reset_defensive_route_rewards(rewarded, 1, 5)
        self.assertEqual(defensive_route_reward(rewarded, 0, 1, (2,)), 0)
        reset_defensive_route_rewards(rewarded, 1, 2)
        self.assertEqual(defensive_route_reward(rewarded, 0, 1, (2,)), 25)
        self.assertEqual(defensive_route_reward(rewarded, 3, 1, (2,)), 25)
        self.assertEqual(defensive_route_reward(rewarded, 0, 1, (3,)), 0)
        self.assertEqual(defensive_route_reward(rewarded, 0, 2, (2,)), 0)

    def test_reblocking_same_opponent_route_across_turns_earns_once(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        actor, threatened = game.players[:2]
        contexts = post_contexts_by_slot(game)
        for slot in (0, 3):
            contexts[slot][2].claim(actor, "square")
            actor.general_stock_squares -= 1
        contexts[7][2].claim(threatened, "square")
        threatened.general_stock_squares -= 1
        validate_game(game)
        script = (
            0,
            3,
            8,
            4,
            20,
            30,
            31,
            40,
            41,
            8,
            4,
            0,
            3,
            21,
            32,
            33,
            42,
            43,
            0,
            3,
            8,
            4,
        )
        trial = deepcopy(game)
        for index in script:
            self.assertTrue(trial.ai_action_mask()[index])
            trial.apply_ai_action(index)
            validate_game(trial)
        trajectory = self._collect_scripted_reward_trace(game, script)
        self.assertEqual(trajectory.decisions[2].immediate_reward, 25)
        self.assertEqual(trajectory.decisions[3].immediate_reward, 0)
        self.assertEqual(trajectory.decisions[12].immediate_reward, 0)
        self.assertEqual(trajectory.decisions[-1].immediate_reward, 0)

    def test_completed_threatened_player_claim_reopens_defense_reward(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        actor, threatened = game.players[:2]
        contexts = post_contexts_by_slot(game)
        for slot in (10, 11):
            contexts[slot][2].claim(actor, "square")
            actor.general_stock_squares -= 1
        for slot in (1, 2):
            contexts[slot][2].claim(threatened, "square")
            threatened.general_stock_squares -= 1
        validate_game(game)
        # Defender blocks then vacates the Book route. Opponent claims and
        # rebuilds it, so a subsequent block denies a genuinely new claim.
        script = (
            10,
            11,
            0,
            12,
            0,
            12,
            10,
            11,
            0,
            376,
            40,
            41,
            20,
            21,
            1,
            2,
            42,
            43,
            10,
            11,
            0,
            12,
        )
        trial = deepcopy(game)
        for index in script:
            self.assertTrue(trial.ai_action_mask()[index])
            trial.apply_ai_action(index)
            validate_game(trial)
        trajectory = self._collect_scripted_reward_trace(game, script)
        self.assertEqual(trajectory.decisions[2].immediate_reward, 25)
        self.assertEqual(trajectory.decisions[-2].immediate_reward, 25)
        self.assertEqual(trajectory.decisions[-1].immediate_reward, 0)

    def test_disrupt_then_move_block_same_route_shares_cooldown(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        actor, threatened = game.players[:2]
        contexts = post_contexts_by_slot(game)
        for slot in (0, 1, 2):
            contexts[slot][2].claim(threatened, "square")
            threatened.general_stock_squares -= 1
        contexts[10][2].claim(actor, "square")
        actor.general_stock_squares -= 1
        validate_game(game)
        # Displace from the valuable completed Book route, finish response,
        # unblock it with a Move, then block it again on the actor's next turn.
        script = (0, 3, 4, 0, 10, 11, 12, 30, 31, 40, 41, 11, 12, 0, 10)
        trial = deepcopy(game)
        for index in script:
            self.assertTrue(trial.ai_action_mask()[index])
            trial.apply_ai_action(index)
            validate_game(trial)
        trajectory = self._collect_scripted_reward_trace(game, script)
        self.assertEqual(trajectory.decisions[0].player_reward_deltas[0], 25)
        self.assertEqual(trajectory.decisions[0].immediate_reward, 25)
        self.assertEqual(trajectory.decisions[2].player_reward_deltas[0], 0)
        self.assertEqual(trajectory.decisions[-1].immediate_reward, 0)
        self.assertEqual(sum(d.immediate_reward for d in trajectory.decisions), 25)

    def test_defensive_displacement_reward_reaches_real_attacker_first_or_last(self):
        for last in (False, True):
            game = create_headless_game(1, 3, seed=124)
            game.set_interactive_errors(False)
            defender = game.players[1]
            for slot in (0, 1, 2):
                post_contexts_by_slot(game)[slot][2].claim(defender, "square")
                defender.general_stock_squares -= 1
            validate_game(game)
            script = (20, 0, 3, 4) if last else (0, 3, 4)
            trajectory = self._collect_scripted_reward_trace(game, script)
            decisions = assign_training_targets(trajectory.decisions, (0, 0, 0), 0.99)
            self.assertEqual(decisions[-3].acting_player_index, 0)
            self.assertEqual(decisions[-3].reward_to_go, 25)
            self.assertEqual([d.reward_to_go for d in decisions[-2:]], [0, 0])
            self.assertEqual(sum(d.player_reward_deltas[0] for d in decisions), 25)

    def test_defensive_displacement_reward_resolves_before_marker_replacement(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        attacker, defender = game.players[:2]
        contexts = post_contexts_by_slot(game)
        for slot in (0, 1, 2):
            contexts[slot][2].claim(defender, "square")
            defender.general_stock_squares -= 1
        for post in game.selected_map.routes[7].posts:
            post.claim(attacker, "square")
            attacker.general_stock_squares -= 1
        validate_game(game)
        script = (263, 0, 3, 4)
        trial = deepcopy(game)
        for index in script:
            self.assertTrue(trial.ai_action_mask()[index])
            trial.apply_ai_action(index)
            validate_game(trial)
        self.assertIs(trial.turn_phase, TurnPhase.REPLACE_BONUS_MARKERS)
        trajectory = self._collect_scripted_reward_trace(game, script)
        decisions = assign_training_targets(trajectory.decisions, (0, 0, 0), 0.99)
        self.assertEqual(decisions[1].reward_to_go, 25)
        self.assertEqual([d.reward_to_go for d in decisions[-2:]], [0, 0])

    def test_displacement_restoring_same_city_upgrade_is_not_rewarded_as_denial(self):
        game = create_headless_game(2, 3, seed=124)
        game.set_interactive_errors(False)
        defender = game.players[1]
        for slot in (37, 38, 39, 40):
            post_contexts_by_slot(game)[slot][2].claim(defender, "square")
            defender.personal_supply_squares -= 1
        validate_game(game)
        # Waren–Mismar and Waren–Havelberg both provide Bank/Actions. The
        # forced response completes the latter, so the threat is not lost.
        script = (37, 41, 42)
        trial = deepcopy(game)
        for index in script:
            self.assertTrue(trial.ai_action_mask()[index])
            trial.apply_ai_action(index)
            validate_game(trial)
        self.assertTrue(trial.selected_map.routes[12].is_controlled_by(trial.players[1]))
        trajectory = self._collect_scripted_reward_trace(game, script)
        self.assertEqual([d.immediate_reward for d in trajectory.decisions], [0, 0, 0])

    def test_defensive_move_does_not_reward_denial_of_bad_claim(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        actor, defender, other = game.players
        contexts = post_contexts_by_slot(game)
        for slot in (0, 3):
            contexts[slot][2].claim(actor, "square")
            actor.general_stock_squares -= 1
        contexts[18][2].claim(defender, "square")
        defender.general_stock_squares -= 1
        for city in game.selected_map.routes[6].cities:
            office = city.offices[0]
            office.controller = other
            office.owner_piece_shape = office.shape
            office.color = other.color
            stock = f"personal_supply_{office.shape}s"
            setattr(other, stock, getattr(other, stock) - 1)
        validate_game(game)
        denied = self._collect_scripted_reward_trace(game, (0, 3, 19, 4))
        self.assertEqual(sum(d.immediate_reward for d in denied.decisions), 0)
        unblocked = self._collect_scripted_reward_trace(game, (10, 11, 19, 262))
        self.assertEqual(unblocked.decisions[-1].immediate_reward, -400)

    def test_defensive_move_credits_actual_block_with_zero_supply_and_legal_donor(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        actor, defender = game.players[:2]
        contexts = post_contexts_by_slot(game)
        for slot in (10, 11):
            contexts[slot][2].claim(actor, "square")
            actor.general_stock_squares -= 1
        for slot in (1, 2, 20):
            contexts[slot][2].claim(defender, "square")
            defender.general_stock_squares -= 1
        for shape in ("square", "circle"):
            ps = f"personal_supply_{shape}s"
            gs = f"general_stock_{shape}s"
            setattr(defender, gs, getattr(defender, gs) + getattr(defender, ps))
            setattr(defender, ps, 0)
        validate_game(game)
        trajectory = self._collect_scripted_reward_trace(game, (10, 11, 0, 12))
        self.assertEqual([d.immediate_reward for d in trajectory.decisions], [0, 0, 25, 0])

    def test_map3_defensive_threat_can_move_within_region_without_place_permission(self):
        from training.self_play import _has_useful_claim_after_unblocked_setup

        game = create_headless_game(3, 4, seed=124)
        game.set_interactive_errors(False)
        actor, defender = game.players[:2]
        contexts = post_contexts_by_slot(game)
        for slot, owner in ((20, defender), (21, defender), (22, actor)):
            contexts[slot][2].claim(owner, "square")
            owner.general_stock_squares -= 1
        validate_game(game)
        self.assertFalse(_has_useful_claim_after_unblocked_setup(game, 8, 2, 1))
        contexts[23][2].claim(defender, "square")
        defender.general_stock_squares -= 1
        validate_game(game)
        self.assertTrue(_has_useful_claim_after_unblocked_setup(game, 8, 2, 1))
        self.assertIs(contexts[22][2].owner, actor)
        self.assertIs(contexts[23][2].owner, defender)
        validate_game(game)

    def test_duplicate_interleaved_pickup_restoration_cannot_earn_move_focus(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        player.perform_upgrade("Book")
        game.round_number = 2
        game.turn_number = 4
        player.score = 19
        office = game.selected_map.routes[2].cities[0].offices[0]
        office.controller = player
        office.owner_piece_shape = office.shape
        office.color = player.color
        if office.shape == "square":
            player.general_stock_squares -= 1
        else:
            player.general_stock_circles -= 1
        contexts = post_contexts_by_slot(game)
        for slot in (7, 8):
            contexts[slot][2].claim(player, "square")
            player.general_stock_squares -= 1
        validate_game(game)

        # Two initial legal pickups exhaust effective capacity, even though
        # Book3 allows another pickup after the first placement.
        script = (7, 8, 7, 7, 7, 8, 258)
        trial = deepcopy(game)
        trial_contexts = post_contexts_by_slot(trial)
        before = tuple((post.owner, post.owner_piece_shape) for _, _, post in trial_contexts)
        for index in script[:-1]:
            self.assertTrue(trial.ai_action_mask()[index])
            trial.apply_ai_action(index)
            validate_game(trial)
        self.assertEqual(
            tuple((post.owner, post.owner_piece_shape) for _, _, post in trial_contexts),
            before,
        )
        self.assertEqual(trial.current_player.paid_actions_spent_this_turn, 1)
        trial.apply_ai_action(script[-1])
        self.assertTrue(trial.game_end)

        with mock.patch(
            "training.self_play.pointless_final_placement_action_groups",
            wraps=pointless_final_placement_action_groups,
        ) as full_classifier:
            trajectory = self._collect_scripted_reward_trace(
                game, script, completed=True, evaluation=False
            )
        full_classifier.assert_called_once()
        self.assertEqual(trajectory.spent_action_count, 2)
        self.assertEqual(trajectory.move_action_count, 1)
        self.assertEqual(trajectory.pointless_normal_move_workflows, 1)
        self.assertEqual(trajectory.decisions[5].immediate_reward, 0)
        self.assertEqual(
            trajectory.decisions[5].pointless_final_placement_type, "exact_restoration"
        )
        self.assertTrue(trajectory.decisions[5].pointless_final_nonpointless_action_groups)
        self.assertEqual(trajectory.move_claim_reward_awarded, 0)

        # The same pickup sequence can end by moving the final piece to a
        # different route. A restoration existed as a legal alternative, but
        # the chosen Move is productive and cannot receive an undo lesson.
        productive_script = (*script[:5], 0)
        with mock.patch(
            "training.self_play.pointless_final_placement_action_groups",
            side_effect=AssertionError("Do not scan alternatives for a non-restorative choice"),
        ) as full_classifier:
            productive = self._collect_scripted_reward_trace(
                game, productive_script, evaluation=False
            )
        full_classifier.assert_not_called()
        self.assertEqual(productive.spent_action_count, 1)
        self.assertEqual(productive.move_action_count, 1)
        self.assertEqual(productive.pointless_normal_move_workflows, 0)
        # Unfinished training games intentionally discard their decision samples.
        self.assertEqual(productive.decisions, ())

    def test_move_focus_counts_distinct_destinations_still_occupied_at_completion(self):
        cases = (
            # The same post 7 is placed twice, but only one piece remains there.
            (1, (0, 3, 12), (0, 3, 7, 7, 7, 9), 0),
            # Different posts 7 and 8 are placed, but post 7 is picked up again.
            (2, (0, 3, 12, 20), (0, 3, 12, 7, 8, 7, 9, 15), 0),
            # Two distinct pieces remain on an unfinished route: real focus.
            (0, (0, 7), (0, 7, 3, 4), 0),
        )
        for book_upgrades, own_posts, script, expected in cases:
            with self.subTest(script=script):
                game = create_headless_game(1, 3, seed=124)
                game.set_interactive_errors(False)
                player = game.current_player
                for _ in range(book_upgrades):
                    player.perform_upgrade("Book")
                contexts = post_contexts_by_slot(game)
                for slot in own_posts:
                    contexts[slot][2].claim(player, "square")
                    player.general_stock_squares -= 1
                validate_game(game)
                trial = deepcopy(game)
                for index in script:
                    self.assertTrue(trial.ai_action_mask()[index])
                    trial.apply_ai_action(index)
                    validate_game(trial)
                self.assertEqual(trial.players[0].paid_actions_spent_this_turn, 1)
                trajectory = self._collect_scripted_reward_trace(game, script)
                self.assertEqual(trajectory.move_action_count, 1)
                self.assertEqual(trajectory.decisions[-1].immediate_reward, expected)

    def test_terminal_move_credit_requires_a_destination_retained_on_the_claimed_route(self):
        for own_posts, circle_start, first_move, second_move, earlier_contributed in (
            # First Move temporarily visits slot 7, then removes it. The second
            # Move comes from unrelated original posts and completes the route.
            ((0, 1, 9, 10), False, (0, 1, 7, 7, 3, 4), (9, 10, 7, 8), False),
            # First Move leaves slot 7 in place; the second adds slot 8.
            ((0, 1, 9, 10), False, (0, 1, 7, 3), (9, 10, 8, 4), True),
            # Restoring a preowned post unchanged is not a new contribution.
            ((0, 7, 9, 10), False, (7, 0, 7, 3), (9, 10, 8, 4), False),
            # A retained shape change is real even when ownership stays the same.
            ((0, 7, 9, 10), True, (MAX_POSTS, 7, MAX_POSTS + 7, 3), (9, 10, 8, 4), True),
        ):
            with self.subTest(first_move=first_move):
                game = create_headless_game(1, 3, seed=124)
                game.set_interactive_errors(False)
                player = game.current_player
                player.perform_upgrade("Book")
                player.perform_upgrade("Actions")
                player.start_turn()
                contexts = post_contexts_by_slot(game)
                for slot in own_posts:
                    if circle_start and slot == 0:
                        contexts[slot][2].claim(player, "circle")
                        player.personal_supply_circles -= 1
                    else:
                        contexts[slot][2].claim(player, "square")
                        player.general_stock_squares -= 1
                office = game.selected_map.routes[2].cities[0].offices[0]
                office.controller = player
                office.owner_piece_shape = "square"
                office.color = player.color
                player.personal_supply_squares -= 1
                player.score = 19
                validate_game(game)
                script = first_move + second_move + (258,)
                replay = deepcopy(game)
                for index in script:
                    self.assertTrue(replay.ai_action_mask()[index])
                    replay.apply_ai_action(index)
                    validate_game(replay)
                self.assertTrue(replay.game_end)
                self.assertEqual(replay.end_the_game(), [replay.players[0]])
                self.assertEqual(replay.players[0].paid_actions_spent_this_turn, 3)

                result = self._collect_scripted_reward_trace(game, script, completed=True)
                self.assertEqual(result.winner_indices, (0,))
                self.assertEqual(result.spent_action_count, 3)
                self.assertEqual(result.move_action_count, 2)
                self.assertEqual(result.move_claim_conversions, 1)
                self.assertEqual(
                    [item.receives_terminal_credit for item in result.decisions[: len(first_move)]],
                    [earlier_contributed] * len(first_move),
                )
                self.assertTrue(
                    all(
                        item.receives_terminal_credit
                        for item in result.decisions[len(first_move) :]
                    )
                )

    def test_terminal_credit_excludes_an_earlier_shape_removed_before_claim(self):
        first = (MAX_POSTS, 1, 2, MAX_POSTS + 7, 3, 5)
        for retained, second in (
            (False, (MAX_POSTS + 7, 9, 10, MAX_POSTS + 4, 7, 8)),
            (True, (MAX_POSTS + 7, 9, 10, MAX_POSTS + 8, 7, 4)),
        ):
            with self.subTest(retained=retained):
                game = create_headless_game(1, 3, seed=124)
                game.set_interactive_errors(False)
                player = game.current_player
                player.perform_upgrade("Book")
                player.perform_upgrade("Actions")
                player.start_turn()
                contexts = post_contexts_by_slot(game)
                contexts[0][2].claim(player, "circle")
                player.personal_supply_circles -= 1
                for slot in (1, 2, 9, 10):
                    contexts[slot][2].claim(player, "square")
                    player.general_stock_squares -= 1
                office = game.selected_map.routes[2].cities[0].offices[0]
                office.controller = player
                office.owner_piece_shape = "square"
                office.color = player.color
                player.personal_supply_squares -= 1
                player.score = 19
                validate_game(game)

                replay = deepcopy(game)
                for index in first + second:
                    self.assertTrue(replay.ai_action_mask()[index])
                    replay.apply_ai_action(index)
                    validate_game(replay)
                route = replay.selected_map.routes[2]
                self.assertTrue(route.is_controlled_by(replay.players[0]))
                self.assertEqual(
                    {post.owner_piece_shape for post in route.posts},
                    {"square", "circle"} if retained else {"square"},
                )
                replay.apply_ai_action(258)
                validate_game(replay)
                self.assertTrue(replay.game_end)
                self.assertEqual(replay.end_the_game(), [replay.players[0]])
                self.assertEqual(replay.players[0].paid_actions_spent_this_turn, 3)

                script = first + second + (258,)
                result = self._collect_scripted_reward_trace(game, script, completed=True)
                self.assertEqual(result.winner_indices, (0,))
                self.assertEqual(result.terminal_rewards, (2450.0, 0.0, 0.0))
                self.assertEqual(result.spent_action_count, 3)
                self.assertEqual(result.move_action_count, 2)
                self.assertEqual(result.move_claim_conversions, 1)
                self.assertEqual(
                    [item.receives_terminal_credit for item in result.decisions[: len(first)]],
                    [retained] * len(first),
                )
                self.assertTrue(
                    all(item.receives_terminal_credit for item in result.decisions[len(first) :])
                )

    def test_actions_upgrade_counts_as_paid_move_claim_even_when_remaining_is_unchanged(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        for index in (98, 0, 576, 576, 576, 576, 1, 576, 3, 4, 5, 6):
            game.apply_ai_action(index)
            validate_game(game)

        for with_free_marker in (False, True):
            with self.subTest(with_free_marker=with_free_marker):
                trial = deepcopy(game)
                player = trial.current_player
                if with_free_marker:
                    trial.selected_map.bonus_marker_pool.remove("3Actions")
                    player.bonus_markers.append(BonusMarker("3Actions", owner=player))
                    validate_game(trial)
                # Move two pieces to Göttingen–Quedlinburg, optionally use a
                # free +3 Actions marker, then buy the first Actions upgrade.
                script = (0, 1, 99, 100) + ((595,) if with_free_marker else ()) + (500,)
                trajectory = self._collect_scripted_reward_trace(trial, script)
                self.assertEqual(trajectory.spent_action_count, 2)
                self.assertEqual(trajectory.move_action_count, 1)
                self.assertEqual(trajectory.move_claim_conversions, 1)
                self.assertTrue(
                    all(item.receives_terminal_credit for item in trajectory.decisions[:4])
                )
                # +50 paid claim, +250 genuine Move combo, +25 released
                # piece; removing a marker from the draw pool advances the clock.
                fraction = 11 / 12 if with_free_marker else 1
                self.assertAlmostEqual(
                    trajectory.decisions[-1].immediate_reward, 50 + 250 + 600 - 100 * (1 - fraction)
                )
                for index in script[:-1]:
                    trial.apply_ai_action(index)
                    validate_game(trial)
                remaining = player.actions_remaining
                spent = player.paid_actions_spent_this_turn
                trial.apply_ai_action(script[-1])
                validate_game(trial)
                self.assertEqual(player.actions_remaining, remaining)
                self.assertEqual(player.paid_actions_spent_this_turn, spent + 1)
                self.assertEqual(player.actions_index, 1)

    def test_maxed_upgrade_points_claim_has_no_generic_bonus_or_penalty(self):
        for permanent in (False, True):
            for controller in (None, 0, 1):
                with self.subTest(permanent=permanent, controller=controller):
                    if permanent:
                        game = self._permanent_claim_fixture(3, "+1Priv")
                        player = game.current_player
                        for _ in range(3):
                            player.perform_upgrade("Privilege")
                        route = next(
                            route
                            for route in game.selected_map.routes
                            if route.has_permanent_bm_type == "+1Priv"
                        )
                        claim = 258
                    else:
                        game = create_headless_game(1, 3, seed=124)
                        game.set_interactive_errors(False)
                        player = game.current_player
                        for _ in range(3):
                            player.perform_upgrade("Book")
                        route = game.selected_map.routes[0]
                        for post in route.posts:
                            post.claim(player, "square")
                            player.general_stock_squares -= 1
                        self.assertFalse(game.ai_action_mask()[376])
                        claim = 256
                    if controller is not None:
                        owner = game.players[controller]
                        office = route.cities[0].offices[0]
                        office.controller = owner
                        office.owner_piece_shape = office.shape
                        office.color = owner.color
                        suffix = "circles" if office.shape == "circle" else "squares"
                        stock = f"general_stock_{suffix}"
                        supply = f"personal_supply_{suffix}"
                        attr = stock if getattr(owner, stock) else supply
                        setattr(owner, attr, getattr(owner, attr) - 1)
                    validate_game(game)
                    self.assertTrue(game.ai_action_mask()[claim])
                    trajectory = self._collect_scripted_reward_trace(game, (claim,))
                    expected = 0 if controller is None else (100 if controller == 0 else -100)
                    self.assertEqual(trajectory.decisions[0].immediate_reward, expected)

    def test_inert_permanent_claim_recovery_loop_has_zero_reward(self):
        game = create_headless_game(2, 3, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        for _ in range(5):
            player.perform_upgrade("Actions")
        player.perform_upgrade("Book")
        for _ in range(3):
            player.perform_upgrade("Privilege")
        player.start_turn()
        player.general_stock_squares = 1
        player.personal_supply_squares = 18
        player.general_stock_circles = 2
        player.personal_supply_circles = 0
        validate_game(game)
        before = game.projected_scores()
        script = (578, 127, 128, 8, 258, 30, 31, 40, 41, 578, 127, 128, 8, 258)
        trial = deepcopy(game)
        for index in script:
            self.assertTrue(trial.ai_action_mask()[index])
            trial.apply_ai_action(index)
            validate_game(trial)
        self.assertEqual(trial.projected_scores(), before)
        actor = trial.players[0]
        self.assertEqual(
            (
                actor.general_stock_squares,
                actor.personal_supply_squares,
                actor.general_stock_circles,
                actor.personal_supply_circles,
            ),
            (1, 18, 2, 0),
        )
        trajectory = self._collect_scripted_reward_trace(game, script)
        self.assertEqual(
            [
                decision.immediate_reward
                for decision in trajectory.decisions
                if decision.acting_player_index == 0
            ],
            [0] * 10,
        )

    def test_permanent_move_any_two_opportunity_alone_cannot_farm_reward(self):
        game = create_headless_game(2, 3, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        player.perform_upgrade("Actions")
        player.perform_upgrade("Book")
        player.start_turn()
        player.general_stock_squares = 1
        player.personal_supply_squares = 8
        player.general_stock_circles = 2
        player.personal_supply_circles = 0
        contexts = post_contexts_by_slot(game)
        for slot in (0, 16, 17):
            contexts[slot][2].claim(player, "square")
        validate_game(game)
        script = (
            578,
            124,
            125,
            30,
            31,
            40,
            41,
            0,
            16,
            17,
            5,
            16,
            17,
            257,
            16,
            17,
            20,
            21,
            0,
            32,
            33,
            42,
            43,
            578,
            124,
            125,
            34,
            35,
            44,
            45,
            0,
            20,
            21,
            5,
            20,
            21,
            257,
            20,
            21,
            16,
            17,
            0,
        )
        trial = deepcopy(game)
        for index in script:
            self.assertTrue(trial.ai_action_mask()[index])
            trial.apply_ai_action(index)
            validate_game(trial)
        actor = trial.players[0]
        self.assertEqual(trial.projected_scores(), game.projected_scores())
        self.assertEqual(
            (
                actor.general_stock_squares,
                actor.personal_supply_squares,
                actor.general_stock_circles,
                actor.personal_supply_circles,
            ),
            (1, 8, 2, 0),
        )
        self.assertEqual(
            {
                i
                for i, (_, _, post) in enumerate(post_contexts_by_slot(trial))
                if post.owner is actor
            },
            {0, 16, 17},
        )
        trajectory = self._collect_scripted_reward_trace(game, script)
        self.assertEqual(trajectory.move_claim_conversions, 0)
        self.assertTrue(
            all(decision.player_reward_deltas[0] == 0 for decision in trajectory.decisions)
        )

    def test_no_replacement_route_penalizes_only_responsible_player(self):
        game = load_game(STATE)
        responsible_player = game.current_player
        game.replace_bonus_marker = 1
        game.pending_bonus_markers = ["SwapOffice"]
        responsible_player.actions_remaining = 0
        responsible_player.ending_turn = True
        for route in game.selected_map.routes:
            if route.has_tradesmen():
                continue
            post = next(post for post in route.posts if not post.is_owned())
            post.claim(responsible_player, post.required_shape or "square")

        callback = mock.Mock()
        trainer = self.trainer()
        with mock.patch("training.self_play.load_game", return_value=game):
            trajectory = trainer.collect_game(STATE, failure_callback=callback)

        responsible_index = game.current_player_index
        expected_rewards = [0.0] * len(game.players)
        expected_rewards[responsible_index] = NO_REPLACEMENT_ROUTE_PENALTY
        self.assertEqual(trajectory.terminal_rewards, tuple(expected_rewards))
        self.assertEqual(trajectory.winner_indices, ())
        self.assertEqual(trajectory.completion_reason, "no_replacement_route")
        self.assertEqual(trainer.progress.completed_games, 0)
        callback.assert_called_once()

    def test_complete_trajectory_uses_acting_players_visible_observation(self):
        game = load_game(STATE)
        expected = ObservationEncoder().build(game)
        expected_mask = training_action_mask(
            game, disable_move_action=True, move_general_stock_threshold=0
        )
        trainer = self.trainer()
        before = tuple(parameter.detach().clone() for parameter in trainer.model.parameters())

        trajectory = trainer.collect_game(STATE)

        self.assertTrue(trajectory.decisions)
        decision = trajectory.decisions[0]
        self.assertEqual(decision.acting_player_index, expected.observer_index)
        self.assertTrue(torch.equal(decision.observation, expected.features))
        self.assertTrue(torch.equal(decision.legal_action_mask, expected_mask))
        self.assertEqual(decision.policy_tier, trajectory.seat_tiers[decision.acting_player_index])
        self.assertIn(decision.policy_tier, {1, 2, 3, 4, 5})
        self.assertTrue(
            all(
                torch.equal(old, current)
                for old, current in zip(before, trainer.model.parameters())
            )
        )
        expected_move_ratio = (
            trajectory.move_action_count / trajectory.spent_action_count
            if trajectory.spent_action_count
            else None
        )
        self.assertEqual(trajectory.move_ratio, expected_move_ratio)
        self.assertLessEqual(
            trajectory.move_claim_conversions,
            trajectory.moves_creating_claimable_route,
        )
        expected_conversion_rate = (
            trajectory.move_claim_conversions / trajectory.moves_creating_claimable_route
            if trajectory.moves_creating_claimable_route
            else None
        )
        self.assertEqual(
            trajectory.move_claim_conversion_rate,
            expected_conversion_rate,
        )
        capacity_move_count = sum(
            getattr(trajectory, f"normal_move_effective_capacity_{capacity}_moves")
            for capacity in range(1, 6)
        )
        capacity_depth_count = sum(
            getattr(trajectory, f"normal_move_capacity_{capacity}_moved_{pieces_moved}")
            for capacity in range(1, 6)
            for pieces_moved in range(1, capacity + 1)
        )
        self.assertEqual(capacity_move_count, trajectory.move_action_count)
        self.assertEqual(capacity_depth_count, trajectory.move_action_count)
        for capacity in range(1, 6):
            self.assertEqual(
                sum(
                    getattr(trajectory, f"normal_move_capacity_{capacity}_moved_{pieces_moved}")
                    for pieces_moved in range(1, capacity + 1)
                ),
                getattr(trajectory, f"normal_move_effective_capacity_{capacity}_moves"),
            )

    def test_evaluation_keeps_tiers_but_disables_epsilon(self):
        trainer = self.trainer()
        selected_tiers = []
        select_action = trainer._select_action

        def capture_tier(scores, legal_indices, tier, equivalent_groups=None):
            selected_tiers.append(tier)
            return select_action(scores, legal_indices, tier, equivalent_groups)

        trainer._select_action = capture_tier
        trainer.collect_game(STATE, evaluation=True)

        self.assertTrue(selected_tiers)
        self.assertTrue(all(tier.epsilon == 0 for tier in selected_tiers))
        self.assertTrue(all(tier.top_k in (2, 4, 6, 8, 10) for tier in selected_tiers))

    def test_default_tiers_use_narrower_top_k_with_unchanged_epsilon(self):
        trainer = self.trainer()
        tiers = tuple(trainer._tier(number) for number in range(1, 6))

        self.assertEqual([tier.top_k for tier in tiers], [2, 4, 6, 8, 10])
        self.assertEqual([tier.epsilon for tier in tiers], [0.05, 0.10, 0.20, 0.35, 0.35])

    def test_zero_epsilon_training_overrides_every_tier_without_changing_top_k(self):
        trainer = self.trainer(seed=314)
        normal = trainer._assign_training_tiers(3)
        trainer = self.trainer(seed=314)
        zero_epsilon = trainer._assign_training_tiers(3, zero_epsilon=True)

        self.assertEqual(
            [(tier.number, tier.top_k) for tier in zero_epsilon],
            [(tier.number, tier.top_k) for tier in normal],
        )
        self.assertTrue({1, 2}.issubset(tier.number for tier in normal))
        self.assertEqual(
            len({tier.number for tier in normal} & {3, 4, 5}),
            1,
        )
        self.assertEqual(
            [tier.epsilon for tier in normal],
            [trainer.config.tier_epsilons[tier.number - 1] for tier in normal],
        )
        self.assertTrue(all(tier.epsilon == 0 for tier in zero_epsilon))

    def test_zero_epsilon_game_keeps_rank_weighted_top_k_and_trains(self):
        trainer = self.trainer(seed=315)
        selected_tiers = []
        select_action = trainer._select_action

        def capture_tier(scores, legal_indices, tier, equivalent_groups=None):
            selected_tiers.append(tier)
            return select_action(scores, legal_indices, tier, equivalent_groups)

        trainer._select_action = capture_tier
        trajectory = trainer.collect_game(STATE, zero_epsilon=True)
        before = tuple(parameter.detach().clone() for parameter in trainer.model.parameters())

        loss = trainer.update_model((trajectory,))

        self.assertEqual(trajectory.training_exploration_mode, ZERO_EPSILON_EXPLORATION_MODE)
        self.assertTrue(selected_tiers)
        self.assertTrue(all(tier.epsilon == 0 for tier in selected_tiers))
        self.assertTrue(all(tier.top_k in (2, 4, 6, 8, 10) for tier in selected_tiers))
        self.assertTrue(all(not decision.used_epsilon for decision in trajectory.decisions))
        self.assertGreater(loss, 0)
        self.assertTrue(
            any(
                not torch.equal(old, current)
                for old, current in zip(before, trainer.model.parameters())
            )
        )

    def test_update_changes_shared_model_only_after_completed_game(self):
        trainer = self.trainer()
        trajectory = trainer.collect_game(STATE)
        before = tuple(parameter.detach().clone() for parameter in trainer.model.parameters())

        loss = trainer.update_model((trajectory,))

        self.assertGreater(loss, 0)
        self.assertTrue(
            any(
                not torch.equal(old, current)
                for old, current in zip(before, trainer.model.parameters())
            )
        )
        self.assertEqual(trainer.progress.completed_games, 1)
        self.assertEqual(trainer.progress.training_updates, 1)

    def test_long_game_receives_four_bounded_updates(self):
        trainer = self.trainer()
        trainer.config = replace(
            trainer.config,
            decision_batch_size=10,
            normal_max_training_decisions=40,
            early_max_training_decisions=80,
        )
        trajectory = trainer.collect_game(STATE)
        trajectory = replace(
            trajectory,
            decisions=tuple(
                replace(
                    trajectory.decisions[index % len(trajectory.decisions)],
                    action_index=index,
                    movement_workflow_id=None,
                )
                for index in range(40)
            ),
        )

        trainer.update_model((trajectory,))

        self.assertEqual(trainer.progress.training_updates, 4)

    def test_long_game_samples_are_bounded_and_non_overlapping(self):
        trainer = self.trainer()
        trainer.config = replace(trainer.config, decision_batch_size=4)
        decisions = [
            training_decision(
                index,
                0,
                (0,),
                0,
                movement_workflow_id=1 if index in (1, 2, 3) else None,
            )
            for index in range(8)
        ]
        mark_movement_workflow_target(decisions, 1, -1500)

        batches = trainer._training_batches(decisions)
        selected_actions = [decision.action_index for batch in batches for decision in batch]

        self.assertEqual(tuple(map(len, batches)), (4, 4))
        self.assertEqual(len(selected_actions), len(set(selected_actions)))
        self.assertTrue({1, 3, 7}.issubset(selected_actions))
        self.assertTrue(
            any(
                {1, 2, 3}.issubset(decision.action_index for decision in batch) for batch in batches
            )
        )

    def test_very_long_game_uses_four_bounded_updates(self):
        trainer = self.trainer()
        trainer.config = replace(
            trainer.config, decision_batch_size=4, normal_max_training_decisions=16
        )
        decisions = tuple(training_decision(index, 0, (0,), 0) for index in range(20))

        batches = trainer._training_batches(decisions)

        self.assertEqual(len(batches), 4)
        self.assertEqual(sum(map(len, batches)), 16)
        self.assertTrue(all(len(batch) <= 4 for batch in batches))

    def test_training_decision_caps_are_selected_from_curriculum_maturity(self):
        trainer = self.trainer()

        self.assertEqual(
            trainer._trajectory_training_decision_cap("mid"),
            1_024,
        )
        self.assertEqual(
            trainer._trajectory_training_decision_cap("fresh"),
            4_096,
        )
        self.assertEqual(
            trainer._trajectory_training_decision_cap("early"),
            4_096,
        )

    def test_fresh_coverage_uses_four_optimizer_updates(self):
        for decision_count, expected_sampled in ((31, 31), (113, 113), (187, 128)):
            with self.subTest(decision_count=decision_count):
                trainer = SelfPlayTrainer(
                    model=TinyDualHead().to(device),
                    config=TrainingConfig(
                        seed=811,
                        decision_batch_size=8,
                        normal_max_training_decisions=16,
                        fresh_max_training_decisions=128,
                        early_max_training_decisions=64,
                    ),
                )
                trajectory = mock.Mock(
                    completed=True, decisions=tiny_training_decisions(decision_count)
                )
                with mock.patch.object(
                    trainer.optimizer,
                    "step",
                    wraps=trainer.optimizer.step,
                ) as optimizer_step:
                    trainer.update_model((trajectory,), curriculum_maturities=("fresh",))

                coverage = trainer.last_training_sample_coverage[0]
                self.assertEqual(coverage.total_decisions, decision_count)
                self.assertEqual(coverage.sampled_decisions, expected_sampled)
                self.assertEqual(optimizer_step.call_count, 4)
                self.assertEqual(trainer.progress.training_updates, 4)
                self.assertEqual(trainer.progress.policy_training_updates, 4)

    def test_fresh_gradient_accumulation_matches_unsplit_effective_batch(self):
        config = TrainingConfig(seed=812, max_gradient_norm=1_000_000.0)
        accumulated = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        unsplit = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        unsplit.model.load_state_dict(accumulated.model.state_dict())
        decisions = tiny_training_decisions(300)

        accumulated_losses = accumulated._optimize_effective_batch(
            decisions,
            microbatch_size=256,
        )
        unsplit_losses = unsplit._optimize_effective_batch(
            decisions,
            microbatch_size=len(decisions),
        )

        for actual, expected in zip(accumulated_losses, unsplit_losses):
            self.assertAlmostEqual(actual, expected, places=5)
        for actual, expected in zip(accumulated.model.parameters(), unsplit.model.parameters()):
            self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))

    def test_case_a_gradient_accumulation_matches_unsplit_effective_batch(self):
        config = TrainingConfig(seed=813, max_gradient_norm=1_000_000.0)
        accumulated = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        unsplit = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        unsplit.model.load_state_dict(accumulated.model.state_dict())
        decisions = list(tiny_training_decisions(300))
        for index in (0, 299):
            decisions[index] = replace(
                decisions[index],
                case_a_pickup_action_groups=((0,),),
                case_a_placement_action_groups=((1,), (2, 3)),
            )

        accumulated_losses = accumulated._optimize_effective_batch(
            decisions,
            microbatch_size=256,
        )
        unsplit_losses = unsplit._optimize_effective_batch(
            decisions,
            microbatch_size=len(decisions),
        )

        for actual, expected in zip(accumulated_losses, unsplit_losses):
            self.assertAlmostEqual(actual, expected, places=5)
        for actual, expected in zip(accumulated.model.parameters(), unsplit.model.parameters()):
            self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))

    def test_move_continuation_gradient_accumulation_matches_unsplit_effective_batch(self):
        config = TrainingConfig(seed=8_153, max_gradient_norm=1_000_000.0)
        accumulated = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        unsplit = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        unsplit.model.load_state_dict(accumulated.model.state_dict())
        decisions = list(tiny_training_decisions(300))
        for index, depth in ((0, 2), (299, 3)):
            decisions[index] = replace(
                decisions[index],
                move_continuation_pickup_action_groups=((0,), (1,)),
                move_continuation_placement_action_groups=((2,), (3,)),
                move_continuation_pickup_depth=depth,
            )

        accumulated_losses = accumulated._optimize_effective_batch(
            decisions,
            microbatch_size=256,
        )
        unsplit_losses = unsplit._optimize_effective_batch(
            decisions,
            microbatch_size=len(decisions),
        )

        for actual, expected in zip(accumulated_losses, unsplit_losses):
            self.assertAlmostEqual(actual, expected, places=5)
        for actual, expected in zip(accumulated.model.parameters(), unsplit.model.parameters()):
            self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))

    def test_all_pickup_depth_gradient_accumulation_matches_unsplit_effective_batch(self):
        config = TrainingConfig(seed=8_154, max_gradient_norm=1_000_000.0)
        accumulated = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        unsplit = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        unsplit.model.load_state_dict(accumulated.model.state_dict())
        decisions = list(tiny_training_decisions(520))
        for index, depth in ((0, 1), (255, 2), (256, 3), (519, 4)):
            if depth == 1:
                decisions[index] = replace(
                    decisions[index],
                    case_a_pickup_action_groups=((0,), (1,)),
                    case_a_placement_action_groups=((2,), (3,)),
                )
            else:
                decisions[index] = replace(
                    decisions[index],
                    move_continuation_pickup_action_groups=((0,), (1,)),
                    move_continuation_placement_action_groups=((2,), (3,)),
                    move_continuation_pickup_depth=depth,
                )

        accumulated_losses = accumulated._optimize_effective_batch(
            decisions,
            microbatch_size=256,
        )
        unsplit_losses = unsplit._optimize_effective_batch(
            decisions,
            microbatch_size=len(decisions),
        )

        for actual, expected in zip(accumulated_losses, unsplit_losses):
            self.assertAlmostEqual(actual, expected, places=5)
        for actual, expected in zip(accumulated.model.parameters(), unsplit.model.parameters()):
            self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))

    def test_independent_stream_clipping_matches_split_and_unsplit_effective_batch(self):
        config = TrainingConfig(seed=8_155, max_gradient_norm=0.05)
        split = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        unsplit = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        unsplit.model.load_state_dict(split.model.state_dict())
        decisions = list(tiny_training_decisions(300))
        decisions[0] = replace(decisions[0], reward_to_go=100_000.0)
        decisions[299] = replace(
            decisions[299],
            reward_to_go=-100_000.0,
            move_continuation_pickup_action_groups=((0,), (1,)),
            move_continuation_placement_action_groups=((2,), (3,)),
            move_continuation_pickup_depth=3,
        )

        captured = []

        def capture(parameters, move_gradients, max_norm):
            primary = tuple(
                None if parameter.grad is None else parameter.grad.detach().clone()
                for parameter in parameters
            )
            move = tuple(
                None if gradient is None else gradient.detach().clone()
                for gradient in move_gradients
            )
            metrics = independently_clip_and_combine_q_gradients(
                parameters,
                move_gradients,
                max_norm,
            )
            final = tuple(
                None if parameter.grad is None else parameter.grad.detach().clone()
                for parameter in parameters
            )
            captured.append((primary, move, final, metrics))
            return metrics

        with mock.patch(
            "training.self_play.independently_clip_and_combine_q_gradients",
            side_effect=capture,
        ):
            split._optimize_effective_batch(decisions, microbatch_size=256)
            unsplit._optimize_effective_batch(decisions, microbatch_size=len(decisions))

        split_streams, unsplit_streams = captured
        for stream_index in range(3):
            for split_gradient, unsplit_gradient in zip(
                split_streams[stream_index],
                unsplit_streams[stream_index],
            ):
                if split_gradient is None or unsplit_gradient is None:
                    self.assertIs(split_gradient, unsplit_gradient)
                else:
                    self.assertTrue(
                        torch.allclose(split_gradient, unsplit_gradient, atol=1e-5, rtol=1e-5)
                    )
        for field_name in split_streams[3].__dataclass_fields__:
            split_value = getattr(split_streams[3], field_name)
            unsplit_value = getattr(unsplit_streams[3], field_name)
            if split_value is None or unsplit_value is None:
                self.assertIs(split_value, unsplit_value)
            else:
                self.assertAlmostEqual(split_value, unsplit_value, places=5)
        for split_parameter, unsplit_parameter in zip(
            split.model.parameters(), unsplit.model.parameters()
        ):
            self.assertTrue(
                torch.allclose(split_parameter, unsplit_parameter, atol=1e-6, rtol=1e-5)
            )

    def test_below_threshold_split_stream_update_matches_combined_loss_update(self):
        config = TrainingConfig(seed=8_156, max_gradient_norm=1_000_000.0)
        split = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        combined = SelfPlayTrainer(model=TinyDualHead().to(device), config=config)
        combined.model.load_state_dict(split.model.state_dict())
        decisions = list(tiny_training_decisions(4))
        decisions[1] = replace(
            decisions[1],
            move_continuation_pickup_action_groups=((0,), (1,)),
            move_continuation_placement_action_groups=((2,), (3,)),
            move_continuation_pickup_depth=2,
        )

        split._optimize_effective_batch(decisions, microbatch_size=len(decisions))
        q_loss, policy_loss, _total_loss = combined._decision_batch_losses(decisions)
        combined._backward_independent_losses(q_loss, policy_loss)
        combined.optimizer.step()

        for split_parameter, combined_parameter in zip(
            split.model.parameters(), combined.model.parameters()
        ):
            self.assertTrue(
                torch.allclose(split_parameter, combined_parameter, atol=1e-6, rtol=1e-5)
            )

    def test_case_a_training_telemetry_counts_sampled_states_and_violations(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=814, max_gradient_norm=1_000_000.0),
        )
        decisions = tuple(
            replace(
                decision,
                case_a_pickup_action_groups=((0,),),
                case_a_placement_action_groups=((1,), (2, 3)),
            )
            for decision in tiny_training_decisions(3)
        )
        trajectory = mock.Mock(completed=True, decisions=decisions)

        trainer.update_model((trajectory,), curriculum_maturities=("mid",))

        self.assertEqual(trainer.progress.last_case_a_family_ranking_samples, 3)
        self.assertIsNotNone(trainer.progress.last_case_a_family_ranking_loss)
        self.assertGreaterEqual(
            trainer.progress.last_case_a_family_ranking_violating_samples,
            0,
        )
        self.assertIsNotNone(trainer.progress.last_case_a_family_ranking_violation_fraction)
        self.assertIsNone(trainer.progress.last_case_a_family_ranking_mean_violating_placements)
        self.assertIsNotNone(trainer.progress.last_case_a_family_ranking_mean_violating_pairs)
        self.assertIsNotNone(
            trainer.progress.last_case_a_family_ranking_mean_violating_pair_fraction
        )
        self.assertIsNotNone(
            trainer.progress.last_case_a_family_ranking_all_pickups_above_all_placements_fraction
        )
        self.assertIsNotNone(trainer.progress.last_case_a_family_ranking_q1_pickup_fraction)
        self.assertIsNotNone(trainer.progress.last_case_a_family_ranking_worst_pickup_q_mean)
        self.assertIsNotNone(trainer.progress.last_case_a_family_ranking_best_placement_q_mean)
        self.assertIsNotNone(
            trainer.progress.last_case_a_family_ranking_worst_pickup_minus_best_placement_gap_mean
        )
        self.assertIsNotNone(trainer.progress.last_case_a_family_ranking_margin_satisfied_fraction)
        self.assertEqual(trainer.progress.last_move_pickup_ranking_samples, 3)
        self.assertEqual(trainer.progress.last_move_pickup_ranking_holding_1_samples, 3)
        self.assertIsNotNone(trainer.progress.last_move_pickup_ranking_holding_1_loss)
        self.assertEqual(trainer.progress.last_move_pickup_ranking_holding_2_samples, 0)
        self.assertEqual(trainer.progress.last_base_q_samples, 3)
        self.assertEqual(trainer.progress.last_move_continuation_base_q_samples, 0)
        self.assertEqual(trainer.progress.last_move_pickup_ranking_eligible_effective_batches, 1)
        self.assertEqual(trainer.progress.last_move_pickup_ranking_mean_present_depth_count, 1.0)
        self.assertAlmostEqual(
            trainer.progress.last_move_pickup_ranking_loss,
            trainer.progress.last_move_pickup_ranking_holding_1_loss,
            places=6,
        )
        self.assertAlmostEqual(
            trainer.progress.last_move_pickup_ranking_holding_1_weighted_contribution,
            trainer.progress.last_move_pickup_ranking_loss,
        )
        for metric in (
            "worst_pickup_q_mean",
            "best_pickup_q_mean",
            "best_placement_q_mean",
            "selected_pickup_q_mean",
            "ordinary_target_mean",
        ):
            self.assertIsNotNone(
                getattr(trainer.progress, f"last_move_pickup_ranking_holding_1_{metric}")
            )

    def test_move_continuation_training_telemetry_is_separate_by_pickup_depth(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=815, max_gradient_norm=1_000_000.0),
        )
        decisions = tuple(
            replace(
                decision,
                action_index=0,
                reward_to_go=target,
                local_training_target=local_target,
                move_continuation_pickup_action_groups=((0,), (1,)),
                move_continuation_placement_action_groups=((2,), (3,)),
                move_continuation_pickup_depth=depth,
            )
            for decision, (depth, target, local_target) in zip(
                tiny_training_decisions(3),
                (
                    (2, ALL_MOVE_TURN_LOCAL_TARGET, ALL_MOVE_TURN_LOCAL_TARGET),
                    (3, REPEATED_MOVE_LOCAL_TARGET, REPEATED_MOVE_LOCAL_TARGET),
                    (4, 7.0, None),
                ),
            )
        )
        trajectory = mock.Mock(completed=True, decisions=decisions)

        trainer.update_model((trajectory,), curriculum_maturities=("mid",))

        self.assertEqual(trainer.progress.last_move_continuation_family_ranking_samples, 3)
        self.assertEqual(
            trainer.progress.last_move_continuation_family_ranking_after_2_pickups,
            1,
        )
        self.assertEqual(
            trainer.progress.last_move_continuation_family_ranking_after_3_pickups,
            1,
        )
        self.assertEqual(
            trainer.progress.last_move_continuation_family_ranking_after_4_pickups,
            1,
        )
        self.assertIsNotNone(trainer.progress.last_move_continuation_family_ranking_loss)
        self.assertEqual(
            trainer.progress.last_move_continuation_best_pickup_ranking_loss,
            trainer.progress.last_move_continuation_family_ranking_loss,
        )
        self.assertIsNotNone(
            trainer.progress.last_move_continuation_family_ranking_violation_fraction
        )
        self.assertIsNotNone(
            trainer.progress.last_move_continuation_best_pickup_above_all_placements_fraction
        )
        self.assertIsNotNone(trainer.progress.last_move_continuation_q1_pickup_fraction)
        self.assertIsNotNone(
            trainer.progress.last_move_continuation_best_pickup_minus_best_placement_gap_mean
        )
        self.assertIsNotNone(
            trainer.progress.last_move_continuation_best_pickup_margin_satisfied_fraction
        )
        self.assertIsNotNone(
            trainer.progress.last_move_continuation_strict_worst_pickup_minus_best_placement_gap_mean
        )
        self.assertIsNotNone(
            trainer.progress.last_move_continuation_strict_margin_satisfied_fraction
        )
        self.assertEqual(trainer.progress.last_case_a_family_ranking_samples, 0)
        self.assertEqual(trainer.progress.last_move_pickup_ranking_samples, 3)
        self.assertIsNotNone(trainer.progress.last_move_pickup_ranking_loss)
        self.assertEqual(trainer.progress.last_move_pickup_ranking_eligible_effective_batches, 1)
        self.assertEqual(trainer.progress.last_move_pickup_ranking_mean_present_depth_count, 3.0)
        self.assertEqual(trainer.progress.last_base_q_samples, 3)
        self.assertEqual(trainer.progress.last_move_continuation_base_q_samples, 3)
        self.assertEqual(trainer.progress.last_move_continuation_base_q_h2_samples, 1)
        self.assertEqual(trainer.progress.last_move_continuation_base_q_h3_samples, 1)
        self.assertEqual(trainer.progress.last_move_continuation_base_q_h4_samples, 1)
        self.assertIsNotNone(
            trainer.progress.last_move_pickup_ranking_all_pickups_above_all_placements_fraction
        )
        self.assertIsNotNone(trainer.progress.last_move_pickup_ranking_margin_satisfied_fraction)
        for depth in (2, 3, 4):
            with self.subTest(depth=depth):
                prefix = f"last_move_pickup_ranking_holding_{depth}"
                self.assertEqual(getattr(trainer.progress, f"{prefix}_samples"), 1)
                self.assertIsNotNone(getattr(trainer.progress, f"{prefix}_loss"))
                self.assertIsNotNone(getattr(trainer.progress, f"{prefix}_q1_pickup_fraction"))
                self.assertIsNotNone(
                    getattr(
                        trainer.progress,
                        f"{prefix}_all_pickups_above_all_placements_fraction",
                    )
                )
                self.assertIsNotNone(
                    getattr(trainer.progress, f"{prefix}_margin_satisfied_fraction")
                )
                self.assertIsNotNone(getattr(trainer.progress, f"{prefix}_weighted_contribution"))
                self.assertIsNotNone(
                    getattr(
                        trainer.progress,
                        f"{prefix}_worst_pickup_minus_best_placement_gap_mean",
                    )
                )
                for metric in (
                    "best_pickup_ranking_loss",
                    "best_pickup_minus_best_placement_gap_mean",
                    "best_pickup_margin_satisfied_fraction",
                    "strict_worst_pickup_minus_best_placement_gap_mean",
                    "strict_margin_satisfied_fraction",
                ):
                    self.assertIsNotNone(getattr(trainer.progress, f"{prefix}_{metric}"))
                self.assertEqual(
                    getattr(trainer.progress, f"{prefix}_loss"),
                    getattr(trainer.progress, f"{prefix}_best_pickup_ranking_loss"),
                )
                self.assertEqual(
                    getattr(
                        trainer.progress,
                        f"{prefix}_worst_pickup_minus_best_placement_gap_mean",
                    ),
                    getattr(
                        trainer.progress,
                        f"{prefix}_strict_worst_pickup_minus_best_placement_gap_mean",
                    ),
                )
                self.assertEqual(
                    getattr(trainer.progress, f"{prefix}_margin_satisfied_fraction"),
                    getattr(trainer.progress, f"{prefix}_strict_margin_satisfied_fraction"),
                )
                for metric in (
                    "worst_pickup_q_mean",
                    "best_pickup_q_mean",
                    "best_placement_q_mean",
                    "selected_pickup_q_mean",
                    "ordinary_target_mean",
                    "selected_q_minus_ordinary_target_mean",
                    "base_q_pushes_selected_up_fraction",
                    "base_q_pushes_selected_down_fraction",
                    "selected_pickup_is_worst_fraction",
                    "ranking_hinge_active_fraction",
                    "base_q_ranking_direct_opposition_fraction",
                ):
                    self.assertIsNotNone(getattr(trainer.progress, f"{prefix}_{metric}"))
        self.assertEqual(
            trainer.progress.last_move_pickup_ranking_holding_2_ordinary_target_mean,
            ALL_MOVE_TURN_LOCAL_TARGET,
        )
        self.assertEqual(
            trainer.progress.last_move_pickup_ranking_holding_3_ordinary_target_mean,
            REPEATED_MOVE_LOCAL_TARGET,
        )
        self.assertEqual(
            trainer.progress.last_move_pickup_ranking_holding_2_all_move_turn_hard_target_samples,
            1,
        )
        self.assertEqual(
            trainer.progress.last_move_pickup_ranking_holding_3_repeated_move_hard_target_samples,
            1,
        )
        self.assertEqual(
            trainer.progress.last_move_pickup_ranking_holding_4_ordinary_reward_to_go_samples,
            1,
        )
        self.assertAlmostEqual(
            sum(
                getattr(
                    trainer.progress,
                    f"last_move_pickup_ranking_holding_{depth}_weighted_contribution",
                )
                or 0.0
                for depth in range(1, 5)
            ),
            trainer.progress.last_move_pickup_ranking_loss,
            places=6,
        )

    def test_pointless_final_placement_training_telemetry_counts_eligible_samples(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=816, max_gradient_norm=1_000_000.0),
        )
        first, second = tiny_training_decisions(2)
        decisions = (
            replace(
                first,
                model_rank=1,
                pointless_final_restorative_action_group=(0,),
                pointless_final_nonpointless_action_groups=((1,), (2, 3)),
                pointless_final_placement_type="exact_restoration",
                pointless_final_placement_piece_count=1,
            ),
            replace(
                second,
                model_rank=2,
                pointless_final_restorative_action_group=(1,),
                pointless_final_nonpointless_action_groups=((0,), (2, 3)),
                pointless_final_placement_type="equivalent_rearrangement",
                pointless_final_placement_piece_count=2,
            ),
        )
        trajectory = mock.Mock(completed=True, decisions=decisions)

        trainer.update_model((trajectory,), curriculum_maturities=("mid",))

        self.assertEqual(
            trainer.progress.last_pointless_final_placement_ranking_samples,
            2,
        )
        self.assertIsNotNone(trainer.progress.last_pointless_final_placement_ranking_loss)
        self.assertEqual(
            trainer.progress.last_pointless_final_placement_restorative_q1_fraction,
            0.5,
        )
        self.assertIsNotNone(
            trainer.progress.last_pointless_final_placement_margin_satisfied_fraction
        )
        self.assertIsNotNone(trainer.progress.last_pointless_final_placement_q_gap_mean)
        self.assertEqual(
            trainer.progress.last_pointless_final_placement_immediate_q_undo_samples,
            1,
        )
        self.assertEqual(
            trainer.progress.last_pointless_final_placement_multi_piece_samples,
            1,
        )
        self.assertEqual(
            trainer.progress.last_pointless_final_placement_exact_restoration_samples,
            1,
        )
        self.assertEqual(
            trainer.progress.last_pointless_final_placement_equivalent_rearrangement_samples,
            1,
        )

    def test_normal_long_trajectory_samples_at_most_1024_decisions(self):
        trainer = self.trainer()
        decisions = tuple(training_decision(index, 0, (0,), 0) for index in range(2_500))

        batches = trainer._training_batches(
            decisions,
            max_training_decisions=trainer.config.normal_max_training_decisions,
        )

        self.assertEqual(len(batches), 4)
        self.assertEqual(sum(map(len, batches)), 1_024)

    def test_early_sampling_retains_unique_decisions_and_targets_across_octiles(self):
        trainer = self.trainer()
        decisions = tuple(
            replace(training_decision(0, 0, (0,), 0, turn=index), reward_to_go=float(index + 100))
            for index in range(5_000)
        )
        targets_before = tuple(decision.reward_to_go for decision in decisions)

        batches = trainer._early_training_batches(decisions)
        selected = [decision for batch in batches for decision in batch]

        self.assertEqual(len(batches), 16)
        self.assertEqual(len(selected), 4_096)
        self.assertEqual(len({decision.game_turn_number for decision in selected}), len(selected))
        self.assertEqual(trainer._sampled_octiles(decisions, batches), (512,) * 8)
        self.assertEqual(
            [decision.reward_to_go for decision in selected],
            [targets_before[decision.game_turn_number] for decision in selected],
        )
        self.assertEqual(tuple(decision.reward_to_go for decision in decisions), targets_before)

    def test_early_sampling_redistributes_capacity_around_cross_section_workflow(self):
        trainer = self.trainer()
        decisions = [training_decision(index, 0, (0,), 0) for index in range(4_800)]
        for index in range(500, 701):
            decisions[index] = replace(decisions[index], movement_workflow_id=7)

        batches = trainer._early_training_batches(decisions)

        self.assertEqual(sum(map(len, batches)), 4_096)
        self.assertLessEqual(max(map(len, batches)), trainer.config.decision_batch_size)

    def test_early_sampling_keeps_cross_boundary_movement_workflow_together(self):
        trainer = self.trainer()
        decisions = [training_decision(index, 0, (0,), 0) for index in range(5_000)]
        for index in range(622, 629):
            decisions[index] = replace(
                decisions[index],
                movement_workflow_id=11,
                local_training_target=-1_500,
                reward_to_go=-1_500,
            )

        batches = trainer._early_training_batches(decisions)
        workflow_batches = [
            batch
            for batch in batches
            if any(decision.movement_workflow_id == 11 for decision in batch)
        ]

        self.assertEqual(len(workflow_batches), 1)
        self.assertEqual(
            sum(decision.movement_workflow_id == 11 for decision in workflow_batches[0]),
            7,
        )

    def test_trajectory_shorter_than_early_cap_uses_every_decision(self):
        trainer = self.trainer()
        decisions = tuple(training_decision(index, 0, (0,), 0) for index in range(700))

        batches = trainer._early_training_batches(decisions)

        self.assertEqual(sum(map(len, batches)), len(decisions))

    def test_configured_cap_is_honored_below_batch_size(self):
        trainer = self.trainer()
        decisions = tuple(training_decision(index, 0, (0,), 0) for index in range(200))

        batches = trainer._training_batches(decisions, max_training_decisions=100)

        self.assertEqual(sum(map(len, batches)), 100)

    def test_sampling_retains_priority_and_final_groups_without_changing_targets(self):
        trainer = self.trainer()
        trainer.config = replace(trainer.config, decision_batch_size=4)
        decisions = [training_decision(index, 0, (0,), 0) for index in range(20)]
        decisions[5] = replace(decisions[5], immediate_reward=500.0, reward_to_go=123.0)
        decisions[6] = replace(decisions[6], local_training_target=-1500.0, reward_to_go=-1500.0)
        targets_before = tuple(
            (decision.immediate_reward, decision.reward_to_go, decision.local_training_target)
            for decision in decisions
        )

        batches = trainer._training_batches(decisions, max_training_decisions=8)
        selected_actions = {decision.action_index for batch in batches for decision in batch}

        self.assertTrue({5, 6, 19}.issubset(selected_actions))
        self.assertEqual(
            tuple(
                (decision.immediate_reward, decision.reward_to_go, decision.local_training_target)
                for decision in decisions
            ),
            targets_before,
        )

    def test_epsilon_explores_all_legal_actions(self):
        trainer = self.trainer()
        scores = torch.tensor([0.0, 5.0, 2.0])
        trainer.rng = mock.Mock()
        trainer.rng.random.return_value = 0.1
        trainer.rng.randrange.return_value = 1

        selection = trainer._select_action(scores, [1, 2], PolicyTier(3, 10, 0.2))

        self.assertEqual(selection.action_index, 2)
        self.assertTrue(selection.used_epsilon)
        self.assertEqual(selection.model_rank, 2)
        trainer.rng.randrange.assert_called_once_with(2)
        trainer.rng.choices.assert_not_called()

    def test_inverse_sqrt_rank_weights_and_normalization(self):
        raw = inverse_sqrt_rank_weights(5)
        normalized = normalized_rank_weights(5)

        self.assertEqual(raw, tuple(1.0 / math.sqrt(rank) for rank in range(1, 6)))
        self.assertAlmostEqual(sum(normalized), 1.0)
        self.assertAlmostEqual(normalized[0], 0.3094, places=4)
        self.assertAlmostEqual(normalized[4], 0.1384, places=4)

    def test_top_two_uses_normalized_rank_weighting(self):
        weights = normalized_rank_weights(2)

        self.assertAlmostEqual(weights[0], 0.5858, places=4)
        self.assertAlmostEqual(weights[1], 0.4142, places=4)

    def test_top_k_selects_with_inverse_sqrt_rank_weighting(self):
        trainer = self.trainer()
        scores = torch.tensor([0.0, 5.0, 2.0, 7.0])
        trainer.rng = mock.Mock()
        trainer.rng.random.return_value = 0.9
        trainer.rng.choices.return_value = [1]

        selection = trainer._select_action(scores, [1, 2, 3], PolicyTier(1, 2, 0.05))

        self.assertEqual(selection.action_index, 1)
        self.assertFalse(selection.used_epsilon)
        self.assertEqual(selection.model_rank, 2)
        self.assertEqual(selection.legal_action_count, 3)
        trainer.rng.choices.assert_called_once_with(
            range(2),
            weights=normalized_rank_weights(2),
            k=1,
        )

    def test_zero_epsilon_tier_one_is_not_greedy_top_one(self):
        trainer = self.trainer()
        scores = torch.tensor([0.0, 5.0, 2.0, 7.0])
        trainer.rng = mock.Mock()
        trainer.rng.random.return_value = 0.9
        trainer.rng.choices.return_value = [1]

        selection = trainer._select_action(scores, [1, 2, 3], PolicyTier(1, 2, 0.0))

        self.assertEqual(selection.model_rank, 2)
        self.assertEqual(selection.action_index, 1)
        self.assertFalse(selection.used_epsilon)
        trainer.rng.choices.assert_called_once_with(
            range(2), weights=normalized_rank_weights(2), k=1
        )

    def test_top_k_with_tied_scores_preserves_legal_group_order(self):
        trainer = self.trainer()
        scores = torch.tensor([0.0, 5.0, 5.0, 5.0])
        trainer.rng = mock.Mock()
        trainer.rng.random.return_value = 0.9

        for rank, expected_action in enumerate((3, 2)):
            trainer.rng.choices.return_value = [rank]
            selection = trainer._select_action(scores, [3, 2, 1], PolicyTier(1, 2, 0.05))
            self.assertEqual(selection.action_index, expected_action)
            self.assertEqual(selection.model_rank, rank + 1)

        self.assertEqual(
            trainer.rng.choices.call_args_list,
            [mock.call(range(2), weights=normalized_rank_weights(2), k=1)] * 2,
        )

    def test_effective_k_and_fully_random_tier(self):
        trainer = self.trainer()
        scores = torch.tensor([0.0, 5.0, 2.0])
        trainer.rng = mock.Mock()
        trainer.rng.reset_mock()
        trainer.rng.random.return_value = 0.9
        trainer.rng.choices.return_value = [1]

        selection = trainer._select_action(scores, [1, 2], PolicyTier(3, 10, 0.2))
        self.assertEqual(selection.action_index, 2)
        trainer.rng.choices.assert_called_once_with(
            range(2),
            weights=normalized_rank_weights(2),
            k=1,
        )

        trainer.rng.reset_mock()
        trainer.rng.random.return_value = 0.2
        trainer.rng.randrange.return_value = 0
        selection = trainer._select_action(scores, [1, 2], PolicyTier(5, None, 1.0))
        self.assertEqual(selection.action_index, 1)
        self.assertTrue(selection.used_epsilon)
        trainer.rng.randrange.assert_called_once_with(2)
        trainer.rng.choices.assert_not_called()

    def test_single_legal_action_is_always_selected(self):
        trainer = self.trainer()
        scores = torch.tensor([10.0, -5.0])

        selection = trainer._select_action(scores, [1], PolicyTier(1, 2, 0.05))

        self.assertEqual(selection.action_index, 1)
        self.assertEqual(selection.model_rank, 1)
        self.assertEqual(selection.legal_action_count, 1)

    def test_action_limit_returns_incomplete_diagnostics_without_training_decisions(self):
        trainer = self.trainer()
        trainer.config = replace(trainer.config, max_actions=1)

        with mock.patch(
            "training.self_play.finalize_all_move_turn",
            wraps=finalize_all_move_turn,
        ) as finalize_turn:
            trajectory = trainer.collect_game(STATE)

        finalize_turn.assert_called_once()
        self.assertEqual(trajectory.completion_reason, "action_limit")
        self.assertEqual(trajectory.terminal_rewards, (0.0, 0.0, 0.0))
        self.assertEqual(trajectory.decisions, ())
        self.assertFalse(trajectory.completed)
        replay = load_game(STATE)
        start_turn = replay.turn_number
        for index in trajectory.action_trace:
            replay.apply_ai_action(index)
        self.assertEqual(trajectory.turn_numbers, (start_turn, replay.turn_number))
        self.assertIs(trajectory.terminal_turn, False)
        self.assertEqual(trainer.progress.decisions, 0)
        self.assertEqual(trainer.progress.tier_games, {})
        self.assertEqual(trainer.progress.completed_games, 0)

    def test_loaded_one_piece_move_counts_original_piece_once_and_skips_missing_pickup_target(self):
        # The same one-piece opening on routes with two, three and four posts.
        for pickup, route_length, destination in ((0, 3, 3), (3, 4, 0), (7, 2, 0)):
            with self.subTest(route_length=route_length):
                game = create_headless_game(1, 3, seed=124)
                game.set_interactive_errors(False)
                for index in (pickup, 576, 576, 576, 576, 576, pickup):
                    self.assertTrue(game.ai_action_mask()[index])
                    game.apply_ai_action(index)
                    validate_game(game)
                self.assertIs(game.turn_phase, TurnPhase.MOVE_PIECES)
                self.assertTrue(validate_loaded_game(game))
                contexts = post_contexts_by_slot(game)
                self.assertEqual(len(contexts[pickup][1].posts), route_length)
                context = loaded_normal_move_context(game, contexts)
                self.assertEqual(context.movable_pieces_at_start, 1)
                self.assertEqual(len(context.origin_posts), 1)
                self.assertTrue(game.ai_action_mask()[destination])

                trainer = SelfPlayTrainer(
                    model=TinyDualHead(),
                    config=TrainingConfig(max_actions=1, disable_move_action=False),
                )
                scores = torch.zeros((1, ACTION_SPACE_SIZE))
                selection = ActionSelection(destination, False, 1, int(sum(game.ai_action_mask())))
                with (
                    mock.patch("training.self_play.load_game", return_value=deepcopy(game)),
                    mock.patch.object(
                        trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
                    ),
                    mock.patch.object(trainer, "_select_action", return_value=selection),
                    mock.patch.object(trainer, "_select_workflow_action", return_value=selection),
                    mock.patch("training.self_play.record_shadow_policy_metrics"),
                    mock.patch.object(trainer.optimizer, "step") as update,
                ):
                    trajectory = trainer.collect_game(
                        STATE, evaluation=True, capture_action_limit=True
                    )
                update.assert_not_called()
                self.assertEqual(trajectory.action_trace, (destination,))
                self.assertEqual(trajectory.completion_reason, "action_limit")
                self.assertEqual(trajectory.move_action_count, 1)
                self.assertEqual(trajectory.normal_move_movable_pieces_available_total, 1)
                self.assertEqual(trajectory.normal_move_effective_capacity_total, 1)
                self.assertEqual(trajectory.normal_move_pieces_moved_total, 1)
                self.assertEqual(trajectory.normal_move_unused_capacity_total, 0)
                self.assertEqual(trajectory.full_effective_capacity_moves, 1)
                self.assertEqual(trajectory.move1_utilization_penalties_applied, 0)
                self.assertIsNone(trajectory.decisions[0].local_training_target)

    def test_two_piece_move_penalty_requires_a_third_legal_pickup_on_all_maps(self):
        for map_num in (1, 2, 3):
            for book in (3, 4, 5):
                for available in (2, 3):
                    with self.subTest(map=map_num, book=book, available=available):
                        game = create_headless_game(map_num, 3, seed=124)
                        game.set_interactive_errors(False)
                        player = game.current_player
                        while player.book < book:
                            self.assertTrue(player.perform_upgrade("Book"))
                        contexts = post_contexts_by_slot(game)
                        ordinary = {}
                        for slot, (route_slot, route, post) in enumerate(contexts):
                            if (
                                post.region is None
                                and post.required_shape is None
                                and not route.required_circles
                            ):
                                ordinary.setdefault(route_slot, []).append(slot)
                        source, target = [slots for slots in ordinary.values() if len(slots) >= 3][
                            :2
                        ]
                        for slot in source[:available]:
                            contexts[slot][2].claim(player, "square")
                            player.general_stock_squares -= 1
                        validate_game(game)
                        script = (*source[:2], *target[:2])
                        replay = deepcopy(game)
                        for index in script:
                            self.assertTrue(replay.ai_action_mask()[index])
                            replay.apply_ai_action(index)
                            validate_game(replay)
                        trajectory = self._collect_scripted_reward_trace(game, script)
                        self.assertEqual(trajectory.move_action_count, 1)
                        self.assertEqual(trajectory.normal_move_nominal_capacity_total, book)
                        self.assertEqual(trajectory.normal_move_effective_capacity_total, available)
                        self.assertEqual(trajectory.normal_move_pieces_moved_total, 2)
                        expected = 0 if available == 2 else -100
                        self.assertEqual(
                            [
                                decision.local_training_adjustment
                                for decision in trajectory.decisions
                            ],
                            [expected] * len(script),
                        )

    def test_winning_useful_move_with_only_two_available_is_not_penalized(self):
        game = self._retained_move_credit_game()
        player = game.current_player
        self.assertTrue(player.perform_upgrade("Book"))
        player.start_turn()
        validate_game(game)
        trajectory = self._collect_scripted_reward_trace(
            game, (0, 1, 7, 8, 258), completed=True, evaluation=False
        )
        self.assertEqual(trajectory.final_scores, (23, 0, 0))
        self.assertEqual(trajectory.terminal_rewards, (2450, 0, 0))
        self.assertEqual(trajectory.spent_action_count, 2)
        self.assertEqual(trajectory.normal_move_nominal_capacity_total, 3)
        self.assertEqual(trajectory.normal_move_effective_capacity_total, 2)
        self.assertEqual(trajectory.linked_setup_credit_total, 25)
        self.assertEqual(
            [decision.local_training_adjustment for decision in trajectory.decisions],
            [0] * 5,
        )
        self.assertEqual(
            [decision.reward_to_go for decision in trajectory.decisions],
            [2456.25] * 4 + [2850],
        )

    def test_interleaved_full_book_three_move_is_not_penalized_as_two_piece_move(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        player.perform_upgrade("Book")
        self.assertEqual(player.book, 3)
        contexts = post_contexts_by_slot(game)
        for slot in (0, 1, 2):
            contexts[slot][2].claim(player, "square")
            player.general_stock_squares -= 1
        validate_game(game)

        # Two held at most, but three paid pickup events within one Move.
        script = (0, 1, 3, 2, 4, 5)
        replay = deepcopy(game)
        held_counts = []
        for index in script:
            self.assertTrue(replay.ai_action_mask()[index])
            replay.apply_ai_action(index)
            validate_game(replay)
            held_counts.append(len(replay.current_player.holding_pieces))
        self.assertEqual(held_counts, [1, 2, 1, 2, 1, 0])
        self.assertEqual(replay.current_player.paid_actions_spent_this_turn, 1)

        trajectory = self._collect_scripted_reward_trace(game, script)
        self.assertEqual(trajectory.move_action_count, 1)
        self.assertEqual(trajectory.normal_move_effective_capacity_total, 3)
        self.assertEqual(trajectory.normal_move_pieces_moved_total, 3)
        self.assertEqual(trajectory.normal_move_unused_capacity_total, 0)
        self.assertEqual(trajectory.full_effective_capacity_moves, 1)
        self.assertEqual(trajectory.under_effective_capacity_moves, 0)
        self.assertTrue(
            all(decision.local_training_adjustment == 0 for decision in trajectory.decisions)
        )

    def test_loaded_partial_move_preserves_visible_suffix_without_guessing_pickups(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        player.perform_upgrade("Book")
        contexts = post_contexts_by_slot(game)
        for slot in (0, 1, 2):
            contexts[slot][2].claim(player, "square")
            player.general_stock_squares -= 1
        validate_game(game)

        # Different invisible restorations leave exactly the same saved board.
        # A partial placement to a new post also leaves only one held piece.
        for prefix, suffix, legacy in (
            ((0, 1, 0), (3,), False),
            ((2, 1, 2), (3,), False),
            ((0, 1, 3), (2, 4, 5), False),
            ((0, 1, 3), (2, 4, 5), True),
        ):
            with self.subTest(prefix=prefix, legacy=legacy):
                saved = deepcopy(game)
                for index in prefix:
                    self.assertTrue(saved.ai_action_mask()[index])
                    saved.apply_ai_action(index)
                    validate_game(saved)
                if legacy:
                    saved.normal_move_pre_board_snapshot = None
                self.assertTrue(validate_loaded_game(saved))
                self.assertEqual(saved.turn_phase, TurnPhase.MOVE_PIECES)
                self.assertEqual(len(saved.current_player.holding_pieces), 1)
                self.assertEqual(saved.current_player.pieces_to_pickup, 1)
                self.assertIsNone(loaded_normal_move_context(saved, post_contexts_by_slot(saved)))

                result = self._collect_scripted_reward_trace(saved, suffix)
                self.assertEqual(result.spent_action_count, 1)
                self.assertEqual(result.move_action_count, 1)
                self.assertEqual(result.normal_move_pieces_moved_total, 0)
                self.assertEqual(result.normal_move_effective_capacity_total, 0)
                self.assertEqual(result.move_claim_conversions, 0)
                self.assertEqual(result.move1_utilization_penalties_applied, 0)
                workflow = result.decisions[0].movement_workflow_id
                self.assertIsNotNone(workflow)
                for decision in result.decisions:
                    self.assertEqual(decision.movement_workflow_id, workflow)
                    self.assertEqual(decision.immediate_reward, 0)
                    self.assertIsNone(decision.local_training_target)
                    self.assertEqual(decision.local_training_adjustment, 0)
                    self.assertFalse(decision.receives_terminal_credit)
                    self.assertFalse(decision.case_a_pickup_action_groups)
                    self.assertFalse(decision.move_continuation_pickup_action_groups)

        # A real claim after the visible placement earns its own reward, but
        # must not retroactively grant an unknown-prefix Move combo or terminal credit.
        saved = deepcopy(game)
        actor = saved.current_player
        office = saved.selected_map.routes[2].cities[0].offices[0]
        office.controller = actor
        office.owner_piece_shape = "square"
        office.color = actor.color
        actor.personal_supply_squares -= 1
        for index in (0, 1, 7):
            saved.apply_ai_action(index)
            validate_game(saved)
        self.assertTrue(validate_loaded_game(saved))
        result = self._collect_scripted_reward_trace(saved, (8, 258))
        self.assertEqual(result.spent_action_count, 2)
        self.assertEqual(result.move_claim_conversions, 0)
        self.assertEqual(result.move_claim_reward_awarded, 0)
        self.assertEqual(result.decisions[0].immediate_reward, 0)
        self.assertFalse(result.decisions[0].receives_terminal_credit)
        self.assertEqual(result.decisions[1].immediate_reward, 150)
        self.assertTrue(result.decisions[1].receives_terminal_credit)

        # The next complete Move is visible and retains the normal accounting.
        saved = deepcopy(game)
        for index in (0, 1, 3):
            saved.apply_ai_action(index)
        self.assertTrue(validate_loaded_game(saved))
        result = self._collect_scripted_reward_trace(saved, (2, 4, 5, 3, 4, 5, 6, 7, 8))
        self.assertEqual(result.spent_action_count, 2)
        self.assertEqual(result.move_action_count, 2)
        self.assertEqual(result.normal_move_pieces_moved_total, 3)
        self.assertEqual(result.normal_move_effective_capacity_total, 3)
        self.assertEqual(result.full_effective_capacity_moves, 1)
        self.assertNotEqual(
            result.decisions[0].movement_workflow_id, result.decisions[3].movement_workflow_id
        )

    def test_final_interaction_at_cap_is_only_a_timeout_when_unfinished(self):
        fixture = generate_near_term_win(14_000_042, max_attempts=2)
        game = fixture.game
        game.set_interactive_errors(False)
        winner = game.current_player_index
        for index in fixture.action_indices[:-1]:
            game.apply_ai_action(index)
        income = next(
            action for action in game.get_legal_actions() if isinstance(action, IncomeInteraction)
        )
        for index, reason, evaluation in (
            (fixture.action_indices[-1], "20_points", True),
            (fixture.action_indices[-1], "20_points", False),
            (DEFAULT_ACTION_CODEC.encode(income), "action_limit", True),
        ):
            with self.subTest(reason=reason, evaluation=evaluation):
                trainer = SelfPlayTrainer(
                    model=TinyDualHead(), config=TrainingConfig(max_actions=1)
                )
                scores = torch.zeros((1, ACTION_SPACE_SIZE))
                selected = ActionSelection(index, False, 1, int(sum(game.ai_action_mask())))
                failure_callback = mock.Mock()
                with (
                    mock.patch("training.self_play.load_game", return_value=deepcopy(game)),
                    mock.patch.object(
                        trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
                    ),
                    mock.patch.object(trainer, "_select_action", return_value=selected),
                    mock.patch("training.self_play.record_shadow_policy_metrics"),
                ):
                    trajectory = trainer.collect_game(
                        STATE,
                        evaluation=evaluation,
                        capture_action_limit=True,
                        failure_callback=failure_callback,
                    )

                completed = reason == "20_points"
                self.assertEqual(trajectory.completion_reason, reason)
                self.assertEqual(trajectory.completed, completed)
                self.assertEqual(len(trajectory.decisions), 1)
                self.assertEqual(trainer.progress.decisions, int(completed))
                self.assertEqual(trajectory.action_trace, (index,))
                replay = deepcopy(game)
                replay.apply_ai_action(index)
                self.assertEqual(trajectory.turn_numbers, (game.turn_number, replay.turn_number))
                self.assertIs(trajectory.terminal_turn, completed)
                self.assertEqual(trajectory.winner_indices, (winner,) if completed else ())
                self.assertEqual(trainer.progress.completed_games, int(completed))
                self.assertEqual(trainer.progress.game_completion_failures, int(not completed))
                self.assertEqual(failure_callback.call_count, int(not completed))

    def test_optimizer_rejects_unfinished_even_in_a_mixed_batch(self):
        trainer = SelfPlayTrainer(model=TinyDualHead())
        eligible = mock.Mock(completed=True, decisions=(object(),))
        unfinished = mock.Mock(completed=False, decisions=(object(),))
        with (
            mock.patch.object(trainer.model, "train") as train,
            mock.patch.object(trainer.optimizer, "step") as step,
            self.assertRaisesRegex(TrainingRunError, "unfinished trajectory"),
        ):
            trainer.update_model((eligible, unfinished))
        train.assert_not_called()
        step.assert_not_called()
        self.assertEqual(trainer.progress.training_updates, 0)

    def test_direct_train_rejects_unfinished_episode(self):
        trainer = SelfPlayTrainer(model=TinyDualHead())
        unfinished = mock.Mock(completed=False, decisions=(object(),))
        with (
            mock.patch.object(trainer, "collect_game", return_value=unfinished) as collect,
            mock.patch.object(trainer.optimizer, "step") as step,
            self.assertRaisesRegex(TrainingRunError, "unfinished trajectory"),
        ):
            trainer.train((STATE,), episodes=2)
        collect.assert_called_once()
        step.assert_not_called()
        self.assertEqual(trainer.progress.training_updates, 0)

    def test_completed_trajectory_after_ten_thousand_interactions_keeps_terminal_reward(self):
        trainer = self.trainer()
        trajectory = trainer._complete_trajectory(
            (training_decision(1, 0, (0,), 0),),
            (5_000.0,),
            (50,),
            (0,),
            tuple(range(10_001)),
            (PolicyTier(1, 2, 0.05),),
        )

        self.assertEqual(trajectory.terminal_rewards, (5_000.0,))
        self.assertEqual(trajectory.decisions[0].reward_to_go, 5_000.0)
        self.assertEqual(len(trajectory.action_trace), 10_001)

    def test_workflow_selection_uses_tier_top_k_weighting_and_epsilon(self):
        trainer = self.trainer()
        scores = torch.tensor([0.0, 40.0, 20.0, 30.0, 10.0])
        legal = [1, 2, 3, 4]

        trainer.rng = mock.Mock()
        trainer.rng.random.return_value = 0.90
        trainer.rng.choices.return_value = [1]
        selection = trainer._select_workflow_action(
            scores,
            legal,
            PolicyTier(1, 2, 0.05),
        )
        self.assertEqual(selection.action_index, 3)
        self.assertEqual(selection.model_rank, 2)
        self.assertFalse(selection.used_epsilon)
        trainer.rng.choices.assert_called_once_with(
            range(2),
            weights=normalized_rank_weights(2),
            k=1,
        )

        trainer.rng = mock.Mock()
        trainer.rng.random.return_value = 0.10
        trainer.rng.randrange.return_value = 3
        selection = trainer._select_workflow_action(
            scores,
            legal,
            PolicyTier(3, 10, 0.20),
        )
        self.assertEqual(selection.action_index, 4)
        self.assertEqual(selection.model_rank, 4)
        self.assertTrue(selection.used_epsilon)

    def test_workflow_selection_handles_forced_and_two_choice_steps(self):
        trainer = self.trainer()
        scores = torch.tensor([0.0, 10.0, 20.0])

        tier = PolicyTier(1, 2, 0.0)
        forced = trainer._select_workflow_action(scores, [2], tier)
        self.assertEqual(forced.action_index, 2)
        self.assertFalse(forced.used_epsilon)

        trainer.rng = mock.Mock()
        trainer.rng.random.return_value = 0.90
        trainer.rng.choices.side_effect = ([0], [1])
        best = trainer._select_workflow_action(scores, [1, 2], tier)
        second = trainer._select_workflow_action(scores, [1, 2], tier)
        self.assertEqual(best.action_index, 2)
        self.assertEqual(second.action_index, 1)

    def test_normal_move_exploration_separates_pickups_from_route_destinations(self):
        player = object()
        land_route = mock.Mock(
            required_circles=0,
            posts=[mock.Mock(owner=player), mock.Mock(owner=None), mock.Mock(owner=None)],
        )
        maritime_route = mock.Mock(
            required_circles=1,
            posts=[mock.Mock(owner=None) for _ in range(2)],
        )
        game = mock.Mock()
        game.current_player = player
        game.selected_map.routes = [land_route, maritime_route]
        trader_indices = [
            DEFAULT_ACTION_CODEC.encode(PostInteraction(slot, PieceShape.TRADER))
            for slot in range(5)
        ]
        merchant_indices = [
            DEFAULT_ACTION_CODEC.encode(PostInteraction(slot, PieceShape.MERCHANT))
            for slot in range(3)
        ]

        categories = move_workflow_exploration_categories(
            game,
            trader_indices[:3] + merchant_indices + trader_indices[3:],
        )

        self.assertEqual(
            categories,
            (
                ((trader_indices[0], merchant_indices[0]),),
                (
                    (trader_indices[1], trader_indices[2]),
                    (merchant_indices[1], merchant_indices[2]),
                    (trader_indices[3],),
                    (trader_indices[4],),
                ),
            ),
        )

    def test_action_phase_groups_equivalent_empty_land_posts(self):
        player = object()
        land_route = mock.Mock(
            required_circles=0,
            posts=[mock.Mock(owner=None), mock.Mock(owner=None), mock.Mock(owner=player)],
        )
        maritime_route = mock.Mock(
            required_circles=1,
            posts=[mock.Mock(owner=None), mock.Mock(owner=None)],
        )
        game = mock.Mock()
        game.selected_map.routes = [land_route, maritime_route]
        trader_indices = [
            DEFAULT_ACTION_CODEC.encode(PostInteraction(slot, PieceShape.TRADER))
            for slot in range(5)
        ]

        groups = action_phase_selection_groups(game, trader_indices)

        self.assertEqual(
            groups,
            (
                (trader_indices[0], trader_indices[1]),
                (trader_indices[2],),
                (trader_indices[3],),
                (trader_indices[4],),
            ),
        )

    def test_action_phase_groups_matching_displacements_and_move_pickups(self):
        current_player = object()
        opponent_one = object()
        opponent_two = object()
        route = mock.Mock(
            required_circles=0,
            posts=[
                mock.Mock(owner=opponent_one, owner_piece_shape="square"),
                mock.Mock(owner=opponent_one, owner_piece_shape="square"),
                mock.Mock(owner=opponent_two, owner_piece_shape="square"),
                mock.Mock(owner=current_player, owner_piece_shape="square"),
                mock.Mock(owner=current_player, owner_piece_shape="square"),
                mock.Mock(owner=current_player, owner_piece_shape="circle"),
            ],
        )
        game = mock.Mock()
        game.current_player = current_player
        game.selected_map.routes = [route]
        trader_indices = [
            DEFAULT_ACTION_CODEC.encode(PostInteraction(slot, PieceShape.TRADER))
            for slot in range(6)
        ]

        groups = action_phase_selection_groups(game, trader_indices)

        self.assertEqual(
            groups,
            (
                (trader_indices[0], trader_indices[1]),
                (trader_indices[2],),
                (trader_indices[3], trader_indices[4]),
                (trader_indices[5],),
            ),
        )

    def test_move_workflow_groups_same_shape_pickups_on_one_land_route(self):
        player = object()
        route = mock.Mock(
            required_circles=0,
            posts=[
                mock.Mock(owner=player, owner_piece_shape="square"),
                mock.Mock(owner=player, owner_piece_shape="square"),
                mock.Mock(owner=player, owner_piece_shape="circle"),
            ],
        )
        game = mock.Mock()
        game.current_player = player
        game.selected_map.routes = [route]
        indices = [
            DEFAULT_ACTION_CODEC.encode(PostInteraction(slot, PieceShape.TRADER))
            for slot in range(3)
        ]

        categories = move_workflow_exploration_categories(game, indices)

        self.assertEqual(categories, (((indices[0], indices[1]), (indices[2],)),))

    def test_move3_groups_matching_opponent_pieces_but_not_different_owners(self):
        current_player = object()
        opponent_one = object()
        opponent_two = object()
        route = mock.Mock(
            required_circles=0,
            posts=[
                mock.Mock(owner=opponent_one, owner_piece_shape="square"),
                mock.Mock(owner=opponent_one, owner_piece_shape="square"),
                mock.Mock(owner=opponent_one, owner_piece_shape="circle"),
                mock.Mock(owner=opponent_two, owner_piece_shape="square"),
            ],
        )
        game = mock.Mock()
        game.current_player = current_player
        game.selected_map.routes = [route]
        indices = [
            DEFAULT_ACTION_CODEC.encode(PostInteraction(slot, PieceShape.TRADER))
            for slot in range(4)
        ]

        categories = move_workflow_exploration_categories(
            game,
            indices,
            opponent_pickups=True,
        )

        self.assertEqual(
            categories,
            (((indices[0], indices[1]), (indices[2],), (indices[3],)),),
        )

    def test_move_any_two_groups_matching_pieces_for_every_owner(self):
        current_player = object()
        opponent = object()
        route = mock.Mock(
            required_circles=0,
            posts=[
                mock.Mock(owner=current_player, owner_piece_shape="square"),
                mock.Mock(owner=current_player, owner_piece_shape="square"),
                mock.Mock(owner=opponent, owner_piece_shape="square"),
                mock.Mock(owner=opponent, owner_piece_shape="square"),
            ],
        )
        game = mock.Mock()
        game.current_player = current_player
        game.selected_map.routes = [route]
        indices = [
            DEFAULT_ACTION_CODEC.encode(PostInteraction(slot, PieceShape.TRADER))
            for slot in range(4)
        ]

        categories = move_workflow_exploration_categories(
            game,
            indices,
            any_pickups=True,
        )

        self.assertEqual(categories, (((indices[0], indices[1]), (indices[2], indices[3])),))

    def test_ranked_action_selection_collapses_equivalent_placements(self):
        trainer = self.trainer()
        trainer.rng = mock.Mock()
        trainer.rng.random.return_value = 0.90
        trainer.rng.choices.return_value = [0]
        trainer.rng.randrange.return_value = 1
        scores = torch.tensor([10.0, 20.0, 30.0, 5.0])

        selection = trainer._select_action(
            scores,
            [0, 1, 2, 3],
            PolicyTier(1, 1, 0.05),
            ((0, 1, 2), (3,)),
        )

        self.assertEqual(selection.action_index, 1)
        self.assertEqual(selection.model_rank, 1)
        self.assertEqual(selection.legal_action_count, 2)
        self.assertEqual(selection.equivalent_action_indices, (0, 1, 2))
        trainer.rng.choices.assert_called_once_with(
            range(1),
            weights=(1.0,),
            k=1,
        )

    def test_workflow_exploration_randomizes_the_post_inside_a_chosen_route(self):
        trainer = self.trainer()
        trainer.rng = mock.Mock()
        trainer.rng.random.return_value = 0.90
        trainer.rng.randrange.side_effect = (1, 1)
        scores = torch.tensor([10.0, 20.0, 30.0, 5.0, 1.0])

        selection = trainer._select_workflow_action(
            scores,
            [0, 1, 2, 3, 4],
            PolicyTier(5, 20, 1.0),
            (((3,),), ((0, 1, 2), (4,))),
        )

        self.assertEqual(selection.action_index, 1)
        self.assertTrue(selection.used_epsilon)
        self.assertEqual(selection.model_rank, 1)
        self.assertEqual(selection.legal_action_count, 3)
        self.assertEqual(selection.equivalent_action_indices, (0, 1, 2))

    def test_ranked_workflow_choice_collapses_equivalent_posts(self):
        trainer = self.trainer()
        trainer.rng = mock.Mock()
        trainer.rng.random.return_value = 0.10
        trainer.rng.randrange.return_value = 1
        trainer.rng.choices.return_value = [0]
        scores = torch.tensor([10.0, 20.0, 30.0, 5.0])

        selection = trainer._select_workflow_action(
            scores,
            [0, 1, 2, 3],
            PolicyTier(1, 2, 0.0),
            (((3,),), ((0, 1, 2),)),
        )

        self.assertEqual(selection.action_index, 1)
        self.assertFalse(selection.used_epsilon)
        self.assertEqual(selection.model_rank, 1)
        self.assertEqual(selection.legal_action_count, 2)
        self.assertEqual(selection.equivalent_action_indices, (0, 1, 2))

    def test_training_tier_rosters_and_seat_randomization(self):
        trainer = self.trainer(seed=99)
        three_player_assignments = [
            tuple(tier.number for tier in trainer._assign_training_tiers(3)) for _ in range(120)
        ]

        self.assertTrue(
            all(
                len(set(assignment)) == 3
                and {1, 2}.issubset(assignment)
                and len(set(assignment) & {3, 4, 5}) == 1
                for assignment in three_player_assignments
            )
        )
        for tier_number in (1, 2, 3, 4, 5):
            occupied_seats = {
                assignment.index(tier_number)
                for assignment in three_player_assignments
                if tier_number in assignment
            }
            self.assertEqual(occupied_seats, {0, 1, 2})

        four_player_assignments = [
            tuple(tier.number for tier in trainer._assign_training_tiers(4)) for _ in range(120)
        ]
        self.assertTrue(
            all(
                len(set(assignment)) == 4
                and {1, 2, 3}.issubset(assignment)
                and len(set(assignment) & {4, 5}) == 1
                for assignment in four_player_assignments
            )
        )
        self.assertEqual(
            {
                next(tier for tier in assignment if tier in {4, 5})
                for assignment in four_player_assignments
            },
            {4, 5},
        )
        for tier_number in (1, 2, 3):
            self.assertEqual(
                {assignment.index(tier_number) for assignment in four_player_assignments},
                {0, 1, 2, 3},
            )
        five_player_assignments = [
            tuple(tier.number for tier in trainer._assign_training_tiers(5)) for _ in range(8)
        ]
        self.assertTrue(
            all(set(assignment) == {1, 2, 3, 4, 5} for assignment in five_player_assignments)
        )
        self.assertGreater(len(set(five_player_assignments)), 1)

    def test_training_and_evaluation_rosters_are_owned_by_configuration(self):
        rosters = TierRosterConfig(
            evaluation_three_player=(1, 4, 5),
            training_three_player=TrainingRosterPolicy((1, 3), (4, 5)),
        )
        trainer = SelfPlayTrainer(config=TrainingConfig(seed=101, tier_rosters=rosters))

        training_assignments = {
            tuple(tier.number for tier in trainer._assign_training_tiers(3)) for _ in range(40)
        }
        self.assertTrue(all({1, 3}.issubset(assignment) for assignment in training_assignments))
        self.assertEqual(
            {
                next(tier for tier in assignment if tier in {4, 5})
                for assignment in training_assignments
            },
            {4, 5},
        )
        self.assertEqual(
            tuple(tier.number for tier in trainer._assign_evaluation_tiers(3, 0)),
            (1, 4, 5),
        )

    def test_configured_training_rosters_preserve_legacy_rng_order(self):
        seed = 10_204
        trainer = self.trainer(seed=seed)
        expected_rng = random.Random(seed)

        for player_count in (3, 4, 5, 4, 3, 5):
            if player_count == 3:
                expected = [1, 2, expected_rng.choice((3, 4, 5))]
            elif player_count == 4:
                expected = [1, 2, 3, expected_rng.choice((4, 5))]
            else:
                expected = [1, 2, 3, 4, 5]
            expected_rng.shuffle(expected)

            actual = [tier.number for tier in trainer._assign_training_tiers(player_count)]
            self.assertEqual(actual, expected)

    def test_three_player_training_opponent_is_seeded_and_uniform(self):
        def assignments(seed, count):
            trainer = self.trainer(seed=seed)
            return [
                tuple(tier.number for tier in trainer._assign_training_tiers(3))
                for _ in range(count)
            ]

        first = assignments(9_901, 12_000)
        self.assertEqual(first, assignments(9_901, 12_000))
        third_tiers = [
            next(tier for tier in assignment if tier in {3, 4, 5}) for assignment in first
        ]
        counts = Counter(third_tiers)
        for tier_number in (3, 4, 5):
            self.assertAlmostEqual(counts[tier_number] / len(third_tiers), 1 / 3, delta=0.02)

    def test_four_player_training_opponent_and_seats_are_seeded(self):
        def assignments(seed, count):
            trainer = self.trainer(seed=seed)
            return [
                tuple(tier.number for tier in trainer._assign_training_tiers(4))
                for _ in range(count)
            ]

        first = assignments(9_903, 200)
        self.assertEqual(first, assignments(9_903, 200))
        self.assertEqual(
            {next(tier for tier in assignment if tier in {4, 5}) for assignment in first},
            {4, 5},
        )
        self.assertGreater(len(set(first)), 2)

    def test_training_roster_is_selected_once_per_game(self):
        trainer = self.trainer(seed=9_902)
        assign = trainer._assign_training_tiers
        assignments = []

        def capture(player_count, *, zero_epsilon=False):
            tiers = assign(player_count, zero_epsilon=zero_epsilon)
            assignments.append(tiers)
            return tiers

        trainer._assign_training_tiers = capture
        trajectory = trainer.collect_game(STATE)

        self.assertEqual(len(assignments), 1)
        self.assertEqual(tuple(tier.number for tier in assignments[0]), trajectory.seat_tiers)
        self.assertTrue(
            all(
                decision.policy_tier == trajectory.seat_tiers[decision.acting_player_index]
                for decision in trajectory.decisions
            )
        )

    def test_evaluation_tiers_rotate_through_seats_without_epsilon(self):
        trainer = self.trainer()

        assignments = [trainer._assign_evaluation_tiers(3, rotation) for rotation in range(3)]

        self.assertEqual(
            [tuple(tier.number for tier in assignment) for assignment in assignments],
            [(1, 3, 5), (3, 5, 1), (5, 1, 3)],
        )
        self.assertTrue(all(tier.epsilon == 0 for assignment in assignments for tier in assignment))
        self.assertEqual(
            tuple(tier.number for tier in trainer._assign_evaluation_tiers(4, 0)),
            (1, 2, 4, 5),
        )
        self.assertEqual(
            tuple(tier.number for tier in trainer._assign_evaluation_tiers(5, 0)),
            (1, 2, 3, 4, 5),
        )
        for player_count in (3, 4, 5):
            rotations = [
                trainer._assign_evaluation_tiers(player_count, rotation)
                for rotation in range(player_count)
            ]
            tiers = {tier.number for tier in rotations[0]}
            for seat in range(player_count):
                self.assertEqual(
                    {assignment[seat].number for assignment in rotations},
                    tiers,
                )

    def test_fixed_seed_reproduces_trajectory(self):
        first = self.trainer(seed=99).collect_game(STATE)
        second = self.trainer(seed=99).collect_game(STATE)

        self.assertEqual(first.action_trace, second.action_trace)
        self.assertEqual(first.seat_tiers, second.seat_tiers)
        self.assertEqual(first.terminal_rewards, second.terminal_rewards)
        self.assertEqual(
            [decision.reward_to_go for decision in first.decisions],
            [decision.reward_to_go for decision in second.decisions],
        )
        self.assertEqual(first.final_scores, second.final_scores)

    def test_morning_pause_preserves_real_game_and_checkpoint(self):
        from contextlib import nullcontext
        from datetime import datetime, timedelta
        from training.tou_schedule import TrainingSchedule, use_training_schedule

        from tests.action_helpers import evaluation_state

        state_path = evaluation_state("map1_3p_near_score")
        trainer = self.trainer(seed=124)
        control = self.trainer(seed=124)
        expected = control.collect_game(state_path)
        self.assertTrue(expected.completed)
        self.assertGreater(len(expected.action_trace), 1)
        wall = datetime(2026, 12, 28, 5, 0)
        waits = []
        calls = 0

        def wait(seconds):
            nonlocal wall
            waits.append(seconds)
            wall += timedelta(seconds=seconds)

        schedule = TrainingSchedule(
            clock=lambda: wall, wait=wait, keep_awake=nullcontext, report=lambda _: None
        )
        original_pause = schedule.pause_active

        def pause(**kwargs):
            nonlocal calls, wall
            calls += 1
            if calls == 3:
                # Cross the hard boundary while inside the game's action loop.
                wall = datetime(2026, 12, 28, 6)
            return original_pause(**kwargs)

        with use_training_schedule(schedule):
            self.assertTrue(schedule.before_batch())
            with mock.patch.object(schedule, "pause_active", side_effect=pause):
                actual = trainer.collect_game(state_path)
            trainer.update_model((actual,))
        self.assertTrue(waits)
        self.assertEqual(sum(waits), 4 * 3600)
        self.assertEqual(actual.action_trace, expected.action_trace)
        self.assertEqual(actual.final_scores, expected.final_scores)
        self.assertEqual(actual.terminal_rewards, expected.terminal_rewards)
        self.assertEqual(
            [decision.reward_to_go for decision in actual.decisions],
            [decision.reward_to_go for decision in expected.decisions],
        )
        control.update_model((expected,))
        self.assertTrue(
            all(
                torch.equal(a, b)
                for a, b in zip(trainer.model.parameters(), control.model.parameters())
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            trainer.save_checkpoint(checkpoint, (state_path,))
            restored = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertEqual(restored.progress.training_updates, trainer.progress.training_updates)
            self.assertEqual(restored.rng.getstate(), trainer.rng.getstate())
            self.assertTrue(
                all(
                    torch.equal(a, b)
                    for a, b in zip(trainer.model.parameters(), restored.model.parameters())
                )
            )
            self.assertEqual(
                restored.collect_game(state_path).action_trace,
                trainer.collect_game(state_path).action_trace,
            )

    def test_pointless_move_attribution_audit_does_not_change_seeded_gameplay(self):
        enabled_config = replace(
            self.trainer_config(seed=199),
            disable_move_action=False,
            pointless_move_attribution_audit_enabled=True,
        )
        disabled_config = replace(
            enabled_config,
            pointless_move_attribution_audit_enabled=False,
        )
        enabled = SelfPlayTrainer(config=enabled_config)
        disabled = SelfPlayTrainer(config=disabled_config)
        disabled.model.load_state_dict(enabled.model.state_dict())

        enabled_trajectory = enabled.collect_game(STATE)
        disabled_trajectory = disabled.collect_game(STATE)

        self.assertEqual(enabled_trajectory.action_trace, disabled_trajectory.action_trace)
        self.assertEqual(enabled_trajectory.final_scores, disabled_trajectory.final_scores)
        self.assertEqual(
            enabled_trajectory.completion_reason, disabled_trajectory.completion_reason
        )
        self.assertTrue(enabled_trajectory.pointless_move_attribution)
        self.assertEqual(disabled_trajectory.pointless_move_attribution, {})

    def _capture_move_fixture(self):
        """Collect a real three-piece restoration and winning Claim via normal selection."""
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        player.perform_upgrade("Book")
        game.round_number = 2
        game.turn_number = 4
        player.score = 19
        route_slot, route = next(
            (index, route)
            for index, route in enumerate(game.selected_map.routes)
            if len(route.posts) == 3 and not route.bonus_marker and not route.has_permanent_bm_type
        )
        office = route.cities[0].offices[0]
        office.controller = player
        office.owner_piece_shape = office.shape
        office.color = player.color
        if office.shape == "square":
            player.general_stock_squares -= 1
        else:
            player.general_stock_circles -= 1
        for post in route.posts:
            post.claim(player, "square")
            player.personal_supply_squares -= 1
        validate_game(game)

        # Give this route's legal clicks higher Q for the six Move interactions.
        # Do not force indices: the real semantic selector and pickup scaffold
        # choose the legal pickup order and placements. The last Q row claims.
        move_scores = torch.zeros((1, ACTION_SPACE_SIZE))
        for slot, (_, candidate, _) in enumerate(post_contexts_by_slot(game)):
            if candidate is route:
                for shape in PieceShape:
                    move_scores[0, DEFAULT_ACTION_CODEC.encode(PostInteraction(slot, shape))] = 100
        claim_index = DEFAULT_ACTION_CODEC.encode(RouteInteraction(route_slot, 0))
        claim_scores = torch.zeros_like(move_scores)
        claim_scores[0, claim_index] = 100
        trainer = SelfPlayTrainer(
            model=TinyDualHead(),
            config=TrainingConfig(
                max_actions=7,
                disable_move_action=False,
                tier_top_k=(1,) * 5,
                tier_epsilons=(0.0,) * 5,
                seed=124,
            ),
        )
        with (
            mock.patch("training.self_play.load_game", return_value=game),
            mock.patch.object(
                trainer,
                "_model_outputs",
                side_effect=[HansaNNOutput(move_scores, move_scores)] * 6
                + [HansaNNOutput(claim_scores, claim_scores)],
            ),
        ):
            result = trainer.collect_game(STATE)
        self.assertTrue(result.completed)
        self.assertEqual(len(result.action_trace), 7)
        self.assertEqual(result.action_trace[-1], claim_index)
        self.assertEqual(result.spent_action_count, 2)
        self.assertEqual(result.move_action_count, 1)
        self.assertEqual(result.pointless_normal_move_workflows, 1)
        return result

    def _assert_capture_gameplay_equal(self, captured, uncaptured):
        self.assertEqual(captured.action_trace, uncaptured.action_trace)
        self.assertEqual(captured.final_scores, uncaptured.final_scores)
        self.assertEqual(captured.completion_reason, uncaptured.completion_reason)
        self.assertEqual(captured.terminal_rewards, uncaptured.terminal_rewards)
        self.assertEqual(captured.winner_indices, uncaptured.winner_indices)
        self.assertEqual(
            [
                (decision.player_reward_deltas, decision.reward_to_go)
                for decision in captured.decisions
            ],
            [
                (decision.player_reward_deltas, decision.reward_to_go)
                for decision in uncaptured.decisions
            ],
        )

    def test_case_a_family_capture_does_not_change_seeded_action_selection(self):
        captured = self._capture_move_fixture()
        self.assertTrue(captured.decisions[1].case_a_pickup_action_groups)
        self.assertTrue(captured.decisions[1].case_a_placement_action_groups)
        self.assertTrue(captured.decisions[2].move_continuation_pickup_action_groups)
        self.assertTrue(captured.decisions[2].move_continuation_placement_action_groups)

        with (
            mock.patch(
                "training.self_play.case_a_move_action_families",
                return_value=((), ()),
            ) as case_a,
            mock.patch(
                "training.self_play.move_continuation_action_families",
                return_value=((), ()),
            ) as continuation,
        ):
            uncaptured = self._capture_move_fixture()

        case_a.assert_called()
        continuation.assert_called()
        self.assertFalse(uncaptured.decisions[1].case_a_pickup_action_groups)
        self.assertFalse(uncaptured.decisions[2].move_continuation_pickup_action_groups)
        self._assert_capture_gameplay_equal(captured, uncaptured)

    def test_pointless_final_ranking_capture_does_not_change_seeded_action_selection(self):
        captured = self._capture_move_fixture()
        self.assertEqual(captured.decisions[5].pointless_final_placement_type, "exact_restoration")
        self.assertTrue(captured.decisions[5].pointless_final_nonpointless_action_groups)
        original_classifier = pointless_final_placement_action_groups

        def classify_without_capturing_alternatives(*args, **kwargs):
            selected, _alternatives, selected_type = original_classifier(*args, **kwargs)
            return selected, (), selected_type

        with mock.patch(
            "training.self_play.pointless_final_placement_action_groups",
            side_effect=classify_without_capturing_alternatives,
        ) as classifier:
            uncaptured = self._capture_move_fixture()

        classifier.assert_called_once()
        self.assertFalse(uncaptured.decisions[5].pointless_final_nonpointless_action_groups)
        self._assert_capture_gameplay_equal(captured, uncaptured)

    def test_move1_scaffold_preserves_seeded_trace_when_condition_never_fires(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        player.perform_upgrade("Actions")
        player.start_turn()
        player.score = 19
        office = game.selected_map.routes[2].cities[1].offices[0]
        office.controller = player
        office.owner_piece_shape = office.shape
        office.color = player.color
        player.personal_supply_squares -= 1
        source = post_contexts_by_slot(game)[0][2]
        source.claim(player, "square")
        player.personal_supply_squares -= 1
        validate_game(game)

        # The only movable piece can be relocated to Kampen–Osnabruck.
        # Then Place the other trader and claim to win. Use real seeded
        # semantic action selection, not scripted action selection.
        pickup = torch.zeros((1, ACTION_SPACE_SIZE))
        pickup[0, 0] = 100
        place = torch.zeros_like(pickup)
        place[0, 7:9] = 100
        claim = torch.zeros_like(pickup)
        claim[0, 258] = 100

        def collect(enabled):
            trainer = SelfPlayTrainer(
                model=TinyDualHead(),
                config=TrainingConfig(
                    max_actions=4,
                    disable_move_action=False,
                    tier_top_k=(1,) * 5,
                    tier_epsilons=(0.0,) * 5,
                    seed=101,
                ),
            )
            with (
                mock.patch("training.self_play.load_game", return_value=deepcopy(game)),
                mock.patch.object(
                    trainer,
                    "_model_outputs",
                    side_effect=[
                        HansaNNOutput(scores, scores) for scores in (pickup, place, place, claim)
                    ],
                ),
                mock.patch("training.self_play.MOVE_PICKUP_TRAINING_SCAFFOLD_ENABLED", enabled),
            ):
                return trainer.collect_game(STATE)

        scaffolded = collect(True)
        unscaffolded = collect(False)
        self.assertTrue(scaffolded.completed)
        self.assertEqual(scaffolded.move_action_count, 1)
        self.assertEqual(scaffolded.normal_move_effective_capacity_total, 1)
        self.assertEqual(scaffolded.normal_move_pieces_moved_total, 1)
        self.assertEqual(scaffolded.spent_action_count, 3)
        self.assertEqual(scaffolded.action_trace[0], 0)
        self.assertEqual(set(scaffolded.action_trace[1:3]), {7, 8})
        self.assertEqual(scaffolded.action_trace[-1], 258)
        self.assertEqual(scaffolded.move1_scaffold_mask_states, 0)
        self._assert_capture_gameplay_equal(scaffolded, unscaffolded)

    def test_zero_extended_legacy_model_preserves_seeded_self_play_trace(self):
        config = TrainingConfig(max_actions=200, seed=417)
        expanded_model = HansaNN()
        with torch.no_grad():
            expanded_model.layer1.weight[:, LEGACY_OBSERVATION_SIZE:] = 0
        legacy_model = HansaNN()
        legacy_model.load_state_dict(expanded_model.state_dict())
        expanded = SelfPlayTrainer(model=expanded_model, config=config)
        legacy = SelfPlayTrainer(model=legacy_model, config=config)

        expanded_trajectory = expanded.collect_game(STATE)
        with mock.patch.object(
            legacy.encoder,
            "_normal_move_snapshot_features",
            return_value=[0] * ObservationEncoder.MOVE_SNAPSHOT_SIZE,
        ):
            legacy_trajectory = legacy.collect_game(STATE)

        self.assertEqual(expanded_trajectory.action_trace, legacy_trajectory.action_trace)
        self.assertEqual(expanded_trajectory.completion_reason, legacy_trajectory.completion_reason)
        self.assertEqual(expanded_trajectory.final_scores, legacy_trajectory.final_scores)

    def test_prevalidated_execution_requires_action_enabled_in_supplied_mask(self):
        game = load_game(STATE)
        mask = torch.tensor(game.ai_action_mask(), dtype=torch.uint8)
        action_index = mask.nonzero(as_tuple=False).flatten()[0].item()
        mask[action_index] = 0

        with self.assertRaises(InvalidActionError):
            game._apply_prevalidated_ai_action(action_index, mask)

    def test_prevalidated_self_play_matches_fully_validated_trace(self):
        optimized_trainer = self.trainer(seed=4242)
        validated_trainer = self.trainer(seed=4242)
        validated_trainer.model.load_state_dict(optimized_trainer.model.state_dict())

        optimized = optimized_trainer.collect_game(STATE)

        def fully_validated(game, action_index, _legal_action_mask):
            game.apply_ai_action(action_index)

        with mock.patch.object(Game, "_apply_prevalidated_ai_action", fully_validated):
            validated = validated_trainer.collect_game(STATE)

        self.assertEqual(optimized.action_trace, validated.action_trace)
        self.assertEqual(optimized.final_scores, validated.final_scores)
        self.assertEqual(optimized.terminal_rewards, validated.terminal_rewards)
        self.assertEqual(
            [decision.reward_to_go for decision in optimized.decisions],
            [decision.reward_to_go for decision in validated.decisions],
        )

    def test_prevalidated_execution_does_not_regenerate_legal_actions(self):
        game = load_game(STATE)
        mask = torch.tensor(game.ai_action_mask(), dtype=torch.uint8)
        action_index = mask.nonzero(as_tuple=False).flatten()[0].item()

        with mock.patch.object(
            game,
            "get_legal_actions",
            wraps=game.get_legal_actions,
        ) as legal_actions:
            game._apply_prevalidated_ai_action(action_index, mask)

        legal_actions.assert_not_called()

    def test_cached_move_feasibility_preserves_seeded_self_play_trace(self):
        def uncached_can_finish(game, selected_post, _feasibility=None):
            player = game.current_player
            remaining_pieces = player.holding_pieces[1:]
            available_posts = [
                post
                for route in game.selected_map.routes
                for post in route.posts
                if post is not selected_post and not post.is_owned()
            ]

            def can_assign(piece_index, posts):
                if piece_index == len(remaining_pieces):
                    return True
                piece = remaining_pieces[piece_index]
                return any(
                    action_legality._move_piece_fits(player, piece, post)
                    and can_assign(piece_index + 1, posts[:index] + posts[index + 1 :])
                    for index, post in enumerate(posts)
                )

            return can_assign(0, available_posts)

        config = TrainingConfig(
            learning_rate=0.0001,
            max_actions=200,
            disable_move_action=False,
            move_general_stock_threshold=0,
            seed=8_705,
        )
        cached = SelfPlayTrainer(config=config)
        uncached = SelfPlayTrainer(config=config)
        uncached.model.load_state_dict(cached.model.state_dict())

        cached_trajectory = cached.collect_game(STATE)
        with mock.patch.object(
            action_legality,
            "_can_finish_move_after_placement",
            uncached_can_finish,
        ):
            uncached_trajectory = uncached.collect_game(STATE)

        self.assertEqual(cached_trajectory.action_trace, uncached_trajectory.action_trace)
        self.assertEqual(cached_trajectory.final_scores, uncached_trajectory.final_scores)
        self.assertEqual(
            cached_trajectory.completion_reason,
            uncached_trajectory.completion_reason,
        )

    def test_detailed_profiling_is_opt_in_and_does_not_change_trajectory(self):
        unprofiled_trainer = self.trainer(seed=101)
        profiled_trainer = self.trainer(seed=101)
        profiled_trainer.model.load_state_dict(unprofiled_trainer.model.state_dict())
        profiled_trainer.config = replace(
            profiled_trainer.config,
            detailed_profiling=True,
        )

        unprofiled = unprofiled_trainer.collect_game(STATE)
        profiled = profiled_trainer.collect_game(STATE)

        self.assertFalse(TrainingConfig().detailed_profiling)
        self.assertEqual(unprofiled.action_trace, profiled.action_trace)
        self.assertEqual(unprofiled.final_scores, profiled.final_scores)
        self.assertEqual(unprofiled.terminal_rewards, profiled.terminal_rewards)
        self.assertEqual(
            [
                (
                    decision.action_index,
                    decision.player_reward_deltas,
                    decision.immediate_reward,
                    decision.reward_to_go,
                )
                for decision in unprofiled.decisions
            ],
            [
                (
                    decision.action_index,
                    decision.player_reward_deltas,
                    decision.immediate_reward,
                    decision.reward_to_go,
                )
                for decision in profiled.decisions
            ],
        )
        self.assertEqual(
            (
                unprofiled.inference_seconds,
                unprofiled.scoring_seconds,
                unprofiled.execution_seconds,
                unprofiled.validation_seconds,
                unprofiled.observation_seconds,
                unprofiled.legality_seconds,
                unprofiled.selection_seconds,
                unprofiled.context_seconds,
                unprofiled.reward_seconds,
            ),
            (0.0,) * 9,
        )
        self.assertGreater(
            sum(
                (
                    profiled.inference_seconds,
                    profiled.scoring_seconds,
                    profiled.execution_seconds,
                    profiled.validation_seconds,
                    profiled.observation_seconds,
                    profiled.legality_seconds,
                    profiled.selection_seconds,
                    profiled.context_seconds,
                    profiled.reward_seconds,
                )
            ),
            0,
        )

    def test_discounted_reward_to_go_is_separate_for_each_player(self):
        decisions = (
            training_decision(1, 0, (100, 0), 100, turn=1),
            training_decision(2, 1, (0, 200), 200, turn=2),
            training_decision(3, 0, (-50, 0), -50, turn=3),
            training_decision(4, 1, (0, 0), 0, turn=4),
        )

        completed = assign_reward_to_go(decisions, (1000, 0), gamma=0.5)

        self.assertEqual([item.reward_to_go for item in completed], [600, 200, 950, 0])

    def test_only_terminal_credit_is_shared_by_decisions_in_same_player_turn(self):
        decisions = (
            training_decision(1, 0, (100, 0), 100, turn=1),
            training_decision(2, 0, (200, 0), 200, turn=1),
            training_decision(3, 0, (300, 0), 300, turn=1),
            training_decision(4, 0, (400, 0), 400, turn=3),
        )

        completed = assign_reward_to_go(decisions, (1000, 0), gamma=0.5)

        self.assertEqual(
            [item.reward_to_go for item in completed],
            [600, 700, 800, 1400],
        )

    def test_losing_setup_and_claim_rewards_stay_local_even_with_passive_deltas(self):
        decisions = (
            training_decision(1, 0, (0, 0), 0, turn=1),
            training_decision(2, 0, (5, 0), 5, turn=1),
            training_decision(3, 0, (450, 100), 450, turn=1),
            training_decision(4, 1, (25, -50), -50, turn=2),
        )
        completed = assign_training_targets(decisions, (0, 0), gamma=0.99)
        self.assertEqual([d.reward_to_go for d in completed], [0, 5, 450, -50])
        # Keep passive score and delayed defense outcomes in the exact event ledger.
        self.assertEqual(
            [d.player_reward_deltas for d in completed],
            [d.player_reward_deltas for d in decisions],
        )
        self.assertEqual([d.immediate_reward for d in completed], [0, 5, 450, -50])
        self.assertTrue(all(d.reward_to_go is None for d in decisions))

    def test_winning_terminal_eligibility_and_local_overrides_remain_independent(self):
        decisions = (
            training_decision(1, 0, (0, 0), 0, turn=1, receives_terminal_credit=False),
            replace(
                training_decision(2, 0, (5, 0), 5, turn=1),
                local_training_adjustment=-20,
            ),
            replace(
                training_decision(3, 0, (100, 0), 100, turn=1),
                local_training_target=-500,
            ),
            training_decision(4, 0, (450, 100), 450, turn=1),
            training_decision(5, 1, (100, -50), -50, turn=2),
            training_decision(6, 0, (100, 0), 100, turn=3),
        )
        completed = assign_training_targets(decisions, (1000, 0), gamma=0.5)
        self.assertEqual([d.reward_to_go for d in completed], [0, 485, -500, 950, -50, 1100])
        self.assertEqual([d.immediate_reward for d in completed], [0, 5, 100, 450, -50, 100])

    def test_other_players_decisions_do_not_discount_winner_reward(self):
        decisions = (
            training_decision(1, 0, (0, 0, 0), 0, turn=1),
            training_decision(2, 1, (0, 0, 0), 0, turn=2),
            training_decision(3, 2, (0, 0, 0), 0, turn=3),
        )

        completed = assign_reward_to_go(decisions, (3000, 0, 0), gamma=0.5)

        self.assertEqual(completed[0].reward_to_go, 3000)

    def test_local_movement_target_replaces_terminal_credit_only_for_its_workflow(self):
        decisions = [
            training_decision(1, 0, (0,), 0, turn=1),
            training_decision(2, 0, (0,), 0, turn=1, movement_workflow_id=7),
            training_decision(3, 0, (0,), 0, turn=1, movement_workflow_id=7),
            training_decision(4, 0, (0,), 0, turn=1),
        ]
        mark_movement_workflow_target(decisions, 7, -1500)

        completed = assign_training_targets(decisions, (5000,), gamma=0.99)

        self.assertEqual(
            [decision.reward_to_go for decision in completed],
            [5000, -1500, -1500, 5000],
        )
        self.assertEqual([decision.immediate_reward for decision in completed], [0, 0, 0, 0])

    def test_small_move_penalties_are_additive_only_to_the_offending_workflow(self):
        penalties = {
            "inefficient two pieces": movement_efficiency_penalty(2, 4),
            "second consecutive": consecutive_move_penalty(4, 2),
        }
        for name, penalty in penalties.items():
            with self.subTest(name=name):
                decisions = [
                    training_decision(1, 0, (0,), 0, turn=1),
                    training_decision(2, 0, (0,), 0, turn=2, movement_workflow_id=7),
                    training_decision(3, 0, (0,), 0, turn=2, movement_workflow_id=7),
                    training_decision(4, 0, (300,), 300, turn=3),
                ]
                add_movement_workflow_adjustment(decisions, 7, penalty)

                completed = assign_training_targets(decisions, (0,), gamma=1.0)

                self.assertEqual(completed[0].reward_to_go, 0)
                self.assertEqual(completed[1].reward_to_go, penalty)
                self.assertEqual(completed[2].reward_to_go, penalty)
                self.assertEqual(completed[3].reward_to_go, 300)
                self.assertEqual(
                    [decision.player_reward_deltas for decision in completed],
                    [(0,), (0,), (0,), (300,)],
                )

    def test_hard_move_targets_override_additive_adjustments_without_weakening(self):
        for hard_target in (-500, -1000, -1500, -1200, -2500):
            with self.subTest(hard_target=hard_target):
                decisions = [
                    training_decision(1, 0, (0,), 0, movement_workflow_id=7),
                    training_decision(2, 0, (0,), 0, movement_workflow_id=7),
                ]
                add_movement_workflow_adjustment(decisions, 7, -200)
                mark_movement_workflow_target(decisions, 7, hard_target)

                completed = assign_training_targets(decisions, (5000,), gamma=0.99)

                self.assertEqual(
                    [decision.reward_to_go for decision in completed],
                    [hard_target, hard_target],
                )

    def test_local_move_adjustment_preserves_terminal_filtering_and_timeout_semantics(self):
        uncredited = [
            training_decision(
                1,
                0,
                (0,),
                0,
                movement_workflow_id=7,
                receives_terminal_credit=False,
            )
        ]
        add_movement_workflow_adjustment(uncredited, 7, -200)

        completed = assign_training_targets(uncredited, (5000,), gamma=0.99)
        timed_out = assign_training_targets(uncredited, (0,), gamma=0.99)

        self.assertEqual(completed[0].reward_to_go, -200)
        self.assertEqual(timed_out[0].reward_to_go, -200)

    def test_normal_move_without_claim_keeps_rewards_but_not_terminal_credit(self):
        decisions = (
            training_decision(
                1,
                0,
                (10,),
                10,
                turn=1,
                movement_workflow_id=7,
                receives_terminal_credit=False,
            ),
            training_decision(2, 0, (100,), 100, turn=1),
        )

        completed = assign_training_targets(decisions, (5000,), gamma=0.99)

        self.assertEqual([decision.reward_to_go for decision in completed], [10, 5100])

    def test_immediate_claim_restores_terminal_credit_to_contributing_moves(self):
        decisions = [
            training_decision(
                1,
                0,
                (0,),
                0,
                turn=1,
                movement_workflow_id=7,
                receives_terminal_credit=False,
            ),
            training_decision(
                2,
                0,
                (0,),
                0,
                turn=1,
                movement_workflow_id=8,
                receives_terminal_credit=False,
            ),
        ]
        workflow_ids = credited_movement_workflows(
            ((7, frozenset({(4, "square")})), (8, frozenset({(4, "square"), (6, "circle")}))),
            {4},
            4,
            {"square"},
        )
        for workflow_id in workflow_ids:
            grant_movement_workflow_terminal_credit(decisions, workflow_id)

        completed = assign_training_targets(decisions, (5000,), gamma=0.99)

        self.assertEqual(workflow_ids, (7, 8))
        self.assertEqual([decision.reward_to_go for decision in completed], [5000, 5000])

    def test_claim_credits_only_moves_that_contributed_to_that_completed_route(self):
        workflow_ids = credited_movement_workflows(
            ((7, frozenset({(4, "circle")})), (8, frozenset({(6, "square")}))),
            {4, 6},
            4,
            {"circle"},
        )

        self.assertEqual(workflow_ids, (7,))
        self.assertEqual(
            credited_movement_workflows(((7, frozenset({(4, "square")})),), set(), 4, {"square"}),
            (),
        )

    def test_all_move_turn_targets_only_its_move_workflows(self):
        decisions = [
            training_decision(1, 0, (0,), 0, turn=1, movement_workflow_id=7),
            training_decision(2, 0, (0,), 0, turn=1, movement_workflow_id=7),
            training_decision(3, 0, (0,), 0, turn=1, movement_workflow_id=8),
            training_decision(4, 0, (0,), 0, turn=1),
        ]

        applied = apply_all_move_turn_target(decisions, (7, 8), spent_actions=2)
        completed = assign_training_targets(decisions, (5000,), gamma=0.99)

        self.assertTrue(applied)
        self.assertEqual(
            [decision.reward_to_go for decision in completed],
            [
                ALL_MOVE_TURN_LOCAL_TARGET,
                ALL_MOVE_TURN_LOCAL_TARGET,
                ALL_MOVE_TURN_LOCAL_TARGET,
                5000,
            ],
        )

    def test_mixed_action_turn_does_not_receive_all_move_target(self):
        decisions = [
            training_decision(1, 0, (0,), 0, movement_workflow_id=7),
            training_decision(2, 0, (0,), 0),
        ]

        applied = apply_all_move_turn_target(decisions, (7,), spent_actions=2)

        self.assertFalse(applied)
        self.assertTrue(all(decision.local_training_target is None for decision in decisions))

    def test_all_move_turn_does_not_weaken_a_stronger_movement_target(self):
        decisions = [
            training_decision(1, 0, (0,), 0, movement_workflow_id=7),
            training_decision(2, 0, (0,), 0, movement_workflow_id=8),
        ]
        mark_movement_workflow_target(decisions, 7, -1500)

        apply_all_move_turn_target(decisions, (7, 8), spent_actions=2)

        self.assertEqual(decisions[0].local_training_target, -1500)
        self.assertEqual(decisions[1].local_training_target, ALL_MOVE_TURN_LOCAL_TARGET)

    def test_final_all_move_turn_targets_are_applied_before_trajectory_completion(self):
        trainer = self.trainer()
        decisions = [
            training_decision(1, 0, (0,), 0, turn=1, movement_workflow_id=7),
            training_decision(2, 0, (0,), 0, turn=1, movement_workflow_id=7),
            training_decision(3, 0, (0,), 0, turn=1, movement_workflow_id=8),
        ]
        metrics = MovementBehaviorMetrics()

        applied = finalize_all_move_turn(decisions, metrics, (7, 8), spent_actions=2)
        trajectory = trainer._complete_trajectory(
            decisions,
            (5_000.0,),
            (50,),
            (0,),
            (1, 2, 3),
            (PolicyTier(1, 2, 0.05),),
            movement_metrics=metrics,
        )

        self.assertTrue(applied)
        self.assertEqual(metrics.all_move_turn_penalties, 1)
        self.assertEqual(
            [decision.reward_to_go for decision in trajectory.decisions],
            [ALL_MOVE_TURN_LOCAL_TARGET] * 3,
        )

    def test_terminal_reward_is_winner_only_and_trigger_bonus_requires_winner(self):
        game = mock.Mock()
        game.players = [mock.Mock(final_score=40), mock.Mock(final_score=35)]

        self.assertEqual(calculate_terminal_rewards(game, (0,), 1), (4000, 0))
        self.assertEqual(calculate_terminal_rewards(game, (0,), 0), (4150, 0))

        losing_decision = training_decision(1, 1, (0, 200), 200)
        completed = assign_reward_to_go((losing_decision,), (4000, 0), gamma=0.99)
        self.assertEqual(completed[0].reward_to_go, 200)

    def test_checkpoint_resumes_model_optimizer_progress_and_rng(self):
        trainer = self.trainer()
        trainer.train((STATE,), episodes=1, batch_size=1)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            curriculum_state = {"stage_index": 2, "configuration_signature": "test"}
            trainer.save_checkpoint(checkpoint, (STATE,), curriculum_state=curriculum_state)
            payload = torch.load(checkpoint, weights_only=True)
            self.assertEqual(
                payload.pop("reward_attribution_protocol"),
                "immediate-linked-setup-v2+protected-development-move3-v1+q-smoothl1-beta1000-v1",
            )
            torch.save(
                dict(payload, reward_attribution_protocol="immediate-linked-setup-v1"), checkpoint
            )
            previous = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertEqual(
                previous.loaded_reward_attribution_protocol, "immediate-linked-setup-v1"
            )
            self.assertTrue(
                all(
                    torch.equal(first, second)
                    for first, second in zip(
                        trainer.model.parameters(), previous.model.parameters()
                    )
                )
            )
            del previous
            # Actual historical checkpoint: missing descriptive protocols must
            # not invalidate or reset the existing model, Adam, or RNG.
            self.assertEqual(payload.pop("route_planning_protocol"), "off")
            self.assertFalse(payload["training_config"].pop("route_planning"))
            torch.save(payload, checkpoint)
            restored = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertEqual(restored.loaded_reward_attribution_protocol, "legacy-reward-to-go")
            self.assertFalse(restored.config.route_planning)
            old_adam = payload["optimizer_state_dict"]["state"]
            new_adam = restored.optimizer.state_dict()["state"]
            self.assertEqual(old_adam.keys(), new_adam.keys())
            for key, states in old_adam.items():
                for name, value in states.items():
                    if torch.is_tensor(value):
                        self.assertTrue(torch.equal(value, new_adam[key][name].cpu()))

            self.assertEqual(restored.progress.completed_games, 1)
            self.assertEqual(restored.progress.training_updates, 1)
            self.assertEqual(restored.progress.checkpoint_saves, 1)
            self.assertEqual(restored.progress.checkpoint_loads, 1)
            self.assertEqual(restored.config.gamma, 0.99)
            self.assertEqual(restored.config.learning_rate, 0.0001)
            self.assertAlmostEqual(restored.optimizer.param_groups[0]["lr"], 0.0001)
            self.assertAlmostEqual(restored.optimizer.param_groups[1]["lr"], 0.0001)
            self.assertEqual(restored.config.income_penalty_scale, 100)
            self.assertEqual(restored.config.early_max_training_decisions, 4_096)
            self.assertEqual(restored.config.tier_top_k, (2, 4, 6, 8, 10))
            self.assertEqual(restored.config.tier_epsilons, (0.05, 0.10, 0.20, 0.35, 0.35))
            self.assertEqual(
                restored.config.tier_rosters.evaluation_three_player,
                (1, 3, 5),
            )
            self.assertEqual(
                restored.config.tier_rosters.training_three_player,
                TrainingRosterPolicy((1, 2), (3, 4, 5)),
            )
            self.assertEqual(restored.rng.getstate(), trainer.rng.getstate())
            self.assertEqual(restored.curriculum_state, curriculum_state)
            self.assertTrue(
                all(
                    torch.equal(first, second)
                    for first, second in zip(
                        trainer.model.parameters(), restored.model.parameters()
                    )
                )
            )
            uninterrupted = trainer.collect_game(STATE)
            resumed = restored.collect_game(STATE)
            self.assertEqual(resumed.action_trace, uninterrupted.action_trace)
            self.assertEqual(resumed.seat_tiers, uninterrupted.seat_tiers)
            self.assertEqual(resumed.final_scores, uninterrupted.final_scores)
            self.assertEqual(resumed.terminal_rewards, uninterrupted.terminal_rewards)
            # Exercise the actual next optimizer update using the matched,
            # completed game just verified above. A third independent stochastic
            # rollout can legitimately hit the interaction cap when policy
            # grouping changes; its length is not a checkpoint-resume contract.
            self.assertTrue(uninterrupted.completed)
            self.assertTrue(resumed.completed)
            restored.update_model((resumed,))
            self.assertEqual(restored.progress.training_updates, 2)
            restored.save_checkpoint(checkpoint, (STATE,))
            reloaded = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertEqual(
                reloaded.loaded_reward_attribution_protocol,
                "immediate-linked-setup-v2+protected-development-move3-v1+q-smoothl1-beta1000-v1",
            )
            self.assertEqual(reloaded.curriculum_state, curriculum_state)
            self.assertEqual(reloaded.progress.training_updates, 2)
            self.assertEqual(reloaded.rng.getstate(), restored.rng.getstate())
            self.assertTrue(
                all(
                    torch.equal(first, second)
                    for first, second in zip(
                        reloaded.model.parameters(), restored.model.parameters(), strict=True
                    )
                )
            )

    def test_route_planning_checkpoint_requires_matching_policy_metadata(self):
        trainer = self.trainer()
        trainer.config = replace(trainer.config, route_planning=True)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "planning.pth"
            trainer.save_checkpoint(checkpoint, (STATE,))
            payload = torch.load(checkpoint, weights_only=True)
            self.assertEqual(
                payload["route_planning_protocol"],
                "move-claim-v1+adaptive-goal-policy-v1+strategic-coach-v2+promo-public-supply-v1+split-move-recovery-v1+east-west-public-goals-v1+optional-goal-values-v1+marker-combos-bank-horizon-v1+public-opportunity-defense-v1+verified-terminal-tactics-v1+late-filter-v1+first-actions-proof-v1+stocked-income-v1+stocked-single-income-v1",
            )
            self.assertTrue(payload["training_config"]["route_planning"])
            restored = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertTrue(restored.config.route_planning)
            self.assertEqual(restored.rng.getstate(), trainer.rng.getstate())
            # Previously completed adaptive/strategic policies retain their weights,
            # Adam state and teaching counters; partial batches remain incompatible.
            for protocol in (
                "move-claim-v1+adaptive-goal-policy-v1",
                "move-claim-v1+adaptive-goal-policy-v1+strategic-coach-v2",
                "move-claim-v1+adaptive-goal-policy-v1+strategic-coach-v2+promo-public-supply-v1",
                "move-claim-v1+adaptive-goal-policy-v1+strategic-coach-v2+promo-public-supply-v1+split-move-recovery-v1+east-west-public-goals-v1+optional-goal-values-v1",
                "move-claim-v1+adaptive-goal-policy-v1+strategic-coach-v2+promo-public-supply-v1+split-move-recovery-v1+east-west-public-goals-v1+optional-goal-values-v1+marker-combos-bank-horizon-v1",
                "move-claim-v1+adaptive-goal-policy-v1+strategic-coach-v2+promo-public-supply-v1+split-move-recovery-v1+east-west-public-goals-v1+optional-goal-values-v1+marker-combos-bank-horizon-v1+public-opportunity-defense-v1",
                "move-claim-v1+adaptive-goal-policy-v1+strategic-coach-v2+promo-public-supply-v1+split-move-recovery-v1+east-west-public-goals-v1+optional-goal-values-v1+marker-combos-bank-horizon-v1+public-opportunity-defense-v1+verified-terminal-tactics-v1+late-filter-v1",
                "move-claim-v1+adaptive-goal-policy-v1+strategic-coach-v2+promo-public-supply-v1+split-move-recovery-v1+east-west-public-goals-v1+optional-goal-values-v1+marker-combos-bank-horizon-v1+public-opportunity-defense-v1+verified-terminal-tactics-v1+late-filter-v1+first-actions-proof-v1",
                "move-claim-v1+adaptive-goal-policy-v1+strategic-coach-v2+promo-public-supply-v1+split-move-recovery-v1+east-west-public-goals-v1+optional-goal-values-v1+marker-combos-bank-horizon-v1+public-opportunity-defense-v1+verified-terminal-tactics-v1+late-filter-v1+first-actions-proof-v1+stocked-income-v1",
            ):
                payload["route_planning_protocol"] = protocol
                payload["curriculum_state"] = {"batch_complete": True}
                payload["training_progress"]["adaptive_teacher_updates"] = 7
                torch.save(payload, checkpoint)
                prior = SelfPlayTrainer.from_checkpoint(checkpoint)
                self.assertEqual(prior.progress.adaptive_teacher_updates, 7)
                self.assertTrue(
                    all(
                        torch.equal(a, b)
                        for a, b in zip(
                            prior.model.parameters(), trainer.model.parameters(), strict=True
                        )
                    )
                )
                self.assertEqual(prior.optimizer.state_dict(), trainer.optimizer.state_dict())
                payload["curriculum_state"] = {"batch_complete": False}
                torch.save(payload, checkpoint)
                with self.assertRaisesRegex(ValueError, "completed batch"):
                    SelfPlayTrainer.from_checkpoint(checkpoint)
            # A previously completed original-planner checkpoint can adopt the
            # added candidate teacher with its existing weights and Adam intact.
            # A partial batch cannot silently change its action policy.
            payload["route_planning_protocol"] = "move-claim-v1"
            payload["curriculum_state"] = {"batch_complete": True}
            for name in (
                "adaptive_teacher_updates",
                "adaptive_teacher_samples",
                "last_adaptive_teacher_loss",
            ):
                payload["training_progress"].pop(name)
            torch.save(payload, checkpoint)
            migrated = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertEqual(migrated.progress.adaptive_teacher_updates, 0)
            self.assertEqual(migrated.progress.adaptive_teacher_samples, 0)
            self.assertIsNone(migrated.progress.last_adaptive_teacher_loss)
            self.assertEqual(migrated.rng.getstate(), trainer.rng.getstate())
            self.assertTrue(
                all(
                    torch.equal(a, b)
                    for a, b in zip(
                        migrated.model.parameters(), trainer.model.parameters(), strict=True
                    )
                )
            )
            self.assertEqual(migrated.optimizer.state_dict(), trainer.optimizer.state_dict())
            payload["curriculum_state"] = {"batch_complete": False}
            torch.save(payload, checkpoint)
            with self.assertRaisesRegex(ValueError, "completed batch"):
                SelfPlayTrainer.from_checkpoint(checkpoint)
            payload["route_planning_protocol"] = "off"
            torch.save(payload, checkpoint)
            with self.assertRaisesRegex(ValueError, "route-planning policy"):
                SelfPlayTrainer.from_checkpoint(checkpoint)
        with self.assertRaisesRegex(ValueError, "route_planning must be a boolean"):
            TrainingConfig(route_planning="true")

    def test_checkpoint_with_previous_default_top_k_uses_new_normal_tiers(self):
        trainer = self.trainer(seed=412)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            trainer.save_checkpoint(checkpoint, (STATE,))
            contents = torch.load(checkpoint, map_location="cpu")
            contents["training_config"]["tier_top_k"] = (2, 5, 10, 15, 20)
            expected_model = {name: value.clone() for name, value in contents["state_dict"].items()}
            expected_rng = contents["policy_rng_state"]
            torch.save(contents, checkpoint)

            restored = SelfPlayTrainer.from_checkpoint(checkpoint)

        self.assertEqual(restored.config.tier_top_k, (2, 4, 6, 8, 10))
        self.assertEqual(restored.config.tier_epsilons, (0.05, 0.10, 0.20, 0.35, 0.35))
        self.assertEqual(restored.rng.getstate(), expected_rng)
        self.assertTrue(
            all(
                torch.equal(restored.model.state_dict()[name].cpu(), value)
                for name, value in expected_model.items()
            )
        )

    def test_checkpoint_reuses_verified_generated_state_hashes(self):
        trainer = self.trainer()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.hansa"
            state.write_bytes(b"generated state")
            checkpoint = root / "checkpoint.pth"
            expected_hash = _file_sha256(state)

            with mock.patch(
                "training.self_play._file_sha256",
                wraps=_file_sha256,
            ) as file_hash:
                trainer.save_checkpoint(checkpoint, (state,))
                trainer.save_checkpoint(checkpoint, (state,))

            self.assertEqual(file_hash.call_count, 1)
            self.assertEqual(trainer.source_state_sha256[str(state)], expected_hash)

    def test_checkpoint_rehashes_changed_generated_state(self):
        trainer = self.trainer()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.hansa"
            state.write_bytes(b"first generated state")
            checkpoint = root / "checkpoint.pth"

            trainer.save_checkpoint(checkpoint, (state,))
            first_hash = trainer.source_state_sha256[str(state)]
            state.write_bytes(b"changed generated state with a different size")
            trainer.save_checkpoint(checkpoint, (state,))

            self.assertNotEqual(trainer.source_state_sha256[str(state)], first_hash)
            self.assertEqual(trainer.source_state_sha256[str(state)], _file_sha256(state))

    def test_checkpoint_rejects_generated_state_changed_during_hashing(self):
        trainer = self.trainer()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.hansa"
            state.write_bytes(b"generated state")

            def hash_then_change(path):
                digest = _file_sha256(path)
                path.write_bytes(b"changed while hashing")
                return digest

            with mock.patch(
                "training.self_play._file_sha256",
                side_effect=hash_then_change,
            ):
                with self.assertRaisesRegex(
                    OSError,
                    "Generated state changed while it was being hashed",
                ):
                    trainer.save_checkpoint(root / "checkpoint.pth", (state,))

    def test_resumed_checkpoint_still_rejects_changed_generated_state(self):
        trainer = self.trainer()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.hansa"
            state.write_bytes(Path(STATE).read_bytes())
            checkpoint = root / "checkpoint.pth"
            trainer.save_checkpoint(checkpoint, (state,))
            state.write_bytes(state.read_bytes() + b"changed")

            restored = SelfPlayTrainer.from_checkpoint(checkpoint)

            with self.assertRaisesRegex(
                ValueError,
                "Starting states do not match the resumed checkpoint",
            ):
                restored.train((state,), episodes=1)

    def test_failed_checkpoint_save_preserves_previous_valid_checkpoint(self):
        trainer = self.trainer()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.pth"
            trainer.save_checkpoint(checkpoint, (STATE,))
            previous = checkpoint.read_bytes()
            successful_save_count = trainer.progress.checkpoint_saves

            with mock.patch(
                "training.self_play.torch.save",
                side_effect=OSError("simulated serialization failure"),
            ):
                with self.assertRaisesRegex(OSError, "simulated serialization failure"):
                    trainer.save_checkpoint(checkpoint, (STATE,))

            self.assertEqual(checkpoint.read_bytes(), previous)
            self.assertEqual(trainer.progress.checkpoint_saves, successful_save_count)
            self.assertEqual(
                SelfPlayTrainer.from_checkpoint(checkpoint).source_state_sha256,
                trainer.source_state_sha256,
            )

    def test_legacy_tier_roster_checkpoint_migrates_without_resetting_state(self):
        trainer = self.trainer(seed=321)
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.model.layer1.weight.sum().backward()
        trainer.optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            trainer.save_checkpoint(checkpoint, (STATE,))
            contents = torch.load(checkpoint, map_location="cpu")
            contents["training_config"].pop("tier_rosters")
            contents["training_config"].update(
                {
                    "three_player_tiers": (1, 3, 5),
                    "four_player_tiers": (1, 2, 4, 5),
                    "five_player_tiers": (1, 2, 3, 4, 5),
                }
            )
            expected_model = {name: value.clone() for name, value in contents["state_dict"].items()}
            expected_optimizer = contents["optimizer_state_dict"]
            expected_progress = contents["training_progress"]
            torch.save(contents, checkpoint)

            restored = SelfPlayTrainer.from_checkpoint(checkpoint)

        self.assertEqual(
            restored.config.tier_rosters,
            TierRosterConfig(),
        )
        self.assertEqual(restored.progress.training_updates, expected_progress["training_updates"])
        self.assertTrue(
            all(
                torch.equal(restored.model.state_dict()[name].cpu(), value)
                for name, value in expected_model.items()
            )
        )
        restored_optimizer = restored.optimizer.state_dict()
        self.assertEqual(restored_optimizer["param_groups"], expected_optimizer["param_groups"])
        for parameter_id, state in expected_optimizer["state"].items():
            for key, value in state.items():
                restored_value = restored_optimizer["state"][parameter_id][key]
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.equal(restored_value.cpu(), value))
                else:
                    self.assertEqual(restored_value, value)

    def test_checkpoint_explicitly_migrates_legacy_observation_weights_and_optimizer(self):
        trainer = self.trainer()
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.model.layer1.weight.sum().backward()
        trainer.optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            trainer.save_checkpoint(checkpoint, (STATE,))
            contents = torch.load(checkpoint, map_location="cpu")
            contents["state_dict"]["layer1.weight"] = contents["state_dict"]["layer1.weight"][
                :, :LEGACY_OBSERVATION_SIZE
            ]
            layer1_id = contents["optimizer_state_dict"]["param_groups"][0]["params"][0]
            layer1_optimizer_state = contents["optimizer_state_dict"]["state"][layer1_id]
            for key, value in tuple(layer1_optimizer_state.items()):
                if isinstance(value, torch.Tensor) and value.ndim == 2:
                    layer1_optimizer_state[key] = value[:, :LEGACY_OBSERVATION_SIZE]
            contents["observation_schema_version"] = 2
            contents["observation_size"] = LEGACY_OBSERVATION_SIZE
            contents["observation_schema_fingerprint"] = LEGACY_OBSERVATION_SCHEMA_V2_FINGERPRINT
            torch.save(contents, checkpoint)

            restored = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertTrue(restored.model.migrated_observation_schema)
            restored_layer1_id = restored.optimizer.state_dict()["param_groups"][0]["params"][0]
            restored_layer1_state = restored.optimizer.state_dict()["state"][restored_layer1_id]
            for key in ("exp_avg", "exp_avg_sq"):
                self.assertEqual(
                    restored_layer1_state[key].shape,
                    restored.model.layer1.weight.shape,
                )
                self.assertFalse(restored_layer1_state[key][:, LEGACY_OBSERVATION_SIZE:].any())
            self.assertEqual(
                restored.optimizer.state_dict()["param_groups"],
                trainer.optimizer.state_dict()["param_groups"],
            )

    def test_checkpoint_migrates_version_three_input_optimizer_columns_neutrally(self):
        trainer = self.trainer()
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.model.layer1.weight.sum().backward()
        trainer.optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            trainer.save_checkpoint(checkpoint, (STATE,))
            contents = torch.load(checkpoint, map_location="cpu")
            original_weight = contents["state_dict"]["layer1.weight"].clone()
            contents["state_dict"]["layer1.weight"] = original_weight[
                :, :LEGACY_OBSERVATION_SIZE_V3
            ]
            layer1_id = contents["optimizer_state_dict"]["param_groups"][0]["params"][0]
            layer1_optimizer_state = contents["optimizer_state_dict"]["state"][layer1_id]
            original_optimizer_tensors = {}
            for key, value in tuple(layer1_optimizer_state.items()):
                if isinstance(value, torch.Tensor) and value.ndim == 2:
                    original_optimizer_tensors[key] = value[:, :LEGACY_OBSERVATION_SIZE_V3].clone()
                    layer1_optimizer_state[key] = original_optimizer_tensors[key]
            contents["observation_schema_version"] = 3
            contents["observation_size"] = LEGACY_OBSERVATION_SIZE_V3
            contents["observation_schema_fingerprint"] = LEGACY_OBSERVATION_SCHEMA_V3_FINGERPRINT
            torch.save(contents, checkpoint)

            restored = SelfPlayTrainer.from_checkpoint(checkpoint)

        self.assertTrue(restored.model.migrated_observation_schema)
        self.assertTrue(
            torch.equal(
                restored.model.layer1.weight.cpu()[:, :LEGACY_OBSERVATION_SIZE_V3],
                original_weight[:, :LEGACY_OBSERVATION_SIZE_V3],
            )
        )
        self.assertFalse(restored.model.layer1.weight[:, LEGACY_OBSERVATION_SIZE_V3:].any())
        restored_layer1_id = restored.optimizer.state_dict()["param_groups"][0]["params"][0]
        restored_layer1_state = restored.optimizer.state_dict()["state"][restored_layer1_id]
        for key, expected in original_optimizer_tensors.items():
            self.assertTrue(
                torch.equal(
                    restored_layer1_state[key].cpu()[:, :LEGACY_OBSERVATION_SIZE_V3],
                    expected,
                )
            )
            self.assertFalse(restored_layer1_state[key][:, LEGACY_OBSERVATION_SIZE_V3:].any())

    def test_checkpoint_migrates_version_four_input_optimizer_columns_neutrally(self):
        trainer = self.trainer()
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.model.layer1.weight.sum().backward()
        trainer.optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            trainer.save_checkpoint(checkpoint, (STATE,))
            contents = torch.load(checkpoint, map_location="cpu")
            original_weight = contents["state_dict"]["layer1.weight"].clone()
            contents["state_dict"]["layer1.weight"] = original_weight[
                :, :LEGACY_OBSERVATION_SIZE_V4
            ]
            layer1_id = contents["optimizer_state_dict"]["param_groups"][0]["params"][0]
            layer1_optimizer_state = contents["optimizer_state_dict"]["state"][layer1_id]
            original_optimizer_tensors = {}
            for key, value in tuple(layer1_optimizer_state.items()):
                if isinstance(value, torch.Tensor) and value.ndim == 2:
                    original_optimizer_tensors[key] = value[:, :LEGACY_OBSERVATION_SIZE_V4].clone()
                    layer1_optimizer_state[key] = original_optimizer_tensors[key]
            contents["observation_schema_version"] = 4
            contents["observation_size"] = LEGACY_OBSERVATION_SIZE_V4
            contents["observation_schema_fingerprint"] = LEGACY_OBSERVATION_SCHEMA_V4_FINGERPRINT
            torch.save(contents, checkpoint)

            restored = SelfPlayTrainer.from_checkpoint(checkpoint)

        self.assertTrue(restored.model.migrated_observation_schema)
        self.assertTrue(
            torch.equal(
                restored.model.layer1.weight.cpu()[:, :LEGACY_OBSERVATION_SIZE_V4],
                original_weight[:, :LEGACY_OBSERVATION_SIZE_V4],
            )
        )
        self.assertFalse(restored.model.layer1.weight[:, LEGACY_OBSERVATION_SIZE_V4:].any())
        restored_layer1_id = restored.optimizer.state_dict()["param_groups"][0]["params"][0]
        restored_layer1_state = restored.optimizer.state_dict()["state"][restored_layer1_id]
        for key, expected in original_optimizer_tensors.items():
            self.assertTrue(
                torch.equal(
                    restored_layer1_state[key].cpu()[:, :LEGACY_OBSERVATION_SIZE_V4],
                    expected,
                )
            )
            self.assertFalse(restored_layer1_state[key][:, LEGACY_OBSERVATION_SIZE_V4:].any())

    def test_tier_metrics_are_recorded_by_tier_not_seat(self):
        trainer = self.trainer()
        trajectory = trainer.collect_game(STATE)
        tier = trajectory.decisions[0].policy_tier

        metrics = trainer.tier_metrics()[tier]

        self.assertEqual(metrics["games"], 1)
        self.assertEqual(metrics["wins"], 1)
        self.assertEqual(metrics["win_rate"], 1)
        tier_decisions = sum(decision.policy_tier == tier for decision in trajectory.decisions)
        self.assertGreaterEqual(metrics["average_selected_rank"], 1)
        self.assertEqual(
            metrics["epsilon_selections"] + metrics["top_k_selections"], tier_decisions
        )

    def test_trajectory_loss_q_only_chunks_match_full_dual_head_reference(self):
        trainer = self.trainer()
        decisions = []
        equivalent_groups = ((), (7, 8), (7, 8, 9))
        for index in range(7):
            decisions.append(
                replace(
                    training_decision(
                        7,
                        0,
                        (0,),
                        0,
                        equivalent_action_indices=equivalent_groups[index % 3],
                    ),
                    observation=torch.full(
                        (ObservationEncoder.FEATURE_SIZE,),
                        index / 10,
                    ),
                    reward_to_go=float(index * 13 - 27),
                )
            )

        def full_dual_head_reference(samples):
            observations = (
                torch.stack([sample.observation for sample in samples]).float().to(device)
            )
            targets = torch.tensor(
                [sample.reward_to_go for sample in samples],
                dtype=torch.float32,
                device=device,
            )
            with torch.no_grad():
                q_values = trainer._model_outputs(observations).q_values
                return (
                    torch.stack(
                        [
                            functional.smooth_l1_loss(
                                q_values[
                                    row,
                                    torch.as_tensor(
                                        sample.equivalent_action_indices or (sample.action_index,),
                                        dtype=torch.long,
                                        device=device,
                                    ),
                                ],
                                targets[row].expand(
                                    len(sample.equivalent_action_indices or (sample.action_index,))
                                ),
                                beta=1000.0,
                            )
                            for row, sample in enumerate(samples)
                        ]
                    )
                    .mean()
                    .item()
                )

        parameters_before = tuple(
            parameter.detach().clone() for parameter in trainer.model.parameters()
        )
        for decision_count in (3, 7):
            with self.subTest(decision_count=decision_count):
                samples = tuple(decisions[:decision_count])
                expected = full_dual_head_reference(samples)
                policy_forward = trainer.model.policy_head.forward
                with mock.patch.object(
                    trainer.model.policy_head,
                    "forward",
                    wraps=policy_forward,
                ) as policy:
                    actual = trainer.trajectory_loss(
                        mock.Mock(decisions=samples),
                        chunk_size=4,
                    )

                self.assertAlmostEqual(actual, expected, places=6)
                policy.assert_not_called()

        self.assertTrue(
            all(
                torch.equal(before, after)
                for before, after in zip(parameters_before, trainer.model.parameters())
            )
        )

    def test_only_selected_output_receives_direct_training_gradient(self):
        class IndependentOutputs(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.values = torch.nn.Parameter(torch.zeros(ACTION_SPACE_SIZE))

            def forward(self, observations):
                return self.values.unsqueeze(0).expand(len(observations), -1)

        model = IndependentOutputs().to(device)
        trainer = SelfPlayTrainer(model=model, config=TrainingConfig())
        decision = replace(training_decision(7, 0, (100,), 100), reward_to_go=100.0)
        trajectory = mock.Mock(completed=True, decisions=(decision,))

        trainer.update_model((trajectory,))

        self.assertNotEqual(float(model.values[7]), 0)
        unchanged = torch.cat((model.values[:7], model.values[8:]))
        self.assertTrue(torch.equal(unchanged, torch.zeros_like(unchanged)))

    def test_nonfinite_effective_batch_is_rejected_before_optimizer_step(self):
        trainer = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=6_146),
        )
        sample = replace(tiny_training_decisions(1)[0], reward_to_go=float("nan"))
        parameters_before = tuple(
            parameter.detach().clone() for parameter in trainer.model.parameters()
        )

        with mock.patch.object(trainer.optimizer, "step", wraps=trainer.optimizer.step) as step:
            with self.assertRaisesRegex(TrainingRunError, "non-finite effective-batch loss"):
                trainer.update_model((mock.Mock(completed=True, decisions=(sample,)),))

        step.assert_not_called()
        self.assertTrue(
            all(
                torch.equal(before, after)
                for before, after in zip(parameters_before, trainer.model.parameters())
            )
        )

    def test_vectorized_q_loss_matches_legacy_loss_and_gradients(self):
        base_decision = tiny_training_decisions(1)[0]
        batch = (
            replace(
                base_decision,
                action_index=0,
                equivalent_action_indices=(0,),
                reward_to_go=-3.0,
            ),
            replace(
                base_decision,
                action_index=1,
                equivalent_action_indices=(1, 2),
                reward_to_go=2.5,
            ),
            replace(
                base_decision,
                action_index=3,
                equivalent_action_indices=(3, 4, 5, 6),
                reward_to_go=8.0,
            ),
        )
        optimized = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=6_145),
        )
        legacy = SelfPlayTrainer(
            model=TinyDualHead().to(device),
            config=TrainingConfig(seed=6_145),
        )
        legacy.model.load_state_dict(optimized.model.state_dict())

        optimized_q_loss = optimized._decision_batch_losses(batch)[0]
        optimized_q_loss.backward()

        observations = torch.stack([sample.observation for sample in batch]).float().to(device)
        targets = torch.tensor(
            [sample.reward_to_go for sample in batch],
            dtype=torch.float32,
            device=device,
        )
        legacy_outputs = legacy._model_outputs(observations)
        legacy_q_loss = torch.stack(
            [
                functional.smooth_l1_loss(
                    legacy_outputs.q_values[
                        row,
                        torch.as_tensor(
                            sample.equivalent_action_indices or (sample.action_index,),
                            dtype=torch.long,
                            device=device,
                        ),
                    ],
                    targets[row].expand(
                        len(sample.equivalent_action_indices or (sample.action_index,))
                    ),
                    beta=1000.0,
                )
                for row, sample in enumerate(batch)
            ]
        ).mean()
        legacy_q_loss.backward()

        self.assertTrue(torch.allclose(optimized_q_loss, legacy_q_loss, atol=1e-7, rtol=1e-7))
        for optimized_parameter, legacy_parameter in zip(
            optimized.model.parameters(),
            legacy.model.parameters(),
        ):
            if optimized_parameter.grad is None or legacy_parameter.grad is None:
                self.assertIsNone(optimized_parameter.grad)
                self.assertIsNone(legacy_parameter.grad)
            else:
                self.assertTrue(
                    torch.allclose(
                        optimized_parameter.grad,
                        legacy_parameter.grad,
                        atol=1e-7,
                        rtol=1e-6,
                    )
                )

    def test_equivalent_route_outputs_share_the_training_target(self):
        class IndependentOutputs(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.values = torch.nn.Parameter(torch.zeros(ACTION_SPACE_SIZE))

            def forward(self, observations):
                return self.values.unsqueeze(0).expand(len(observations), -1)

        model = IndependentOutputs().to(device)
        trainer = SelfPlayTrainer(model=model, config=TrainingConfig())
        with torch.no_grad():
            model.values[7:10] = torch.tensor([50.0, 100.0, 150.0], device=device)
        decision = replace(
            training_decision(
                7,
                0,
                (100,),
                100,
                equivalent_action_indices=(7, 8, 9),
            ),
            reward_to_go=100.0,
        )
        trajectory = mock.Mock(completed=True, decisions=(decision,))

        trainer.update_model((trajectory,))

        self.assertGreater(float(model.values[7]), 50.0)
        self.assertEqual(float(model.values[8]), 100.0)
        self.assertLess(float(model.values[9]), 150.0)
        unchanged = torch.cat((model.values[:7], model.values[10:]))
        self.assertTrue(torch.equal(unchanged, torch.zeros_like(unchanged)))

    def test_training_keeps_detached_policy_head_clipping_separate(self):
        trainer = self.trainer()
        trajectory = trainer.collect_game(STATE)

        with mock.patch("torch.nn.utils.clip_grad_norm_") as clip:
            trainer.update_model((trajectory,))

        self.assertEqual(clip.call_count, trainer.progress.training_updates)
        self.assertTrue(
            all(call.args[1] == trainer.config.max_gradient_norm for call in clip.call_args_list)
        )

    def test_checkpoint_rejects_incompatible_action_schema(self):
        trainer = self.trainer()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            trainer.save_checkpoint(checkpoint, (STATE,))
            contents = torch.load(checkpoint, map_location="cpu")
            contents["action_schema_version"] = ACTION_SCHEMA_VERSION + 1
            torch.save(contents, checkpoint)

            with self.assertRaisesRegex(ValueError, "action schema"):
                SelfPlayTrainer.from_checkpoint(checkpoint)

    def test_training_checkpoint_is_usable_for_inference(self):
        trainer = self.trainer()
        trainer.train((STATE,), episodes=1, batch_size=1)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pth"
            trainer.save_checkpoint(checkpoint, (STATE,))

            inference_model = HansaNN(model_file=checkpoint)

        self.assertFalse(inference_model.training)


if __name__ == "__main__":
    unittest.main()
