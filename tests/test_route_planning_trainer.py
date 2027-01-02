"""Opt-in plan execution through the actual collector, without fake exploration."""

from copy import deepcopy
from dataclasses import replace
from unittest import TestCase, mock

import torch

from ai.ai_model import HansaNNOutput
from game.action_schema import ACTION_SPACE_SIZE
from game.game_info import Game
from game.invariants import validate_game
from game.route_planning import RoutePlan, RoutePlanStep
from tests import test_self_play_training as fixtures
from training.self_play import (
    ActionSelection,
    MoveSelectionTelemetry,
    PointlessMoveAttributionAudit,
    SelfPlayTrainer,
    TrainingConfig,
)

TRACE = (3, 9, 99, 100, 500)  # Full Move2, then real Actions claim.


def route_fixture():
    game = Game(1, 3, seed=124, interactive_errors=False)
    game.turn_number = 4
    game.round_number = 2
    player = game.players[0]
    for route in (1, 3, 31):
        player.personal_supply_squares -= 1
        game.selected_map.routes[route].posts[0].claim(player, "square")
    validate_game(game)
    return game


def witnessed_plan(game):
    game = deepcopy(game)
    rows = []
    for index in TRACE:
        rows.append(
            RoutePlanStep(
                index,
                game.active_player,
                game.turn_number,
                game.turn_phase,
                game.current_player.paid_actions_spent_this_turn,
            )
        )
        assert game.ai_action_mask()[index]
        game.apply_ai_action(index)
        validate_game(game)
    assert game.players[0].actions_index == 1
    return RoutePlan(tuple(rows), 31)


class RoutePlanningTrainerTests(TestCase):
    def collect(self, *, enabled, epsilon=False, invalidate=False, income_policy=False):
        game = route_fixture()
        plan = witnessed_plan(game)
        if invalidate:
            plan = replace(
                plan, steps=(plan.steps[0], replace(plan.steps[1], actor=1), *plan.steps[2:])
            )
        trainer = SelfPlayTrainer(
            model=fixtures.TinyDualHead(),
            config=TrainingConfig(
                max_actions=len(TRACE),
                route_planning=enabled,
                disable_move_action=False,
                full_income_square_green_city=income_policy,
            ),
        )
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        # The first policy decision is actually sampled. The later indices
        # would be chosen only if a committed plan is absent or invalidated.
        ordinary = iter(TRACE if not enabled or epsilon or invalidate else TRACE[:1])
        calls = []

        def choose(_scores, legal_indices, _tier, groups=None, semantic_q_scores=None):
            index = next(ordinary)
            calls.append(index)
            self.assertIn(index, legal_indices)
            groups = groups or tuple((index,) for index in legal_indices)
            group = next(group for group in groups if index in group)
            return ActionSelection(index, epsilon, 1, len(groups), group, (0.0,) * len(groups))

        def prove_plan(board, _action, legal, _groups, _q, _score, *, legal_for_board):
            self.assertEqual(set(legal_for_board(board)), set(legal))
            if income_policy:
                # Construct a legal stock distribution where full Income needs
                # a merchant; raw mask permits the smaller Income but the
                # inherited policy masks it. The hypothetical proof must too.
                from game.action_schema import INCOME

                branch = deepcopy(board)
                actor = branch.current_player
                actor.personal_supply_squares += actor.general_stock_squares - 1
                actor.general_stock_squares = 1
                if not actor.general_stock_circles:
                    actor.personal_supply_circles -= 1
                    actor.general_stock_circles += 1
                validate_game(branch)
                self.assertTrue(branch.ai_action_mask()[INCOME.start])
                self.assertNotIn(INCOME.start, legal_for_board(branch))
                self.assertIn(INCOME.start + 1, legal_for_board(branch))
            return plan

        with (
            mock.patch("training.self_play.load_game", return_value=deepcopy(game)),
            mock.patch.object(
                trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
            ),
            mock.patch.object(trainer, "_select_action", side_effect=choose),
            # This fixture isolates the legacy route-plan queue, including an
            # intentionally invalid binding. The first-Actions queue is tested
            # independently by test_first_actions_plan.
            mock.patch("training.self_play.first_actions_plan", return_value=None),
            mock.patch("training.self_play.select_route_plan", side_effect=prove_plan) as prove,
            mock.patch.object(trainer.optimizer, "step") as optimizer_step,
        ):
            result = trainer.collect_game(
                fixtures.STATE, evaluation=not income_policy, capture_action_limit=True
            )
        optimizer_step.assert_not_called()
        self.assertEqual(result.action_trace, TRACE)
        self.assertFalse(result.completed)  # Five-action diagnostic prefix, not a training game.
        self.assertEqual(result.route_planning_enabled, enabled)
        return trainer, result, calls, prove.call_count

    def test_default_and_epsilon_never_invoke_planner(self):
        for enabled, epsilon in ((False, False), (True, True)):
            with self.subTest(enabled=enabled, epsilon=epsilon):
                _, result, calls, proof_calls = self.collect(enabled=enabled, epsilon=epsilon)
                self.assertEqual(tuple(calls), TRACE)
                self.assertEqual(proof_calls, 0)
                self.assertEqual(result.route_plans_committed, 0)
                self.assertFalse(any(row.route_planned for row in result.decisions))

    def test_committed_steps_do_not_resample_and_get_only_real_rewards(self):
        _, baseline, _, _ = self.collect(enabled=False)
        trainer, result, calls, proof_calls = self.collect(enabled=True)
        self.assertEqual(calls, [TRACE[0]])
        self.assertEqual(proof_calls, 1)
        self.assertEqual(result.route_plan_attempts, 1)
        self.assertEqual(result.route_plans_committed, 1)
        self.assertEqual(result.route_plans_converted, 1)
        self.assertEqual(result.route_plans_aborted, 0)
        self.assertEqual(result.route_plan_interactions, len(TRACE))
        self.assertGreaterEqual(result.route_plan_seconds, 0)
        self.assertTrue(all(row.route_planned for row in result.decisions))
        self.assertEqual(result.decisions[0].route_plan_original_action, TRACE[0])
        self.assertTrue(all(row.route_plan_original_action is None for row in result.decisions[1:]))
        self.assertTrue(
            all(row.model_rank == 0 and not row.used_epsilon for row in result.decisions)
        )
        self.assertTrue(
            all(
                not row.upgrade_demonstration and not row.scripted_filler
                for row in result.decisions
            )
        )
        self.assertEqual(
            [row.player_reward_deltas for row in result.decisions],
            [row.player_reward_deltas for row in baseline.decisions],
        )
        trainer._record_tier_metrics(result)
        self.assertEqual(trainer.progress.tier_top_k_selections, {})
        self.assertEqual(trainer.progress.tier_epsilon_selections, {})

    def test_invalid_queued_step_aborts_and_resumes_original_policy(self):
        _, result, calls, proof_calls = self.collect(enabled=True, invalidate=True)
        self.assertEqual(tuple(calls), TRACE)
        self.assertEqual(proof_calls, 1)
        self.assertEqual(result.route_plans_committed, 1)
        self.assertEqual(result.route_plans_aborted, 1)
        self.assertEqual(result.route_plans_converted, 0)
        self.assertEqual(result.route_plan_interactions, 1)
        self.assertTrue(result.decisions[0].route_planned)
        self.assertFalse(any(row.route_planned for row in result.decisions[1:]))

    def test_existing_income_green_policy_still_filters_speculative_choices(self):
        trainer, result, calls, proof_calls = self.collect(enabled=True, income_policy=True)
        self.assertTrue(trainer.config.full_income_square_green_city)
        self.assertEqual(calls, [TRACE[0]])
        self.assertEqual(proof_calls, 1)
        self.assertEqual(result.route_plans_committed, 1)
        self.assertEqual(result.route_plans_converted, 1)
        self.assertEqual(result.route_plan_interactions, len(TRACE))
        # Unfinished training trace discarded as before.
        self.assertFalse(result.decisions)

    def test_pointless_audit_never_attributes_planned_rank_zero_to_top_k(self):
        self.assertEqual(
            PointlessMoveAttributionAudit._selection_source(
                MoveSelectionTelemetry("initial_pickup", False, 0, True)
            ),
            "other",
        )
