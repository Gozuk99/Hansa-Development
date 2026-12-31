"""Route-candidate teacher uses existing policy head, not the Q/trunk."""

from copy import deepcopy
from dataclasses import replace
from unittest import TestCase, mock

import torch

from ai.ai_model import HansaNNOutput
from game.action_schema import ACTION_SPACE_SIZE
from game.game_info import Game
from game.invariants import validate_game
from tests import test_self_play_training as fixtures
from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig, TrainingRunError


def snapshot(trainer):
    weights = {name: value.detach().clone() for name, value in trainer.model.state_dict().items()}
    moments = {
        name: {
            key: value.detach().clone() if isinstance(value, torch.Tensor) else value
            for key, value in trainer.optimizer.state.get(parameter, {}).items()
        }
        for name, parameter in trainer.model.named_parameters()
    }
    return weights, moments


class AdaptiveGoalTrainerTests(TestCase):
    def trainer(self, **kwargs):
        return SelfPlayTrainer(
            model=fixtures.TinyDualHead(), config=TrainingConfig(route_planning=True, **kwargs)
        )

    def test_real_candidate_teacher_does_not_override_epsilon_and_replans(self):
        game = Game(1, 3, seed=124, interactive_errors=False, use_mission_cards=False)
        validate_game(game)
        for epsilon in (False, True):
            with self.subTest(epsilon=epsilon):
                trainer = self.trainer(max_actions=4, disable_move_action=False)
                q = torch.zeros((1, ACTION_SPACE_SIZE))

                def choose(_scores, legal, _tier, groups=None, _semantic_q_scores=None, **_kwargs):
                    groups = groups or tuple((index,) for index in legal)
                    return ActionSelection(
                        groups[0][0], epsilon, 1, len(groups), groups[0], (0.0,) * len(groups)
                    )

                with (
                    mock.patch("training.self_play.load_game", return_value=deepcopy(game)),
                    mock.patch.object(trainer, "_model_outputs", return_value=HansaNNOutput(q, q)),
                    mock.patch.object(trainer, "_select_action", side_effect=choose),
                    mock.patch("training.self_play.select_route_plan", return_value=None),
                ):
                    result = trainer.collect_game(
                        fixtures.STATE,
                        evaluation=True,
                        capture_action_limit=True,
                        adaptive_goal_evaluation_mode="teacher",
                    )
                self.assertEqual(result.adaptive_goal_mode, "teacher")
                self.assertFalse(result.completed)
                if epsilon:
                    self.assertEqual(result.adaptive_teacher_choices, 0)
                    self.assertEqual(result.adaptive_goal_attempts, 0)
                    self.assertTrue(all(row.used_epsilon for row in result.decisions))
                else:
                    self.assertGreater(result.adaptive_teacher_choices, 1)
                    self.assertEqual(result.adaptive_teacher_labels, 0)  # Evaluation is read-only.
                    taught = [
                        row for row in result.decisions if row.adaptive_goal_source == "teacher"
                    ]
                    self.assertEqual(len(taught), result.adaptive_teacher_choices)
                    self.assertTrue(
                        all(row.model_rank == 0 and not row.used_epsilon for row in taught)
                    )
                    self.assertTrue(all(row.legal_action_mask[row.action_index] for row in taught))
                    self.assertTrue(
                        all(
                            any(
                                row.action_index in group
                                for group in row.adaptive_goal_candidate_groups
                            )
                            for row in taught
                        )
                    )
                    self.assertFalse(
                        any(row.upgrade_demonstration or row.scripted_filler for row in taught)
                    )
                    self.assertGreater(result.adaptive_goal_attempts, 1)

    def test_fresh_evaluation_without_verified_head_falls_back_to_q(self):
        game = Game(1, 3, seed=124, interactive_errors=False, use_mission_cards=False)
        trainer = self.trainer(max_actions=1, disable_move_action=False)
        q = torch.zeros((1, ACTION_SPACE_SIZE))
        with (
            mock.patch("training.self_play.load_game", return_value=game),
            mock.patch.object(trainer, "_model_outputs", return_value=HansaNNOutput(q, q)),
            mock.patch("training.self_play.adaptive_goal_candidates") as candidates,
            mock.patch("training.self_play.select_route_plan", return_value=None),
        ):
            result = trainer.collect_game(
                fixtures.STATE, evaluation=True, capture_action_limit=True
            )
        self.assertEqual(result.adaptive_goal_mode, "fallback")
        candidates.assert_not_called()
        self.assertFalse(result.decisions[0].adaptive_goal_source)

    def test_teacher_gradient_and_adam_are_isolated(self):
        trainer = self.trainer(decision_batch_size=2)
        samples = fixtures.tiny_training_decisions(4)
        # Prime actual optimizer moments for both Q and policy, making a
        # mistaken zero gradient (rather than None) detectable via momentum.
        trainer._optimize_effective_batch(samples)
        teacher = tuple(
            replace(
                row,
                adaptive_goal_source="teacher",
                adaptive_teacher_label=True,
                adaptive_goal_candidate_groups=((0,), (1,), (2,), (3,)),
            )
            for row in samples
        )
        old, old_adam = snapshot(trainer)
        self.assertGreater(trainer._optimize_adaptive_teacher(teacher), 0)
        new, new_adam = snapshot(trainer)
        for name in old:
            if not name.startswith("policy_head."):
                self.assertTrue(torch.equal(old[name], new[name]), name)
                for key in old_adam[name]:
                    self.assertTrue(
                        torch.equal(old_adam[name][key], new_adam[name][key]), (name, key)
                    )
        self.assertTrue(
            any(
                not torch.equal(old[name], new[name])
                for name in old
                if name.startswith("policy_head.")
            )
        )
        self.assertGreater(
            new_adam["policy_head.weight"]["step"], old_adam["policy_head.weight"]["step"]
        )
        # Ordinary return objective excludes teacher head rows, but does not
        # alter their ordinary Q targets or Q gradient.
        ordinary = trainer._decision_batch_loss_components(samples)
        taught = trainer._decision_batch_loss_components(teacher)
        self.assertTrue(torch.equal(ordinary[0], taught[0]))
        self.assertEqual(taught[1].item(), 0.0)

    def test_invalid_teacher_mask_and_epsilon_rejected(self):
        trainer = self.trainer()
        row = fixtures.tiny_training_decisions(1)[0]
        for groups, epsilon in ((((0,), (4,)), False), (((0,), (1,)), True), (((0,), (0,)), False)):
            with self.subTest(groups=groups, epsilon=epsilon):
                with self.assertRaises(TrainingRunError):
                    trainer._optimize_adaptive_teacher(
                        (
                            replace(
                                row,
                                adaptive_goal_source="teacher",
                                adaptive_teacher_label=True,
                                adaptive_goal_candidate_groups=groups,
                                used_epsilon=epsilon,
                            ),
                        )
                    )
