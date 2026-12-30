"""Regression tests for return-magnitude sensitivity in the actual Q objectives."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch

from ai.ai_model import device
from tests import test_self_play_training as fixtures
from training.self_play import (
    Q_RETURN_LOSS_BETA,
    UNDO_INITIAL_PREFERENCE_WEIGHT,
    SelfPlayTrainer,
    TrainingConfig,
    q_return_loss,
    upgrade_demonstration_return_loss,
    upgrade_demonstration_preference_loss,
    policy_quality_signal,
    policy_batch_losses,
)


class QReturnSensitivityTests(unittest.TestCase):
    def test_realistic_upgrade_increase_changes_correct_direction_and_magnitude(self):
        prediction = torch.tensor([361.96, 361.96, 700.0, 700.0], requires_grad=True)
        targets = torch.tensor([600.0, 650.0, 600.0, 650.0])
        original = prediction.detach().clone()
        q_return_loss(prediction, targets, reduction="sum").backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([-0.23804, -0.28804, 0.1, 0.05]))
        # Neither targets nor predictions are clipped or normalized.
        torch.testing.assert_close(prediction.detach(), original)
        torch.testing.assert_close(targets, torch.tensor([600.0, 650.0, 600.0, 650.0]))

    def test_large_errors_are_finite_and_gradient_bounded_not_targets_clipped(self):
        prediction = torch.tensor([0.0, 0.0, 1_000_000.0], requires_grad=True)
        targets = torch.tensor([30_000.0, -100_000.0, 1_000_000.0])
        losses = q_return_loss(prediction, targets, reduction="none")
        self.assertEqual(Q_RETURN_LOSS_BETA, 1000.0)
        torch.testing.assert_close(losses, torch.tensor([29_500.0, 99_500.0, 0.0]))
        self.assertTrue(torch.isfinite(losses).all())
        losses.sum().backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([-1.0, 1.0, 0.0]))

    def test_demonstration_preference_and_real_return_can_cooperate_or_conflict(self):
        sample = replace(
            fixtures.tiny_training_decisions(1)[0],
            action_index=0,
            equivalent_action_indices=(0, 2),
            reward_to_go=600.0,
            upgrade_demonstration_return=600.0,
            upgrade_demonstration_alternative_groups=((1,),),
        )
        # The old return loss overwhelmed the relative preference at Q=700.
        # With the more sensitive return fit, the preference now raises it.
        # A much larger overprediction at Q=950 still correctly falls.
        for selected_q, expected_gradient in ((700.0, -0.075), (950.0, 0.05)):
            with self.subTest(selected_q=selected_q):
                q = torch.tensor([selected_q, 1200.0, selected_q], requires_grad=True)
                loss = upgrade_demonstration_return_loss(q, sample) + (
                    UNDO_INITIAL_PREFERENCE_WEIGHT
                    * upgrade_demonstration_preference_loss(q, sample)
                )
                loss.backward()
                torch.testing.assert_close(
                    q.grad, torch.tensor([expected_gradient, 0.0, expected_gradient])
                )

    def test_actual_ordinary_demonstration_diagnostic_and_policy_parity(self):
        model = fixtures.TinyDualHead().to(device)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.q_head.bias[0] = 361.96
            model.q_head.bias[2] = 361.96
        trainer = SelfPlayTrainer(model=model, config=TrainingConfig(seed=124))
        for target, expected_gradient in [(600.0, -0.23804), (650.0, -0.28804)]:
            with self.subTest(target=target):
                sample = replace(
                    fixtures.tiny_training_decisions(1)[0],
                    equivalent_action_indices=(0, 2),
                    reward_to_go=target,
                    upgrade_demonstration_return=target,
                )
                outputs = trainer._model_outputs(sample.observation[None].to(device))
                standalone_q = outputs.q_values[0].detach().clone().requires_grad_()
                demo_loss = upgrade_demonstration_return_loss(standalone_q, sample)
                expected_loss = (361.96 - target) ** 2 / 2000.0
                self.assertAlmostEqual(demo_loss.item(), expected_loss, places=4)
                demo_loss.backward()
                self.assertAlmostEqual(standalone_q.grad[0].item(), expected_gradient / 2, places=6)
                self.assertAlmostEqual(standalone_q.grad[2].item(), expected_gradient / 2, places=6)
                self.assertEqual(standalone_q.grad.count_nonzero().item(), 2)
                model.zero_grad(set_to_none=True)
                ordinary_loss, policy_loss, *_ = trainer._decision_batch_loss_components((sample,))
                self.assertAlmostEqual(ordinary_loss.item(), demo_loss.item(), places=6)
                self.assertAlmostEqual(
                    trainer.trajectory_loss(SimpleNamespace(decisions=(sample,))),
                    expected_loss,
                    places=4,
                )
                ordinary_loss.backward()
                torch.testing.assert_close(model.q_head.bias.grad, standalone_q.grad)
                self.assertIsNone(model.policy_head.bias.grad)
                model.zero_grad(set_to_none=True)
                # Policy remains the preexisting raw-return objective and has no Q gradient.
                reference_signals = policy_quality_signal(
                    torch.tensor([target], device=device), trainer.config.policy_return_scale
                )
                expected_policy = policy_batch_losses(
                    outputs.policy_logits, (sample,), reference_signals
                ).mean()
                torch.testing.assert_close(policy_loss, expected_policy)
                policy_loss.backward()
                self.assertIsNone(model.q_head.bias.grad)
                self.assertIsNone(model.trunk.weight.grad)
                self.assertIsNotNone(model.policy_head.bias.grad)
                self.assertEqual(sample.reward_to_go, target)
                self.assertEqual(sample.upgrade_demonstration_return, target)
