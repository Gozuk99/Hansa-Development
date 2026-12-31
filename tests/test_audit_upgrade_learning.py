from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch

from tests.test_self_play_training import TinyDualHead, tiny_training_decisions
from tools.audit_upgrade_learning import compare_orders, parse_args, score_paid_lesson, summarize
from training.self_play import SelfPlayTrainer, TrainingConfig, UpgradeDemonstrationRanking


class TinyAuditModel(TinyDualHead):
    def forward_q(self, observations):
        return self(observations).q_values


def teacher_decision(*, chosen_q=0.0, rank=1):
    ranking = UpgradeDemonstrationRanking(
        step=0,
        turn=1,
        actor=1,
        phase="actions",
        action_category="place",
        action_index=0,
        tier=1,
        model_rank=rank,
        legal_group_count=3,
        top_k=2,
        effective_top_k=2,
        top_k_eligible=rank <= 2,
        chosen_q=chosen_q,
        best_alternative_q=0.0,
        q_gap=0.0,
    )
    return replace(
        tiny_training_decisions(1)[0],
        equivalent_action_indices=(0, 2),
        equivalent_action_groups=((0, 2),),
        upgrade_demonstration=True,
        upgrade_demonstration_return=450.0,
        reward_to_go=450.0,
        upgrade_demonstration_alternative_groups=((1,),),
        upgrade_demonstration_ranking=ranking,
    )


class UpgradeLearningAuditTests(unittest.TestCase):
    def test_group_mean_rank_excludes_illegal_outputs(self):
        decision = teacher_decision()
        values = torch.zeros_like(decision.legal_action_mask, dtype=torch.float32)
        values[:5] = torch.tensor([1.0, 4.0, 3.0, 5.0, 10000.0])
        result = score_paid_lesson(values, decision)
        self.assertEqual(result["chosen_q"], 2.0)
        self.assertEqual(result["rank"], 3)
        self.assertEqual(result["legal_groups"], 3)
        self.assertEqual(result["gap"], -3.0)
        self.assertEqual(result["teacher_reference_gap"], -2.0)

    def test_tied_values_use_original_action_order(self):
        decision = teacher_decision()
        values = torch.zeros_like(decision.legal_action_mask, dtype=torch.float32)
        self.assertEqual(score_paid_lesson(values, decision)["rank"], 1)

    def test_invalid_groups_rejected(self):
        decision = replace(teacher_decision(), equivalent_action_groups=((0, 2), (2, 3)))
        with self.assertRaisesRegex(ValueError, "semantic"):
            score_paid_lesson(
                torch.zeros_like(decision.legal_action_mask, dtype=torch.float32), decision
            )

    def test_comparison_keeps_caller_weights_optimizer_and_rng_unchanged(self):
        model = TinyAuditModel()
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
        trainer = SelfPlayTrainer(model=model, config=TrainingConfig(seed=124))
        teacher = teacher_decision()
        ordinary = tiny_training_decisions(5)[1:]
        trajectory = Mock(
            completed=True,
            decisions=(
                teacher,
                replace(teacher, route_planned=True),
                replace(teacher, adaptive_goal_source="teacher"),
                *ordinary,
            ),
        )
        initial = deepcopy(trainer.model.state_dict())
        optimizer_before = deepcopy(trainer.optimizer.state_dict())
        rng_before = trainer.rng.getstate()
        report = compare_orders(trainer, trajectory, "mid")
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["teacher_samples"], 1)
        self.assertEqual(report["ordinary_samples"], len(ordinary))
        self.assertEqual(report["ordinary_steps"], 1)
        self.assertTrue(report["teacher_first_step"])
        self.assertTrue(report["teacher_last_step"])
        self.assertGreater(report["after_teacher"][0]["chosen_q"], report["before"][0]["chosen_q"])
        self.assertTrue(
            all(torch.equal(v, trainer.model.state_dict()[k]) for k, v in initial.items())
        )
        self.assertEqual(optimizer_before, trainer.optimizer.state_dict())
        self.assertEqual(rng_before, trainer.rng.getstate())
        self.assertEqual(teacher.upgrade_demonstration_return, 450.0)
        self.assertEqual(summarize([report])["setup"]["count"], 1)

    def test_saved_adam_momentum_is_copied_not_consumed_by_audit(self):
        model = TinyAuditModel()
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
        trainer = SelfPlayTrainer(model=model, config=TrainingConfig(seed=124))
        ordinary = tiny_training_decisions(5)[1:]
        trainer._optimize_effective_batch(ordinary)
        decision = teacher_decision()
        with torch.no_grad():
            values = trainer.model.forward_q(decision.observation.unsqueeze(0))[0]
        measured = score_paid_lesson(values, decision)
        decision = replace(
            decision,
            upgrade_demonstration_ranking=replace(
                decision.upgrade_demonstration_ranking,
                chosen_q=measured["chosen_q"],
                model_rank=measured["rank"],
            ),
        )
        trajectory = Mock(completed=True, decisions=(decision, *ordinary))
        before = deepcopy(trainer.optimizer.state_dict())
        report = compare_orders(trainer, trajectory, "mid")
        self.assertEqual(report["status"], "ok")
        after = trainer.optimizer.state_dict()
        self.assertEqual(before["param_groups"], after["param_groups"])
        self.assertTrue(before["state"])
        self.assertEqual(before["state"].keys(), after["state"].keys())
        for key, state in before["state"].items():
            for name, value in state.items():
                other = after["state"][key][name]
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(value, other))
                else:
                    self.assertEqual(value, other)

    def test_incomplete_trajectory_cannot_trigger_updates(self):
        model = TinyAuditModel()
        trainer = SelfPlayTrainer(model=model, config=TrainingConfig(seed=124))
        report = compare_orders(
            trainer, Mock(completed=False, decisions=tiny_training_decisions(2)), "mid"
        )
        self.assertEqual(report["status"], "no_completed_paid_lesson")
        self.assertEqual(len(trainer.optimizer.state), 0)

    def test_cli_requires_explicit_read_only_input(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "example.pth"
            args = parse_args(["--model", str(path), "--cases", "1", "--seed", "1"])
        self.assertEqual(args.model, path)
        self.assertEqual(args.cases, 1)
        self.assertIsNone(args.checkpoint)
        with self.assertRaises(SystemExit):
            parse_args([])
        with self.assertRaises(SystemExit):
            parse_args(["--model", "model.pth", "--checkpoint", "checkpoint.pth"])


if __name__ == "__main__":
    unittest.main()
