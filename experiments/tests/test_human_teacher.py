"""Human archive teacher tests on verified real historical action traces."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiments import human_teacher as teacher
from experiments.tests.test_search_teacher import FixedPolicy
from tools.audit_played_archive import verified_archive_examples

FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/htn-draft-v1-33e0997"


class HumanTeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def runner(self, model):
        trainer = SimpleNamespace(
            model=model,
            optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
            config=SimpleNamespace(decision_batch_size=16, full_income_square_green_city=True),
            progress=SimpleNamespace(completed_games=500),
            _clip_q_gradients=lambda: torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0),
        )
        return SimpleNamespace(
            trainer=trainer,
            config=SimpleNamespace(seed=124),
            batch_number=2,
            stop_after_evaluation_callback=None,
            _report=lambda _: None,
            evaluation_suite_directory=Path("training_data/generated/evaluation"),
        )

    def test_verified_real_game_teaches_q_and_preserves_archive(self):
        (archive,) = (FIXTURE / "played_games/map2/3p").glob("*.htn")
        before = {p: p.read_bytes() for p in (archive, archive.with_suffix(".json"))}
        (examples,) = verified_archive_examples(
            [archive],
            root=FIXTURE,
            eligible_actions=lambda game, legal: teacher.eligible_actions(
                game, legal, full_income_square_green_city=True
            ),
        ).values()
        self.assertTrue(examples)
        example = examples[0]
        better = example.legal_groups[example.selected_group]
        baseline = next(
            g for i, g in enumerate(example.legal_groups) if i != example.selected_group
        )
        model = FixedPolicy(baseline[0], better[0])
        with torch.no_grad():
            model.bias.zero_()
            model.bias[list(baseline)] = 100
            model.bias[list(better)] = 90
        runner = self.runner(model)
        shadow = deepcopy(model.policy_head.state_dict())
        with patch.object(
            teacher, "sample_decisions", side_effect=lambda examples, rng: [examples[0]]
        ):
            receipt = teacher.teach_batch(runner, root=FIXTURE)
        self.assertTrue(receipt["updated"], receipt)
        self.assertEqual(receipt["q_margin_improved"], 1)
        self.assertEqual(runner.trainer.progress.completed_games, 500)
        for key, value in shadow.items():
            self.assertTrue(torch.equal(value, model.policy_head.state_dict()[key]))
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_failed_update_rolls_back_warm_adam_and_q(self):
        model = FixedPolicy()
        runner = self.runner(model)
        model.bias.sum().backward()
        runner.trainer.optimizer.step()
        runner.trainer.optimizer.zero_grad(set_to_none=True)
        before = deepcopy(model.state_dict())
        adam = deepcopy(runner.trainer.optimizer.state_dict())

        def failure(trainer, preferences):
            self.assertTrue(preferences)
            with torch.no_grad():
                model.bias.fill_(float("nan"))
            trainer.optimizer.state[model.bias]["step"].add_(1)
            raise ValueError("forced failure")

        with patch.object(teacher, "optimize_preferences", side_effect=failure):
            result = teacher.teach_batch(runner, root=FIXTURE)
        self.assertFalse(result["updated"])
        self.assertEqual(result["statuses"]["update_rolled_back"], 1)
        for key, value in before.items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]))
        for key, value in adam["state"][0].items():
            self.assertTrue(
                torch.equal(value, runner.trainer.optimizer.state_dict()["state"][0][key])
            )

    def test_cutoff_skips_no_update(self):
        runner = self.runner(FixedPolicy())
        runner.stop_after_evaluation_callback = lambda: True
        receipt = teacher.teach_batch(runner, root=FIXTURE)
        self.assertFalse(receipt["updated"])
        self.assertFalse(runner.trainer.optimizer.state)

    def test_empty_archive_no_mutation(self):
        model = FixedPolicy()
        runner = self.runner(model)
        before = deepcopy(model.state_dict())
        with TemporaryDirectory() as folder:
            summary = teacher.teach_batch(runner, root=folder)
        self.assertFalse(summary["updated"])
        self.assertFalse(summary["archive_ids"])
        self.assertFalse(runner.trainer.optimizer.state)
        for key, value in before.items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]))

    def test_corrupt_archive_no_mutation(self):
        model = FixedPolicy()
        runner = self.runner(model)
        # Invalid archives must not touch an existing, warm optimizer either.
        optimizer = runner.trainer.optimizer
        model.bias.sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        before = deepcopy(model.state_dict())
        adam = deepcopy(optimizer.state_dict())
        with TemporaryDirectory() as folder:
            path = Path(folder) / "played_games/map2/3p/broken.htn"
            path.parent.mkdir(parents=True)
            path.write_text("invalid")
            path.with_suffix(".json").write_text("{}")
            with patch.object(teacher, "optimize_preferences") as optimize:
                result = teacher.teach_batch(runner, root=folder)
            optimize.assert_not_called()
            self.assertEqual(result["statuses"]["invalid_or_unsupported"], 1)
            self.assertFalse(result["updated"])
            self.assertEqual(path.read_text(), "invalid")
        for key, value in before.items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]))
        actual = optimizer.state_dict()
        self.assertEqual(actual["param_groups"], adam["param_groups"])
        self.assertEqual(actual["state"].keys(), adam["state"].keys())
        for index, state in adam["state"].items():
            self.assertEqual(actual["state"][index].keys(), state.keys())
            for key, value in state.items():
                self.assertTrue(torch.equal(value, actual["state"][index][key]))
