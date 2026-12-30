"""Combined targeted teaching uses the same capped optional transaction."""

from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import random

import torch

from ai.observation_encoder import ObservationEncoder
from experiments import search_teacher as teacher
from experiments import setup_search_teacher, targeted_search_teacher
from experiments.tests.test_search_teacher import FixedPolicy


class Pool:
    def __init__(self, count):
        self.items = tuple(object() for _ in range(count))
        self.capture_errors = 0

    def drain(self):
        items, self.items = self.items, ()
        return items


class CombinedTargetedSearchTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model = FixedPolicy(1, 2).eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        self.model.bias.sum().backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        trainer = SimpleNamespace(
            model=self.model,
            optimizer=self.optimizer,
            config=SimpleNamespace(decision_batch_size=16, full_income_square_green_city=True),
            rng=random.Random(124),
            _clip_q_gradients=lambda: torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0),
        )
        self.runner = SimpleNamespace(
            trainer=trainer,
            config=SimpleNamespace(seed=124),
            batch_number=2,
            stop_after_evaluation_callback=None,
            _report=lambda message: None,
        )
        self.preference = teacher.Preference(
            torch.zeros(ObservationEncoder.FEATURE_SIZE), (2,), (1,)
        )

    def assert_state_equal(self, first, second):
        if isinstance(first, torch.Tensor):
            self.assertTrue(torch.equal(first, second))
        elif isinstance(first, dict):
            self.assertEqual(first.keys(), second.keys())
            for key in first:
                self.assert_state_equal(first[key], second[key])
        elif isinstance(first, (list, tuple)):
            self.assertEqual(len(first), len(second))
            for left, right in zip(first, second, strict=True):
                self.assert_state_equal(left, right)
        else:
            self.assertEqual(first, second)

    def test_targeted_slots_share_200_budget_and_preserve_original_tradeoff_count(self):
        placement, setup = Pool(60), Pool(40)
        no_lesson = teacher.LessonResult("no_improvement")
        with (
            patch.object(teacher, "generated_position", return_value=object()) as generated,
            patch.object(teacher, "find_preference", return_value=no_lesson) as ordinary,
            patch.object(
                targeted_search_teacher, "find_final_placement_preference", return_value=no_lesson
            ) as move,
            patch.object(
                setup_search_teacher, "find_setup_preference", return_value=no_lesson
            ) as first,
        ):
            result = teacher.teach_batch(
                self.runner, 200, final_placement_pool=placement, setup_pool=setup
            )
        self.assertEqual(result["attempted"], 200)
        self.assertEqual(result["final_placement_slots"], 40)
        self.assertEqual(result["setup_slots"], 20)
        self.assertEqual(generated.call_count, 140)
        self.assertEqual(ordinary.call_count, 140)
        self.assertEqual(move.call_count, 40)
        self.assertEqual(first.call_count, 20)
        self.assertEqual(sum(call.kwargs["allow_tradeoff"] for call in ordinary.call_args_list), 20)
        self.assertFalse(result["updated"])
        self.assertFalse(placement.items)
        self.assertFalse(setup.items)

    def test_both_targeted_labels_one_real_warm_adam_step(self):
        no_lesson = teacher.LessonResult("no_improvement")
        accepted_move = teacher.LessonResult("accepted", self.preference, 10, 3, "final_placement")
        # Distinct groups ensure a dropped label cannot masquerade as two
        # improvements merely because both labels measured one margin.
        setup_preference = teacher.Preference(
            torch.zeros(ObservationEncoder.FEATURE_SIZE), (4,), (3,)
        )
        with torch.no_grad():
            self.model.bias[3] = 100
            self.model.bias[4] = 90
        accepted_setup = teacher.LessonResult("accepted", setup_preference, 20, 3, "verified_setup")
        preferences = [self.preference, setup_preference]
        before = teacher.preference_margins(self.model, preferences)
        head = deepcopy(self.model.policy_head.state_dict())
        with (
            patch.object(teacher, "generated_position", return_value=object()),
            patch.object(teacher, "find_preference", return_value=no_lesson),
            patch.object(
                targeted_search_teacher,
                "find_final_placement_preference",
                return_value=accepted_move,
            ),
            patch.object(
                setup_search_teacher, "find_setup_preference", return_value=accepted_setup
            ),
            patch.object(self.optimizer, "step", wraps=self.optimizer.step) as step,
        ):
            result = teacher.teach_batch(
                self.runner, 10, final_placement_pool=Pool(1), setup_pool=Pool(1)
            )
        self.assertTrue(result["updated"])
        self.assertEqual(result["accepted_types"], {"final_placement": 1, "verified_setup": 1})
        self.assertEqual(result["confirmation_pairs"], 6)
        self.assertEqual(result["q_margin_improved"], 2)
        self.assertEqual(step.call_count, 1)
        for later, earlier in zip(
            teacher.preference_margins(self.model, preferences), before, strict=True
        ):
            self.assertGreater(later, earlier)
        self.assert_state_equal(self.model.policy_head.state_dict(), head)

    def test_targeted_update_failure_restores_warm_adam_and_model(self):
        accepted = teacher.LessonResult("accepted", self.preference, 10, 3, "final_placement")
        model_before = deepcopy(self.model.state_dict())
        adam_before = deepcopy(self.optimizer.state_dict())
        original = teacher.optimize_preferences

        def update_then_fail(trainer, preferences):
            original(trainer, preferences)
            raise RuntimeError("simulated failure after actual optimizer step")

        with (
            patch.object(
                targeted_search_teacher, "find_final_placement_preference", return_value=accepted
            ),
            patch.object(teacher, "optimize_preferences", side_effect=update_then_fail),
        ):
            result = teacher.teach_batch(self.runner, 1, final_placement_pool=Pool(1))
        self.assertFalse(result["updated"])
        self.assertEqual(result["statuses"]["update_rolled_back"], 1)
        self.assert_state_equal(self.model.state_dict(), model_before)
        self.assert_state_equal(self.optimizer.state_dict(), adam_before)
