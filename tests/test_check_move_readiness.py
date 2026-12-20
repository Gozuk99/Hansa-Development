import unittest
from contextlib import redirect_stderr
from functools import cache
import io
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import ACTION_SPACE_SIZE
from notation.review import ranked_action_values
from tools import check_move_readiness
from training.near_term_win import generate_near_term_win
from training.self_play import move_workflow_exploration_categories


@cache
def _witness_bytes(seed, **kwargs):
    # Generate each test setup once; the report must get a fresh mutable game.
    return pickle.dumps(generate_near_term_win(seed, **kwargs), protocol=pickle.HIGHEST_PROTOCOL)


def _fresh_witness(seed, **kwargs):
    return pickle.loads(_witness_bytes(seed, **kwargs))


class SyntheticModel:
    """Test-only model with caller-selected scores; no checkpoint or optimizer."""

    def __init__(self):
        self.preferred = ()
        self.calls = 0

    def forward_q(self, observations):
        self.calls += 1
        assert torch.is_inference_mode_enabled()
        scores = torch.zeros((len(observations), ACTION_SPACE_SIZE))
        scores[:, self.preferred] = 2.0
        return scores


class MoveReadinessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.addClassCleanup(_witness_bytes.cache_clear)

    def setUp(self):
        self.enterContext(
            patch.object(check_move_readiness, "generate_near_term_win", side_effect=_fresh_witness)
        )

    def test_always_pick_up_is_not_ready_to_stop(self):
        model = SyntheticModel()

        def favor_pickups(game, model):
            legal = tuple(
                DEFAULT_ACTION_CODEC.encode(action) for action in game.get_legal_actions()
            )
            pickups, _ = move_workflow_exploration_categories(game, legal)
            model.preferred = [index for group in pickups for index in group]
            return ranked_action_values(game, model)

        with patch.object(check_move_readiness, "ranked_action_values", side_effect=favor_pickups):
            report = check_move_readiness.move_readiness_report(model)

        self.assertEqual(model.calls, 8)
        self.assertEqual(
            report["summary"],
            {
                "pickup": {"matching_top_choices": 4, "ties": 0, "decisions": 4},
                "placement": {"matching_top_choices": 0, "ties": 0, "decisions": 4},
            },
        )
        self.assertEqual(len({row["ending"] for row in report["decisions"]}), 3)
        for row in report["decisions"]:
            self.assertEqual(row["pickup_minus_placement_q"], 2.0)
            self.assertGreater(row["pickup_choices"], 0)
            self.assertGreater(row["placement_choices"], 0)

    def test_ties_are_reported_instead_of_counted_as_matches(self):
        model = SyntheticModel()
        report = check_move_readiness.move_readiness_report(model)
        self.assertEqual(model.calls, 8)
        for summary in report["summary"].values():
            self.assertEqual(summary, {"matching_top_choices": 0, "ties": 4, "decisions": 4})

    def test_checkpoint_mismatch_stops_before_model_load(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "fake-model.pth"
            file.write_bytes(b"synthetic checkpoint test")
            errors = io.StringIO()
            with patch("ai.ai_model.HansaNN") as model, redirect_stderr(errors):
                with self.assertRaises(SystemExit) as rejected:
                    check_move_readiness.main(
                        ["--trusted-model", str(file), "--expected-sha256", "0" * 64]
                    )
            model.assert_not_called()
            self.assertEqual(rejected.exception.code, 1)
            self.assertIn("does not match", errors.getvalue())
            self.assertEqual(file.read_bytes(), b"synthetic checkpoint test")
