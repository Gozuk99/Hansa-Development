from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from game.action_schema import ACTION_SPACE_SIZE
from game.game_runner import replay_game, select_progress_action
from tools import compare_map2_opening as benchmark


class TinySyntheticModel(torch.nn.Module):
    """Synthetic bias vector, with no training or downloaded weights."""

    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.zeros(ACTION_SPACE_SIZE))

    def load_model(self, data):
        self.load_state_dict(torch.load(data, weights_only=True))

    def forward_q(self, observation):
        if self.training or not torch.is_inference_mode_enabled() or self.scores.requires_grad:
            raise AssertionError("Benchmark did not freeze inference")
        return self.scores.unsqueeze(0)


def synthetic_weights():
    data = BytesIO()
    torch.save(TinySyntheticModel().state_dict(), data)
    return data.getvalue()


class CompareMap2OpeningTests(unittest.TestCase):
    def cli(self, digest, *flags):
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
            benchmark.main(
                [
                    "--model",
                    "synthetic.pth",
                    "--model-sha256",
                    digest,
                    "--seed",
                    "124",
                    "--placement-action",
                    "0",
                    *flags,
                ]
            )
        return json.loads(output.getvalue())

    def test_cli_uses_exact_synthetic_weights_and_repeats_frozen_hard(self):
        data = synthetic_weights()
        digest = sha256(data).hexdigest()
        with (
            patch.object(Path, "read_bytes", return_value=data),
            patch("ai.ai_model.HansaNN", TinySyntheticModel),
        ):
            first = self.cli(digest, "--max-actions", "6")
            second = self.cli(digest, "--max-actions", "6")
        self.assertEqual(first, second)
        self.assertEqual(first["model_sha256"], digest)
        self.assertEqual((first["map"], first["players"], first["seat"]), (2, 4, 1))
        self.assertEqual((first["planned_pairs"], first["complete_pairs"]), (1, 0))
        pair = first["pairs"][0]
        self.assertEqual(pair["income"]["supply_before"], [5, 1])
        self.assertEqual(pair["income"]["supply_after"], [8, 1])
        self.assertEqual(pair["placement"]["supply_before"], [5, 1])
        self.assertEqual(pair["placement"]["supply_after"], [4, 1])
        self.assertEqual(pair["income"]["interactions"], 6)
        self.assertIsNone(pair["income"]["scores"])
        self.assertIsNone(first["mean_income_minus_placement_win_credit"])

    def test_mismatched_checkpoint_stops_before_model_construction(self):
        with (
            patch.object(Path, "read_bytes", return_value=b"synthetic"),
            patch("ai.ai_model.HansaNN") as model,
        ):
            with self.assertRaises(SystemExit) as failure:
                self.cli("0" * 64)
        self.assertEqual(failure.exception.code, 2)
        model.assert_not_called()

    def test_actual_completed_games_use_engine_winners_and_matched_policy_rng(self):
        traces = {"income": [benchmark.INCOME], "placement": [0]}
        first_draws = {"income": {}, "placement": {}}

        # The injected fixed rule policy finishes quickly; the synthetic frozen
        # weights test above independently exercises the actual Hard chooser.
        def track(branch):
            def policy(game, legal, rng):
                if game.active_player not in first_draws[branch]:
                    first_draws[branch][game.active_player] = rng.getstate()
                action = select_progress_action(game, legal, rng)
                traces[branch].append(action)
                return action

            return policy

        play = benchmark.play_branch

        def tracked_branch(seed, forced_action, _policy, max_actions):
            name = "income" if forced_action == benchmark.INCOME else "placement"
            return play(seed, forced_action, track(name), max_actions)

        with (
            patch.object(benchmark, "load_frozen_policy", return_value=select_progress_action),
            patch.object(benchmark, "play_branch", side_effect=tracked_branch),
        ):
            report = self.cli("a" * 64)
        self.assertEqual((report["planned_pairs"], report["complete_pairs"]), (1, 1))
        self.assertEqual(first_draws["income"], first_draws["placement"])
        for name, trace in traces.items():
            result = report["pairs"][0][name]
            replay = replay_game(trace, map_num=2, num_players=4, seed=124)
            self.assertTrue(replay.game_end)
            self.assertEqual(
                result["winner_seats"], [winner.order for winner in replay.end_the_game()]
            )
            self.assertEqual(result["scores"], [player.final_score for player in replay.players])

    def test_invalid_placement_cannot_be_used_as_second_income(self):
        data = synthetic_weights()
        with (
            patch.object(Path, "read_bytes", return_value=data),
            patch("ai.ai_model.HansaNN", TinySyntheticModel),
        ):
            with self.assertRaises(SystemExit) as failure:
                self.cli(sha256(data).hexdigest(), "--placement-action", str(benchmark.INCOME))
        self.assertEqual(failure.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
