"""Opt-in hidden widths retain learned narrow predictions and optimizer states."""

from unittest.mock import patch
import unittest
import tempfile
from pathlib import Path

import torch

from ai.ai_model import HansaNN
from ai.hidden_width import NARROW, WIDE, metadata, validate
from ai.owner_input import EXPANDED
from ai.observation_encoder import ObservationEncoder
from game.game_runner import create_headless_game
from game.action_groups import group_mean_scores, unmasked_action_groups, rank_group_positions
from training.self_play import SelfPlayTrainer
from training.owner_input_trial import prepare_trial
from tools.run_curriculum_training import main, _wide_remaining_batches
from tools.chart_training_results import _representation


class WideOwnerTrialTests(unittest.TestCase):
    def test_migration_preserves_two_heads_and_warm_adam_and_new_columns_learn(self):
        torch.set_num_threads(1)
        trainer = SelfPlayTrainer(model=HansaNN(owner_input_version=EXPANDED))
        model = trainer.model
        game = create_headless_game(1, 3, seed=124)
        observation = ObservationEncoder().build(game)
        x = observation.features.float().unsqueeze(0)
        legal = tuple(i for i, value in enumerate(observation.legal_action_mask) if value)
        groups = unmasked_action_groups(game, legal)
        original = model(x)
        old_bias = model.layer1.bias
        old_weight = model.layer3.weight
        for p in (old_bias, old_weight):
            trainer.optimizer.state[p] = {
                "step": torch.tensor(128.0),
                "exp_avg": torch.full_like(p, 0.05),
                "exp_avg_sq": torch.full_like(p, 0.01),
            }
        old = {name: p for name, p in model.named_parameters()}
        reference_rng = torch.random.get_rng_state()
        trainer.widen_hidden()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), reference_rng))
        self.assertEqual(model.hidden_width_version, WIDE)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 86_366_208)
        for name, p in model.named_parameters():
            src = old[name]
            sl = tuple(slice(0, n) for n in src.shape)
            self.assertTrue(torch.equal(src, p[sl]), name)
        for p, src in ((model.layer1.bias, old_bias), (model.layer3.weight, old_weight)):
            sl = tuple(slice(0, n) for n in src.shape)
            state = trainer.optimizer.state[p]
            self.assertEqual(float(state["step"]), 128)
            self.assertTrue(torch.equal(state["exp_avg"][sl], torch.full_like(src, 0.05)))
            self.assertEqual(int(torch.count_nonzero(state["exp_avg"])), src.numel())
            self.assertEqual(int(torch.count_nonzero(state["exp_avg_sq"])), src.numel())
        actual = model(x)
        torch.testing.assert_close(original.q_values, actual.q_values, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            original.policy_logits, actual.policy_logits, atol=1e-5, rtol=1e-5
        )
        self.assertEqual(
            rank_group_positions(group_mean_scores(original.q_values[0].tolist(), groups), 1),
            rank_group_positions(group_mean_scores(actual.q_values[0].tolist(), groups), 1),
        )
        # No optimizer step: demonstrate that isolated new head columns can learn.
        actual.q_values.square().mean().backward()
        self.assertGreater(torch.count_nonzero(model.layer3.weight.grad[:, 1024:]), 0)
        self.assertEqual(
            validate(
                {"state_dict": model.state_dict(), "owner_input_version": 2, **metadata(WIDE)}
            ),
            WIDE,
        )
        with self.assertRaisesRegex(ValueError, "native posts"):
            model.enable_post_symmetry()

    def test_metadata_rejects_partial_wrong_or_incompatible_width(self):
        self.assertEqual(metadata(NARROW), {})
        self.assertEqual(validate({}), NARROW)
        for bad in (
            {"hidden_width_version": 1},
            {"hidden_widths": [6144, 3072, 1536]},
            {"owner_input_version": 1, **metadata(WIDE)},
            {"owner_input_version": 2, "post_symmetry_version": 1, **metadata(WIDE)},
            {"owner_input_version": 2, "state_dict": {}, **metadata(WIDE)},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(bad)

    def test_wide_cli_requires_explicit_source_and_native_post_trial(self):
        common = ["--upgrade-demonstration", "--iterations", "10"]
        with patch("tools.run_curriculum_training.prepare_trial") as prepare:
            for args in (
                ["--wide-owner-input"],
                ["--wide-owner-input", "--expanded-owner-input"],
                ["--wide-source-batch", "1", "--expanded-owner-input"],
                [
                    "--wide-owner-input",
                    "--expanded-owner-input",
                    "--wide-source-batch",
                    "1",
                    "--canonical-posts",
                ],
                [
                    "--wide-owner-input",
                    "--expanded-owner-input",
                    "--wide-source-batch",
                    "1",
                    "--checkpoint",
                    "custom.pth",
                ],
            ):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    main(common + args)
            prepare.assert_not_called()

    def test_source_pin_rejects_different_checkpoint_before_publishing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            backup = root / "backups/batch_1005"
            backup.mkdir(parents=True)
            with patch(
                "training.owner_input_trial.verify_completed_backup",
                return_value={"training_checkpoint_sha256": "a" * 64},
            ):
                with self.assertRaisesRegex(ValueError, "pinned source checkpoint"):
                    prepare_trial(
                        root / "wide",
                        backup.parent,
                        wide=True,
                        source_batch=1005,
                        source_sha256="b" * 64,
                    )
                self.assertFalse((root / "wide").exists())
            with self.assertRaisesRegex(ValueError, "Invalid pinned"):
                prepare_trial(
                    root / "wide",
                    backup.parent,
                    wide=True,
                    source_batch=1005,
                    source_sha256="invalid",
                )
            self.assertFalse((root / "wide").exists())

    def test_lifetime_cap_counts_interrupted_batch_numbers_and_keeps_history_separate(self):
        self.assertEqual(_wide_remaining_batches(1005, 1005, 99), 5)
        self.assertEqual(_wide_remaining_batches(1007, 1005, 5), 3)
        self.assertEqual(_wide_remaining_batches(1009, 1005, 5), 1)
        with self.assertRaisesRegex(SystemExit, "five-batch"):
            _wide_remaining_batches(1010, 1005, 5)
        with self.assertRaisesRegex(SystemExit, "inconsistent"):
            _wide_remaining_batches(1004, 1005, 5)
        row = {"model_layout_version": 2, "owner_input_version": 2}
        self.assertEqual(_representation(row), _representation(dict(row, hidden_width_version=0)))
        self.assertNotEqual(
            _representation(row), _representation(dict(row, hidden_width_version=1))
        )


if __name__ == "__main__":
    unittest.main()
