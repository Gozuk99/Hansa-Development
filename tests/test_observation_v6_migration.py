from contextlib import redirect_stderr
import hashlib
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from ai.ai_model import HansaNN, MODEL_CHECKPOINT_FORMAT, MODEL_CHECKPOINT_VERSION
from ai.observation_schema import (
    LEGACY_OBSERVATION_SCHEMA_V5_FINGERPRINT,
    LEGACY_OBSERVATION_SIZE_V4,
    LEGACY_OBSERVATION_SIZE_V5,
    OBSERVATION_SIZE,
)
from game.action_schema import ACTION_SPACE_SIZE, action_schema_metadata
from tools.evaluate_model_lineage import ModelArtifact, _load_frozen_model
from tools.migrate_observation_v6 import main
from training.self_play import SelfPlayTrainer


class ObservationV6MigrationTests(unittest.TestCase):
    def test_cli_reports_truncated_checkpoint_without_creating_a_copy(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.pth"
            output = Path(directory) / "candidate.pth"
            errors = StringIO()
            with (
                patch("tools.migrate_observation_v6.torch.load", side_effect=EOFError),
                redirect_stderr(errors),
                self.assertRaises(SystemExit) as stopped,
            ):
                main([str(source), str(output)])
            self.assertEqual(stopped.exception.code, 1)
            self.assertIn(
                "Migration failed: The source checkpoint is empty or truncated.",
                errors.getvalue(),
            )
            self.assertFalse(output.exists())

    def test_cli_copies_model_without_replacing_a_file(self):
        model = HansaNN()
        state = {name: value.cpu() for name, value in model.state_dict().items()}
        state["layer1.weight"] = state["layer1.weight"][:, :LEGACY_OBSERVATION_SIZE_V5].clone()
        payload = {
            "model_checkpoint_format": MODEL_CHECKPOINT_FORMAT,
            "model_checkpoint_version": MODEL_CHECKPOINT_VERSION,
            "observation_schema_version": 5,
            "observation_schema_fingerprint": LEGACY_OBSERVATION_SCHEMA_V5_FINGERPRINT,
            "observation_size": LEGACY_OBSERVATION_SIZE_V5,
            "state_dict": state,
            **action_schema_metadata(),
        }
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.pth"
            output = Path(directory) / "candidate.pth"
            torch.save(payload, source)
            before = hashlib.sha256(source.read_bytes()).digest()
            self.assertEqual(main([str(source), str(output)]), 0)
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)
            with self.assertRaises(SystemExit):
                main([str(source), str(output)])
            with self.assertRaises(SystemExit):
                main([str(source), str(source)])

            candidate = HansaNN(model_file=output)
            self.assertFalse(candidate.migrated_observation_schema)
            legacy_runtime = _load_frozen_model(ModelArtifact("legacy", source, before.hex()))
            self.assertFalse(legacy_runtime.training)
            self.assertTrue(legacy_runtime.migrated_observation_schema)
            self.assertTrue(torch.equal(candidate.layer1.weight, legacy_runtime.layer1.weight))
            with torch.no_grad():
                device = candidate.layer1.weight.device
                old = torch.linspace(-1, 1, LEGACY_OBSERVATION_SIZE_V5, device=device).unsqueeze(0)
                new = torch.ones((1, OBSERVATION_SIZE), device=device)
                new[:, :LEGACY_OBSERVATION_SIZE_V5] = old
                hidden = F.relu(
                    F.linear(old, state["layer1.weight"].to(device), candidate.layer1.bias)
                )
                hidden = F.relu(candidate.shared_layer3(F.relu(candidate.layer2(hidden))))
                result = candidate(new)
                self.assertEqual(result.q_values.shape[-1], ACTION_SPACE_SIZE)
                torch.testing.assert_close(result.q_values, candidate.layer3(hidden))
                torch.testing.assert_close(result.policy_logits, candidate.policy_head(hidden))

            for name, bad_state in (
                (
                    "missing",
                    {key: value for key, value in state.items() if key != "policy_head.bias"},
                ),
                ("shape", {**state, "policy_head.bias": torch.zeros(1)}),
            ):
                with self.subTest(name=name):
                    malformed = Path(directory) / f"{name}.pth"
                    refused = Path(directory) / f"{name}-candidate.pth"
                    torch.save({**payload, "state_dict": bad_state}, malformed)
                    before = hashlib.sha256(malformed.read_bytes()).digest()
                    with self.assertRaises(SystemExit):
                        main([str(malformed), str(refused)])
                    self.assertFalse(refused.exists())
                    self.assertEqual(hashlib.sha256(malformed.read_bytes()).digest(), before)

    def test_cli_copies_genuine_trainer_checkpoint_without_training(self):
        trainer = SelfPlayTrainer()
        layer1 = trainer.model.layer1.weight
        moment = torch.ones_like(layer1)
        trainer.optimizer.state[layer1] = {
            "step": torch.tensor(9.0),
            "exp_avg": moment,
            "exp_avg_sq": moment * 2,
        }
        trainer.progress.completed_games = 987
        with TemporaryDirectory() as directory:
            root = Path(directory)
            current = root / "synthetic-current.pth"
            trainer.save_checkpoint(current, ())
            payload = torch.load(current, map_location="cpu", weights_only=True)
            payload.update(
                observation_schema_version=5,
                observation_schema_fingerprint=LEGACY_OBSERVATION_SCHEMA_V5_FINGERPRINT,
                observation_size=LEGACY_OBSERVATION_SIZE_V5,
            )
            old_input = payload["state_dict"]["layer1.weight"][
                :, :LEGACY_OBSERVATION_SIZE_V5
            ].clone()
            payload["state_dict"]["layer1.weight"] = old_input
            optimizer = payload["optimizer_state_dict"]
            input_id = optimizer["param_groups"][0]["params"][0]
            first = optimizer["state"][input_id]
            for key in ("exp_avg", "exp_avg_sq"):
                first[key] = first[key][:, :LEGACY_OBSERVATION_SIZE_V5].clone()
            source = root / "synthetic-v5.pth"
            output = root / "synthetic-v6.pth"
            torch.save(payload, source)
            before = hashlib.sha256(source.read_bytes()).digest()
            # Exercise automatic migration as well as the explicit copy tool.
            with (
                patch.dict(optimizer["param_groups"][0], {"amsgrad": True}),
                patch.dict(first, {"max_exp_avg_sq": first["exp_avg_sq"]}),
                patch("training.self_play.torch.load", return_value=payload),
            ):
                automatic = SelfPlayTrainer.from_checkpoint(source)
                migrated_adam = automatic.optimizer.state[automatic.model.layer1.weight]
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    self.assertTrue(
                        torch.equal(
                            migrated_adam[key].cpu()[:, :LEGACY_OBSERVATION_SIZE_V5],
                            first[key],
                        )
                    )
                    self.assertFalse(migrated_adam[key][:, LEGACY_OBSERVATION_SIZE_V5:].any())
                del automatic, migrated_adam
                for key, width in (
                    ("exp_avg", LEGACY_OBSERVATION_SIZE_V4),
                    ("exp_avg", LEGACY_OBSERVATION_SIZE_V5 - 1),
                    ("max_exp_avg_sq", LEGACY_OBSERVATION_SIZE_V4),
                ):
                    with (
                        self.subTest(moment=key, width=width),
                        patch.dict(first, {key: first[key][:, :width]}),
                        self.assertRaisesRegex(ValueError, f"Legacy input-layer Adam {key}"),
                    ):
                        SelfPlayTrainer.from_checkpoint(source)
            self.assertEqual(main([str(source), str(output)]), 0)
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)
            resumed = SelfPlayTrainer.from_checkpoint(output)
            self.assertEqual(resumed.progress.completed_games, 987)
            migrated_input = resumed.model.layer1.weight
            self.assertTrue(
                torch.equal(migrated_input.cpu()[:, :LEGACY_OBSERVATION_SIZE_V5], old_input)
            )
            self.assertFalse(migrated_input[:, LEGACY_OBSERVATION_SIZE_V5:].any())
            migrated_adam = resumed.optimizer.state[migrated_input]
            self.assertEqual(migrated_adam["step"].item(), 9)
            for key in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(
                    torch.equal(
                        migrated_adam[key].cpu()[:, :LEGACY_OBSERVATION_SIZE_V5], first[key]
                    )
                )
                self.assertFalse(migrated_adam[key][:, LEGACY_OBSERVATION_SIZE_V5:].any())
            for key in ("step", "exp_avg_sq"):
                with self.subTest(missing=key):
                    value = first.pop(key)
                    malformed = root / f"malformed-{key}.pth"
                    refused = root / f"refused-{key}.pth"
                    torch.save(payload, malformed)
                    first[key] = value
                    before = hashlib.sha256(malformed.read_bytes()).digest()
                    with self.assertRaises(SystemExit):
                        main([str(malformed), str(refused)])
                    self.assertFalse(refused.exists())
                    self.assertEqual(hashlib.sha256(malformed.read_bytes()).digest(), before)


if __name__ == "__main__":
    unittest.main()
