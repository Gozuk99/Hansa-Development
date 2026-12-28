"""Expanded owners preserve migrated predictions and isolate trial data."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from ai.ai_model import HansaNN
from ai.observation_encoder import ObservationEncoder
from ai.post_symmetry import CANONICAL_POSTS, NATIVE_POSTS
from ai.owner_input import (
    EXPANDED,
    SCALAR,
    EXPANDED_WIDTH,
    OWNER_COLUMNS,
    ORDINARY_COLUMNS,
    validate,
)
from game.game_config import GameConfiguration, human_players
from game.action_codec import DEFAULT_ACTION_CODEC
from game.structured_actions import IncomeInteraction
from training.near_term_win import generate_near_term_win
from experiments import search_teacher, human_teacher
from tools.audit_played_archive import verified_archive_examples
from training.curriculum import _validate_backup_artifacts, verify_completed_backup
from training.owner_input_trial import prepare_trial, paths
from training.self_play import SelfPlayTrainer
from tools import run_curriculum_training as cli
from tools.check_schema_compat import check_model
from tools.evaluate_model_lineage import _load_model


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class OwnerInputTrialTests(unittest.TestCase):
    def test_all_nine_maps_and_seats_preserve_native_predictions(self):
        source = HansaNN()
        observations = []
        masks = []
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                game = GameConfiguration(
                    map_num=map_num,
                    player_count=player_count,
                    player_controls=human_players(player_count),
                    seed=321,
                ).create_game()
                for player in range(player_count):
                    observations.append(ObservationEncoder().get_game_state(game, player).float())
                masks.append(ObservationEncoder().build(game).legal_action_mask)
        obs = torch.stack(observations)
        aligned, _ = source._aligned_observation(obs)
        owner_values = aligned[:, OWNER_COLUMNS]
        self.assertTrue(
            (
                (owner_values >= 0) & (owner_values <= 5) & (owner_values == owner_values.round())
            ).all()
        )
        with torch.no_grad():
            expected = source(obs)
        source.expand_owner_input()
        self.assertEqual(source.layer1.in_features, 9831)
        self.assertEqual(EXPANDED_WIDTH, 9831)
        self.assertFalse({2, 3}.intersection(ORDINARY_COLUMNS))
        self.assertEqual(set(ORDINARY_COLUMNS) | set(OWNER_COLUMNS), set(range(4869)) - {2, 3})
        with torch.no_grad():
            actual = source(obs)
        torch.testing.assert_close(actual.q_values, expected.q_values, atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(
            actual.policy_logits, expected.policy_logits, atol=2e-5, rtol=2e-4
        )
        torch.testing.assert_close(source.forward_q(obs), expected.q_values, atol=2e-5, rtol=2e-4)

    def test_optimizer_and_model_roundtrip(self):
        trainer = SelfPlayTrainer()
        for p in (
            trainer.model.layer1.weight,
            trainer.model.layer1.bias,
            trainer.model.layer3.bias,
        ):
            trainer.optimizer.state[p] = {
                "step": torch.tensor(10000.0),
                "exp_avg": torch.full_like(p, 0.01),
                "exp_avg_sq": torch.full_like(p, 0.03),
            }
        trainer.expand_owner_input()
        weight, bias = trainer.model.layer1.weight, trainer.model.layer1.bias
        self.assertNotIn(weight, trainer.optimizer.state)
        self.assertEqual(trainer.optimizer.state[bias]["step"].item(), 10000)
        self.assertTrue(
            torch.equal(trainer.optimizer.state[bias]["exp_avg"], torch.full_like(bias, 0.01))
        )
        self.assertEqual(trainer.optimizer.state[trainer.model.layer3.bias]["step"].item(), 10000)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pth"
            playable = Path(directory) / "playable.pth"
            trainer.save_checkpoint(checkpoint, ())
            trainer.model.save_model(playable)
            _validate_backup_artifacts(checkpoint, playable, compare_playable=True)
            restored = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertIs(
                restored.optimizer.param_groups[0]["params"][0], restored.model.layer1.weight
            )
            self.assertNotIn(restored.model.layer1.weight, restored.optimizer.state)
            self.assertEqual(restored.model.owner_input_version, EXPANDED)
            self.assertEqual(check_model(playable), 0)
            with playable.open("rb") as stream:
                model = _load_model(stream)
            self.assertEqual(model.owner_input_version, EXPANDED)
            self.assertTrue(torch.equal(model.layer1.weight, trainer.model.layer1.weight))
            payload = torch.load(playable, weights_only=True)
            payload["owner_input_fingerprint"] = "bad"
            torch.save(payload, playable)
            self.assertEqual(check_model(playable), 3)
            del payload["owner_input_fingerprint"]
            with self.assertRaises(ValueError):
                validate(payload)
            checkpoint_payload = torch.load(checkpoint, weights_only=True)
            layer_id = checkpoint_payload["optimizer_state_dict"]["param_groups"][0]["params"][0]
            checkpoint_payload["optimizer_state_dict"]["state"][layer_id] = {
                "step": torch.tensor(5.0),
                "exp_avg": torch.zeros(2048, 4869),
                "exp_avg_sq": torch.zeros(2048, 4869),
            }
            torch.save(checkpoint_payload, checkpoint)
            with self.assertRaisesRegex(ValueError, "incompatible Adam"):
                SelfPlayTrainer.from_checkpoint(checkpoint)
            del checkpoint_payload
            HansaNN().save_model(playable)
            with self.assertRaisesRegex(ValueError, "mismatched owner input"):
                _validate_backup_artifacts(checkpoint, playable)

    def test_atomic_seed_and_resume_do_not_modify_verified_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            canonical = root / "backups" / "batch_0002"
            canonical.mkdir(parents=True)
            trainer = SelfPlayTrainer()
            bias = trainer.model.layer3.bias
            trainer.optimizer.state[bias] = {
                "step": torch.tensor(10000.0),
                "exp_avg": torch.full_like(bias, 0.02),
                "exp_avg_sq": torch.full_like(bias, 0.04),
            }
            (canonical / "results.csv").write_text("game#,batch#\n100,2\n", encoding="utf-8")
            state = {
                "batch_complete": True,
                "batch_number": 2,
                "configuration_signature": "fixture",
                "results_sha256": digest(canonical / "results.csv"),
            }
            trainer.save_checkpoint(
                canonical / "training_checkpoint.pth", (), curriculum_state=state
            )
            trainer.model.save_model(canonical / "hansa_nn_model.pth")
            receipt = {
                "backup_kind": "completed_batch",
                "batch_number": 2,
                "configuration_signature": "fixture",
                "results_sha256": state["results_sha256"],
                "training_checkpoint_sha256": digest(canonical / "training_checkpoint.pth"),
                "model_sha256": digest(canonical / "hansa_nn_model.pth"),
            }
            (canonical / "metadata.json").write_text(json.dumps(receipt), encoding="utf-8")
            del trainer
            before = {p.name: digest(p) for p in canonical.iterdir()}
            trial = root / "expanded_owner_input"
            self.assertEqual(prepare_trial(trial, root / "backups"), paths(trial)[0])
            checkpoint, model, results = paths(trial)
            self.assertEqual(digest(results), receipt["results_sha256"])
            self.assertEqual(HansaNN(model).owner_input_version, EXPANDED)
            self.assertEqual(prepare_trial(trial, root / "backups"), checkpoint)
            self.assertEqual(before, {p.name: digest(p) for p in canonical.iterdir()})
            self.assertEqual(verify_completed_backup(canonical), receipt)

            # The second experiment must branch from a completed *expanded*
            # backup, preserving its exact weights and Adam moments.
            expanded_backup = trial / "training_checkpoint.pth.run" / "backups" / "batch_0002"
            expanded_backup.mkdir(parents=True)
            for source_file, name in zip(
                (checkpoint, model, results),
                ("training_checkpoint.pth", "hansa_nn_model.pth", "results.csv"),
                strict=True,
            ):
                shutil.copy2(source_file, expanded_backup / name)
            expanded_receipt = {
                **receipt,
                "training_checkpoint_sha256": digest(expanded_backup / "training_checkpoint.pth"),
                "model_sha256": digest(expanded_backup / "hansa_nn_model.pth"),
                "results_sha256": digest(expanded_backup / "results.csv"),
            }
            (expanded_backup / "metadata.json").write_text(json.dumps(expanded_receipt))
            expanded_before = {p.name: digest(p) for p in expanded_backup.iterdir()}
            symmetry_root = root / "expanded_owner_post_symmetry"
            with self.assertRaisesRegex(ValueError, "expected aligned"):
                prepare_trial(symmetry_root, root / "backups", canonical_posts=True)
            self.assertEqual(
                prepare_trial(symmetry_root, expanded_backup.parent, canonical_posts=True),
                paths(symmetry_root)[0],
            )
            sym_checkpoint, sym_model, sym_csv = paths(symmetry_root)
            actual = SelfPlayTrainer.from_checkpoint(sym_checkpoint)
            expected = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertEqual(actual.model.post_symmetry_version, CANONICAL_POSTS)
            self.assertEqual(expected.model.post_symmetry_version, NATIVE_POSTS)
            for name, weight in expected.model.state_dict().items():
                self.assertTrue(torch.equal(actual.model.state_dict()[name], weight))
            actual_adam = actual.optimizer.state_dict()
            expected_adam = expected.optimizer.state_dict()
            for parameter_id, fields in expected_adam["state"].items():
                for key, value in fields.items():
                    self.assertTrue(torch.equal(actual_adam["state"][parameter_id][key], value))
            self.assertEqual(digest(sym_csv), digest(results))
            self.assertEqual(HansaNN(sym_model).post_symmetry_version, CANONICAL_POSTS)
            self.assertEqual(
                expanded_before, {p.name: digest(p) for p in expanded_backup.iterdir()}
            )
            self.assertEqual(before, {p.name: digest(p) for p in canonical.iterdir()})
            self.assertEqual(
                prepare_trial(symmetry_root, expanded_backup.parent, canonical_posts=True),
                sym_checkpoint,
            )
            with self.assertRaisesRegex(ValueError, "origin receipt"):
                prepare_trial(symmetry_root, expanded_backup.parent)
            results.unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                prepare_trial(trial, root / "backups")

    def test_real_search_and_human_teachers_update_expanded_model(self):
        trainer = SelfPlayTrainer()
        trainer.expand_owner_input()
        model = trainer.model
        runner = SimpleNamespace(
            trainer=trainer,
            config=SimpleNamespace(seed=124),
            batch_number=2,
            stop_after_evaluation_callback=None,
            _report=lambda _: None,
            evaluation_suite_directory=Path("training_data/generated/evaluation"),
        )
        witness = generate_near_term_win(124)
        board = witness.game
        for action in witness.action_indices[:-1]:
            board.apply_ai_action(action)
        claim = witness.action_indices[-1]
        baseline = DEFAULT_ACTION_CODEC.encode(
            next(
                action
                for action in board.get_legal_actions()
                if isinstance(action, IncomeInteraction)
            )
        )
        with torch.no_grad():
            model.layer3.weight.zero_()
            model.layer3.bias.zero_()
            model.layer3.bias[baseline] = 100
            model.layer3.bias[claim] = 90
        with patch.object(search_teacher, "generated_position", return_value=board):
            receipt = search_teacher.teach_batch(runner, 1)
        self.assertTrue(receipt["updated"], receipt)
        self.assertEqual(receipt["q_margin_improved"], 1)
        self.assertIs(trainer.optimizer.param_groups[0]["params"][0], model.layer1.weight)
        fixture = Path(__file__).resolve().parent / "fixtures/htn-draft-v1-33e0997"
        (archive,) = (fixture / "played_games/map2/3p").glob("*.htn")
        original = digest(archive)
        (examples,) = verified_archive_examples(
            [archive],
            root=fixture,
            eligible_actions=lambda game, legal: human_teacher.eligible_actions(
                game,
                legal,
                full_income_square_green_city=trainer.config.full_income_square_green_city,
            ),
        ).values()
        example = examples[0]
        better = example.legal_groups[example.selected_group]
        baseline = next(
            group for i, group in enumerate(example.legal_groups) if i != example.selected_group
        )
        with torch.no_grad():
            model.layer3.weight.zero_()
            model.layer3.bias.zero_()
            model.layer3.bias[list(baseline)] = 100
            model.layer3.bias[list(better)] = 90
        with patch.object(
            human_teacher, "sample_decisions", side_effect=lambda examples, rng: [examples[0]]
        ):
            receipt = human_teacher.teach_batch(runner, root=fixture)
        self.assertTrue(receipt["updated"], receipt)
        self.assertEqual(receipt["q_margin_improved"], 1)
        self.assertEqual(digest(archive), original)

    def test_tou_wait_precedes_expensive_owner_bootstrap(self):
        events = []
        schedule = Mock()
        schedule.prepare.side_effect = lambda: events.append("wait")

        def bootstrap(*args, **kwargs):
            events.append("bootstrap")
            raise ValueError("test stop")

        with (
            patch.object(cli, "training_schedule", return_value=schedule),
            patch.object(cli, "prepare_trial", side_effect=bootstrap),
            self.assertRaisesRegex(SystemExit, "test stop"),
        ):
            cli.main(["--expanded-owner-input", "--upgrade-demonstration", "--iterations", "10"])
        self.assertEqual(events, ["wait", "bootstrap"])

    def test_cli_rejects_custom_and_conflicting_trial_paths_before_writes(self):
        with patch.object(cli, "prepare_trial") as prepare:
            for args in (
                ["--expanded-owner-input"],
                ["--expanded-owner-input", "--mixed-positions", "demo.json"],
                ["--expanded-owner-input", "--upgrade-demonstration", "--iterations", "3"],
                ["--expanded-owner-input", "--upgrade-demonstration", "--checkpoint", "custom.pth"],
            ):
                with self.assertRaises(SystemExit):
                    cli.main(args)
            prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
