import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from training.legacy_partial_recovery import validate_legacy_upgrade_partial
from training.curriculum import _file_sha256
from training.upgrade_demonstration_curriculum import DEMONSTRATION_PROFILE


@contextmanager
def recovery(tmp_path):
    root = tmp_path / "states"
    batch = root / "batch_60_old"
    batch.mkdir(parents=True)
    paths = [
        batch / "upgrade-demo-0.hansa",
        batch / "early" / "map_2" / "5_players" / "state-1.hansa",
        batch / "near_score" / "map_3" / "4_players" / "state-2.hansa",
    ]
    for i, path in enumerate(paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(i))
    backups = tmp_path / "backups"
    anchor = backups / "batch_0059"
    anchor.mkdir(parents=True)
    checkpoint = tmp_path / "training_checkpoint.pth"
    model = tmp_path / "hansa_nn_model.pth"
    csv = tmp_path / "results.csv"
    checkpoint.write_bytes(b"trusted checkpoint")
    model.write_bytes(b"matching playable")
    policy = {"curriculum_seed": 42}
    base = {
        "configuration_version": 4,
        "configuration_signature": "signature",
        "batch_complete": True,
        "batch_number": 59,
        "stage_index": 0,
        "training_generation_number": 500,
        "game_number": 554,
        "upgrade_demonstration_origin_generation": 0,
        "upgrade_demonstration_profile": DEMONSTRATION_PROFILE,
        "upgrade_demonstration_holdout_id": "holdout",
        "upgrade_demonstration_policy": policy,
    }
    saved = {
        **base,
        "batch_complete": False,
        "batch_number": 60,
        "training_generation_number": 503,
        "game_number": 557,
    }
    metadata = {
        "batch_number": 59,
        "completed_training_games": 500,
        "training_checkpoint_sha256": "anchor",
        "results_sha256": "results",
    }
    anchor_data = {
        "curriculum_state": base,
        "training_progress": {"completed_games": 500, "training_updates": 490},
    }
    trainer = SimpleNamespace(
        curriculum_state=saved,
        source_state_sha256={str(p): _file_sha256(p) for p in paths},
        model=SimpleNamespace(state_dict=lambda: {"x": torch.tensor([1.0])}),
        optimizer=SimpleNamespace(state_dict=lambda: {"x": torch.tensor([2.0])}),
        progress=SimpleNamespace(completed_games=503, training_updates=493),
    )
    kwargs = dict(
        checkpoint_path=checkpoint,
        playable_model_path=model,
        csv_path=csv,
        backup_directory=backups,
        temporary_directory=root,
        expected_holdout="holdout",
        expected_policy=policy,
    )
    with (
        patch("training.legacy_partial_recovery.verify_completed_backup", return_value=metadata),
        patch("training.legacy_partial_recovery.torch.load", return_value=anchor_data),
        patch("training.legacy_partial_recovery._validate_backup_artifacts", return_value=saved),
    ):
        yield (
            trainer,
            kwargs,
            lambda: validate_legacy_upgrade_partial(
                trainer, SimpleNamespace(training_games_per_batch=500), **kwargs
            ),
        )


class LegacyPartialRecoveryTests(unittest.TestCase):
    def test_validates_legacy_weights_without_fabricating_completed_batch(self):
        with tempfile.TemporaryDirectory() as directory, recovery(Path(directory)) as fixture:
            trainer, kwargs, validate = fixture
            result = validate()
            self.assertEqual(result["retained_training_games"], 3)
            self.assertEqual(result["absolute_generation_cursor"], 503)
            self.assertEqual(result["schedule_origin_generation"], 0)
            self.assertTrue(result["new_report_only"])
            self.assertEqual(result["verified_anchor_batch_number"], 59)
            self.assertFalse(trainer.curriculum_state["batch_complete"])
            self.assertFalse(kwargs["csv_path"].exists())
            self.assertNotIn("results_sha256", trainer.curriculum_state)

    def test_existing_unbound_csv_is_never_silently_accepted(self):
        with tempfile.TemporaryDirectory() as directory, recovery(Path(directory)) as fixture:
            _, kwargs, validate = fixture
            kwargs["csv_path"].write_text("old report")
            with self.assertRaisesRegex(ValueError, "Archive"):
                validate()
            self.assertEqual(kwargs["csv_path"].read_text(), "old report")

    def test_mismatched_legacy_state_is_rejected(self):
        for key, value in (
            ("batch_number", 61),
            ("game_number", 559),
            ("training_generation_number", 1001),
            ("upgrade_demonstration_holdout_id", "wrong"),
            ("results_sha256", "unverified"),
            ("upgrade_demonstration_partial_version", 1),
        ):
            with (
                self.subTest(key=key),
                tempfile.TemporaryDirectory() as directory,
                recovery(Path(directory)) as fixture,
            ):
                trainer, _, validate = fixture
                trainer.curriculum_state[key] = value
                with self.assertRaises(ValueError):
                    validate()

    def test_changed_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, recovery(Path(directory)) as fixture:
            trainer, _, validate = fixture
            Path(next(iter(trainer.source_state_sha256))).write_text("changed")
            with self.assertRaisesRegex(ValueError, "integrity"):
                validate()

    def test_missing_nested_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, recovery(Path(directory)) as fixture:
            trainer, _, validate = fixture
            Path(list(trainer.source_state_sha256)[1]).unlink()
            with self.assertRaisesRegex(ValueError, "missing file"):
                validate()

    def test_outside_root_and_wrong_batch_are_rejected(self):
        for relative in ("outside/batch_60_old/state.hansa", "states/batch_61_old/state.hansa"):
            with (
                self.subTest(relative=relative),
                tempfile.TemporaryDirectory() as directory,
                recovery(Path(directory)) as fixture,
            ):
                trainer, _, validate = fixture
                old = next(iter(trainer.source_state_sha256))
                digest = trainer.source_state_sha256.pop(old)
                new = Path(directory) / relative
                new.parent.mkdir(parents=True)
                new.write_bytes(Path(old).read_bytes())
                trainer.source_state_sha256[str(new)] = digest
                with self.assertRaisesRegex(ValueError, "unexpected path"):
                    validate()

    def test_different_directories_for_same_batch_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory, recovery(Path(directory)) as fixture:
            trainer, kwargs, validate = fixture
            old = next(iter(trainer.source_state_sha256))
            digest = trainer.source_state_sha256.pop(old)
            new = kwargs["temporary_directory"] / "batch_60_other" / "state.hansa"
            new.parent.mkdir()
            new.write_bytes(Path(old).read_bytes())
            trainer.source_state_sha256[str(new)] = digest
            with self.assertRaisesRegex(ValueError, "more than one"):
                validate()

    def test_nonfinite_training_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, recovery(Path(directory)) as fixture:
            trainer, _, validate = fixture
            trainer.optimizer.state_dict = lambda: {"x": torch.tensor([float("nan")])}
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                validate()
