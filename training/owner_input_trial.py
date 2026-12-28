"""Atomic, isolated opt-in trial of the categorical owner input model."""

from pathlib import Path
import json
import shutil
import tempfile

import torch

from ai.owner_input import EXPANDED, SCALAR, validate as validate_owner_input
from ai.slot_alignment import MODEL_LAYOUT_VERSION, model_layout_version
from training.curriculum import verify_completed_backup
from training.isolated_outputs import is_linked, require_isolated_outputs
from training.self_play import SelfPlayTrainer

TRIAL_NAME = "expanded_owner_input"
CHECKPOINT = "training_checkpoint.pth"
PLAYABLE = "hansa_nn_model.pth"
RESULTS = "results.csv"
RECEIPT = "trial_origin.json"


def paths(root):
    checkpoint = root / CHECKPOINT
    run = root / (CHECKPOINT + ".run")
    return checkpoint, run / PLAYABLE, run / RESULTS


def _unlinked(path):
    return not any(is_linked(part) for part in (path, *path.parents)) and (
        not path.is_file() or path.stat().st_nlink == 1
    )


def _latest_completed(backup_root):
    if not backup_root.is_dir() or not _unlinked(backup_root):
        raise ValueError("No unlinked canonical completed backup directory found")
    candidates = sorted(
        (path for path in backup_root.glob("batch_*") if path.is_dir() and path.name[6:].isdigit()),
        key=lambda path: int(path.name[6:]),
        reverse=True,
    )
    if not candidates:
        raise ValueError("No canonical completed batch exists")
    # Do not silently revert to an older model if the newest backup is invalid.
    backup = candidates[0]
    for name in (CHECKPOINT, PLAYABLE, RESULTS, "metadata.json"):
        if not _unlinked(backup / name):
            raise ValueError("Canonical backup contains linked artifacts")
    return backup, verify_completed_backup(backup)


def prepare_trial(root, backup_root, *, protected_roots=()):
    root = Path(root).absolute()
    backup_root = Path(backup_root).absolute()
    checkpoint, playable, results = paths(root)
    require_isolated_outputs(
        (root, checkpoint, playable, results, root / RECEIPT),
        backup_root=backup_root,
        read_only_roots=protected_roots,
    )
    if root.exists():
        # No partial bootstrap, missing CSV, or silent fresh start.
        if not all(file.is_file() for file in (checkpoint, playable, results, root / RECEIPT)):
            raise ValueError("Expanded owner trial is incomplete; restore its own verified backup")
        receipt = json.loads((root / RECEIPT).read_text(encoding="utf-8"))
        if (
            not isinstance(receipt, dict)
            or receipt.get("owner_input_version") != EXPANDED
            or type(receipt.get("source_batch")) is not int
            or any(
                not isinstance(receipt.get(key), str)
                or len(receipt[key]) != 64
                or any(char not in "0123456789abcdef" for char in receipt[key])
                for key in (
                    "source_checkpoint_sha256",
                    "source_model_sha256",
                    "source_results_sha256",
                )
            )
        ):
            raise ValueError("Expanded owner trial origin receipt is invalid")
        return checkpoint

    backup, original = _latest_completed(backup_root)
    root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".expanded-owner-", dir=root.parent))
    try:
        temp_checkpoint, temp_model, temp_csv = paths(temporary)
        # Verify an actual immutable copy before altering it, not a possibly changing source.
        source = temporary / "source"
        source.mkdir()
        for name in (CHECKPOINT, PLAYABLE, RESULTS, "metadata.json"):
            shutil.copy2(backup / name, source / name)
        if verify_completed_backup(source) != original:
            raise ValueError("Canonical backup changed while creating the trial")
        payload = torch.load(source / CHECKPOINT, map_location="cpu", weights_only=True)
        if (
            model_layout_version(payload) != MODEL_LAYOUT_VERSION
            or validate_owner_input(payload) != SCALAR
        ):
            raise ValueError("Canonical source must already use aligned scalar model inputs")
        del payload
        trainer = SelfPlayTrainer.from_checkpoint(source / CHECKPOINT)
        if (
            trainer.model.owner_input_version != SCALAR
            or trainer.model.model_layout_version != MODEL_LAYOUT_VERSION
            or not (trainer.curriculum_state or {}).get("batch_complete")
        ):
            raise ValueError("Expanded owner trial requires a completed aligned scalar model")
        trainer.expand_owner_input()
        trainer.save_checkpoint(temp_checkpoint, ())
        trainer.model.save_model(temp_model)
        shutil.copy2(source / RESULTS, temp_csv)
        shutil.rmtree(source)
        receipt = {
            "owner_input_version": EXPANDED,
            "source_batch": original["batch_number"],
            "source_checkpoint_sha256": original["training_checkpoint_sha256"],
            "source_model_sha256": original["model_sha256"],
            "source_results_sha256": original["results_sha256"],
            "optimizer_migration": "reset layer1.weight Adam only; retain other parameters",
        }
        (temporary / RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        # Publish the whole trial only after all three outputs have been successfully prepared.
        if root.exists():
            raise ValueError("Expanded owner trial appeared concurrently; refusing to overwrite")
        temporary.rename(root)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(
        f"Expanded owner experiment seeded from verified canonical batch {receipt['source_batch']}. "
        "Only first-layer weight Adam history reset. Canonical files untouched."
    )
    return checkpoint
