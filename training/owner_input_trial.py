"""Atomic, isolated opt-in trial of the categorical owner input model."""

from pathlib import Path
import json
import hashlib
from pickle import UnpicklingError
import shutil
import tempfile

import torch

from ai.hidden_width import NARROW, WIDE, validate as validate_hidden_width
from ai.owner_input import EXPANDED, SCALAR, validate as validate_owner_input
from ai.post_symmetry import (
    CANONICAL_POSTS,
    NATIVE_POSTS,
    post_symmetry_version,
    validate as validate_post_symmetry,
)
from ai.slot_alignment import MODEL_LAYOUT_VERSION, model_layout_version
from training.curriculum import _validate_backup_artifacts, verify_completed_backup
from training.isolated_outputs import is_linked, require_isolated_outputs
from training.self_play import SelfPlayTrainer

TRIAL_NAME = "expanded_owner_input"
POST_SYMMETRY_TRIAL_NAME = "expanded_owner_post_symmetry"
WIDE_TRIAL_NAME = "expanded_owner_wide"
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


def _latest_completed(backup_root, *, source_batch=None):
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
    backup = candidates[0] if source_batch is None else backup_root / f"batch_{source_batch:04d}"
    if backup not in candidates:
        raise ValueError(f"Requested completed source batch {source_batch} does not exist")
    for name in (CHECKPOINT, PLAYABLE, RESULTS, "metadata.json"):
        if not _unlinked(backup / name):
            raise ValueError("Canonical backup contains linked artifacts")
    return backup, verify_completed_backup(backup)


def read_trial_receipt(
    root, *, expected_width, expected_posts, source_batch=None, source_sha256=None
):
    """Validate only existing unlinked trial artifacts and its pinned origin."""
    root = Path(root)
    checkpoint, playable, results = paths(root)
    artifacts = (checkpoint, playable, results, root / RECEIPT)
    if not all(file.is_file() and _unlinked(file) for file in artifacts):
        raise ValueError(
            "Expanded owner trial is incomplete or linked; restore its own verified backup"
        )
    receipt = json.loads((root / RECEIPT).read_text(encoding="utf-8"))
    if (
        not isinstance(receipt, dict)
        or receipt.get("owner_input_version") != EXPANDED
        or post_symmetry_version(receipt, "Trial receipt") != expected_posts
        or receipt.get("hidden_width_version", NARROW) != expected_width
        or type(receipt.get("source_batch")) is not int
        or (expected_width == WIDE and receipt["source_batch"] < 1)
        or (source_batch is not None and receipt.get("source_batch") != source_batch)
        or (source_sha256 is not None and receipt.get("source_checkpoint_sha256") != source_sha256)
        or any(
            not isinstance(receipt.get(key), str)
            or len(receipt[key]) != 64
            or any(char not in "0123456789abcdef" for char in receipt[key])
            for key in ("source_checkpoint_sha256", "source_model_sha256", "source_results_sha256")
        )
    ):
        raise ValueError("Expanded owner trial origin receipt is invalid")
    return receipt


def verify_current_wide(root):
    """Verify live wide checkpoint, exact playable weights, and matching results read-only."""
    root = Path(root)
    receipt = read_trial_receipt(root, expected_width=WIDE, expected_posts=NATIVE_POSTS)
    checkpoint, playable, results = paths(root)
    try:
        state = _validate_backup_artifacts(
            checkpoint, playable, compare_playable=True, expected_hidden_width=WIDE
        )
    except (EOFError, OSError, RuntimeError, UnpicklingError) as error:
        raise ValueError(
            "Wide checkpoint or playable could not be verified; restore a matching wide save"
        ) from error
    if (
        not isinstance(state, dict)
        or type(state.get("batch_number")) is not int
        or state["batch_number"] < receipt["source_batch"]
        or type(state.get("batch_complete")) is not bool
    ):
        raise ValueError("Wide checkpoint is inconsistent with its verified trial origin")
    with results.open("rb") as source:
        results_sha = hashlib.file_digest(source, "sha256").hexdigest()
    if state.get("results_sha256") != results_sha:
        raise ValueError("Wide checkpoint and results do not match; restore a verified wide save")
    return state


def prepare_trial(
    root,
    backup_root,
    *,
    protected_roots=(),
    canonical_posts=False,
    wide=False,
    source_batch=None,
    source_sha256=None,
):
    if source_sha256 is not None and (
        len(source_sha256) != 64 or any(c not in "0123456789abcdef" for c in source_sha256)
    ):
        raise ValueError("Invalid pinned source checkpoint SHA-256")
    if wide and canonical_posts:
        raise ValueError("Wide trial requires native posts")
    expected_width = WIDE if wide else NARROW
    expected_posts = CANONICAL_POSTS if canonical_posts else NATIVE_POSTS
    source_owner = EXPANDED if canonical_posts or wide else SCALAR
    root = Path(root).absolute()
    backup_root = Path(backup_root).absolute()
    checkpoint, playable, results = paths(root)
    require_isolated_outputs(
        (root, checkpoint, playable, results, root / RECEIPT),
        backup_root=backup_root,
        read_only_roots=protected_roots,
    )
    if root.exists():
        read_trial_receipt(
            root,
            expected_width=expected_width,
            expected_posts=expected_posts,
            source_batch=source_batch,
            source_sha256=source_sha256,
        )
        return checkpoint

    backup, original = _latest_completed(backup_root, source_batch=source_batch)
    if source_sha256 is not None and original["training_checkpoint_sha256"] != source_sha256:
        raise ValueError("Verified backup differs from the pinned source checkpoint SHA-256")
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
            or validate_owner_input(payload) != source_owner
            or validate_post_symmetry(payload) != NATIVE_POSTS
            or validate_hidden_width(payload) != NARROW
        ):
            raise ValueError("Source must use the expected aligned native-post owner model inputs")
        del payload
        trainer = SelfPlayTrainer.from_checkpoint(source / CHECKPOINT)
        if (
            trainer.model.owner_input_version != source_owner
            or trainer.model.model_layout_version != MODEL_LAYOUT_VERSION
            or not (trainer.curriculum_state or {}).get("batch_complete")
        ):
            raise ValueError("Trial requires a verified completed aligned source model")
        if wide:
            trainer.widen_hidden()
        elif canonical_posts:
            # Same expanded architecture and exact Adam moments; the new
            # representation changes no parameter shapes.
            trainer.model.enable_post_symmetry()
        else:
            trainer.expand_owner_input()
        trainer.save_checkpoint(temp_checkpoint, ())
        trainer.model.save_model(temp_model)
        shutil.copy2(source / RESULTS, temp_csv)
        shutil.rmtree(source)
        receipt = {
            "owner_input_version": EXPANDED,
            "post_symmetry_version": expected_posts,
            **({"hidden_width_version": WIDE, "source_backup": str(backup)} if wide else {}),
            "source_batch": original["batch_number"],
            "source_checkpoint_sha256": original["training_checkpoint_sha256"],
            "source_model_sha256": original["model_sha256"],
            "source_results_sha256": original["results_sha256"],
            "optimizer_migration": (
                "retain old Adam values and steps; zero added moments"
                if wide
                else "retain all expanded-owner Adam moments"
                if canonical_posts
                else "reset layer1.weight Adam only; retain other parameters"
            ),
        }
        (temporary / RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        # Publish the whole trial only after all three outputs have been successfully prepared.
        if root.exists():
            raise ValueError("Expanded owner trial appeared concurrently; refusing to overwrite")
        temporary.rename(root)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    if wide:
        print(
            f"Wide owner experiment from verified native model batch {receipt['source_batch']}; existing files untouched."
        )
    elif canonical_posts:
        print(
            f"Canonical post experiment seeded from verified expanded-owner batch {receipt['source_batch']}. "
            "All expanded weights and Adam moments retained; source files untouched."
        )
    else:
        print(
            f"Expanded owner experiment seeded from verified canonical batch {receipt['source_batch']}. "
            "Only first-layer weight Adam history reset. Canonical files untouched."
        )
    return checkpoint
