"""Validate an unbound legacy partial checkpoint before starting a new report."""

from pathlib import Path

import torch

from training.curriculum import _file_sha256, _validate_backup_artifacts, verify_completed_backup


def _counter(record, name):
    value = record.get(name)
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid legacy checkpoint counter: {name}")
    return value


def _finite_tensors(value):
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not torch.isfinite(value).all().item():
            raise ValueError("Legacy checkpoint contains nonfinite training weights or optimizer")
    elif isinstance(value, dict):
        for item in value.values():
            _finite_tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _finite_tensors(item)


def validate_legacy_upgrade_partial(
    trainer,
    config,
    *,
    checkpoint_path,
    playable_model_path,
    csv_path,
    backup_directory,
    temporary_directory,
    expected_holdout,
    expected_policy,
):
    """Return honest migration evidence; do not change files or trainer state.

    The old CSV was never hash-bound. Its absence explicitly requests a new
    report, not verification of the old report. The caller must preserve the
    original checkpoint before a normal save and start a fresh batch/report.
    """
    from training.upgrade_demonstration_curriculum import DEMONSTRATION_PROFILE

    csv_path = Path(csv_path)
    try:
        csv_path.lstat()
    except FileNotFoundError:
        pass
    else:
        raise ValueError("Archive the unverified legacy results CSV before starting a new report")
    checkpoint_path = Path(checkpoint_path)
    playable_model_path = Path(playable_model_path)
    saved = trainer.curriculum_state or {}
    if (
        saved.get("batch_complete") is not False
        or "results_sha256" in saved
        or "upgrade_demonstration_partial_version" in saved
        or saved.get("upgrade_demonstration_profile") != DEMONSTRATION_PROFILE
        or saved.get("upgrade_demonstration_holdout_id") != expected_holdout
        or saved.get("upgrade_demonstration_policy") != expected_policy
        or saved.get("configuration_version") != 4
        or not isinstance(saved.get("configuration_signature"), str)
    ):
        raise ValueError("Legacy upgrade checkpoint profile or provenance is incompatible")
    batch = _counter(saved, "batch_number")
    generation = _counter(saved, "training_generation_number")
    origin = _counter(saved, "upgrade_demonstration_origin_generation")
    if not batch or generation < origin:
        raise ValueError("Invalid legacy upgrade batch or schedule cursor")

    directories = [
        path
        for path in Path(backup_directory).glob("batch_*")
        if path.is_dir() and path.name.removeprefix("batch_").isdigit()
    ]
    if not directories:
        raise ValueError("No verified completed backup anchors this legacy checkpoint")
    anchor = max(directories, key=lambda path: int(path.name.removeprefix("batch_")))
    metadata = verify_completed_backup(anchor)
    anchor_batch = _counter(metadata, "batch_number")
    if anchor_batch != batch - 1 or int(anchor.name.removeprefix("batch_")) != anchor_batch:
        raise ValueError("Latest completed backup does not precede the legacy partial batch")
    anchor_checkpoint = torch.load(
        anchor / "training_checkpoint.pth", map_location="cpu", weights_only=True
    )
    anchor_state = anchor_checkpoint["curriculum_state"]
    anchor_progress = anchor_checkpoint["training_progress"]
    del anchor_checkpoint
    for key in ("configuration_signature", "stage_index"):
        if anchor_state.get(key) != saved.get(key):
            raise ValueError(f"Legacy partial differs from its completed backup: {key}")
    previous_generation = _counter(anchor_state, "training_generation_number")
    if previous_generation < origin or (previous_generation - origin) % 10:
        raise ValueError("Anchor is not at a completed upgrade schedule boundary")
    if anchor_state.get("upgrade_demonstration_profile") is not None:
        for key in (
            "upgrade_demonstration_profile",
            "upgrade_demonstration_origin_generation",
            "upgrade_demonstration_holdout_id",
            "upgrade_demonstration_policy",
        ):
            if anchor_state.get(key) != saved.get(key):
                raise ValueError(f"Legacy partial differs from its completed backup: {key}")
    elif previous_generation != origin:
        raise ValueError("First upgrade demonstration does not begin at its completed backup")

    recovered = generation - previous_generation
    if not 0 < recovered <= config.training_games_per_batch:
        raise ValueError("Legacy partial has an invalid number of completed training games")
    if _counter(saved, "game_number") - _counter(anchor_state, "game_number") != recovered:
        raise ValueError("Legacy partial game and generation counts disagree")
    if trainer.progress.completed_games - _counter(anchor_progress, "completed_games") != recovered:
        raise ValueError("Legacy partial completed-game counters disagree")
    if metadata.get("completed_training_games") != anchor_progress["completed_games"]:
        raise ValueError("Verified backup completed-game count disagrees")
    if trainer.progress.training_updates < _counter(anchor_progress, "training_updates"):
        raise ValueError("Legacy partial training-update count moved backwards")

    current_state = _validate_backup_artifacts(
        checkpoint_path, playable_model_path, compare_playable=True
    )
    if current_state != saved:
        raise ValueError("Legacy partial changed after loading")
    _finite_tensors(trainer.model.state_dict())
    _finite_tensors(trainer.optimizer.state_dict())
    sources = trainer.source_state_sha256
    if not isinstance(sources, dict) or len(sources) != recovered:
        raise ValueError("Legacy partial lacks its completed-game source hashes")
    root = Path(temporary_directory).resolve()
    seen = set()
    directories = set()
    for filename, digest in sources.items():
        path = Path(filename).resolve()
        # Ordinary balanced states are stored in scenario/map/player
        # subdirectories, unlike demonstration and fresh states.
        relative = path.relative_to(root) if path.is_relative_to(root) else None
        if (
            relative is None
            or len(relative.parts) < 2
            or not relative.parts[0].startswith(f"batch_{batch}_")
            or path.suffix != ".hansa"
            or path in seen
        ):
            raise ValueError(
                f"Legacy partial starting-state integrity: unexpected path {filename}"
            )
        if not path.is_file():
            raise ValueError(
                f"Legacy partial starting-state integrity: missing file {filename}"
            )
        if _file_sha256(path) != digest:
            raise ValueError(
                f"Legacy partial starting-state integrity: hash mismatch for {filename}"
            )
        seen.add(path)
        directories.add(root / relative.parts[0])
    if len(directories) != 1:
        raise ValueError("Legacy partial references more than one training batch directory")

    return {
        "version": 1,
        "legacy_partial_batch_number": batch,
        "legacy_partial_checkpoint_sha256": _file_sha256(checkpoint_path),
        "legacy_partial_model_sha256": _file_sha256(playable_model_path),
        "verified_anchor_batch_number": anchor_batch,
        "verified_anchor_checkpoint_sha256": metadata["training_checkpoint_sha256"],
        "verified_anchor_results_sha256": metadata["results_sha256"],
        "retained_training_games": recovered,
        "absolute_generation_cursor": generation,
        "schedule_origin_generation": origin,
        "new_report_only": True,
    }
