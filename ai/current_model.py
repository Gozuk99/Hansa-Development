"""Shared production model/result paths; historical models require explicit selection."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIDE_DIRECTORY = ROOT / "training_output/expanded_owner_wide"
WIDE_CHECKPOINT_PATH = WIDE_DIRECTORY / "training_checkpoint.pth"
WIDE_RUN_DIRECTORY = WIDE_DIRECTORY / "training_checkpoint.pth.run"
WIDE_PLAYABLE_PATH = WIDE_RUN_DIRECTORY / "hansa_nn_model.pth"
WIDE_RESULTS_PATH = WIDE_RUN_DIRECTORY / "results.csv"
LEGACY_PLAYABLE_PATH = ROOT / "hansa_nn_model.pth"


def verify_default_playable(path):
    """The production path must contain a verified wide publication, never a legacy fallback."""
    path = Path(path)
    if path.resolve() == WIDE_PLAYABLE_PATH.resolve():
        # Only actual AI consumers import training/PyTorch; human-only games and
        # simple result-path lookup do not need a model.
        from training.owner_input_trial import verify_current_wide

        try:
            verify_current_wide(WIDE_DIRECTORY)
        except (OSError, ValueError, RuntimeError) as error:
            raise ValueError(
                f"Could not verify current wide model {path}: {error}. Restore the matching wide artifacts or explicitly select a historical model."
            ) from error
    return path


def verify_default_results(path):
    """Require real wide rows for the automatic current chart, not bootstrap history."""
    import csv

    path = Path(path)
    if path.resolve() != WIDE_RESULTS_PATH.resolve():
        return path
    if not path.is_file():
        raise ValueError(
            f"Missing wide results: {path}. Restore or train the wide model, or pass --input for historical results."
        )
    # Reject an old copied CSV or an incomplete publication, not only a missing file.
    verify_default_playable(WIDE_PLAYABLE_PATH)
    with path.open(encoding="utf-8-sig", newline="") as source:
        if not any(row.get("hidden_width_version") == "1" for row in csv.DictReader(source)):
            raise ValueError(
                "The wide model does not have recorded training results yet. Pass --input to view the historical results explicitly."
            )
    return path
