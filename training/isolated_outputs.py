"""Output path safeguards shared by isolated training experiments."""

import json
from pathlib import Path


def require_isolated_outputs(paths, *, backup_root, read_only_roots=()):
    """Reject output paths that use original backups or protected source folders."""
    backup_root = Path(backup_root).resolve()
    read_only_roots = tuple(Path(root).resolve() for root in read_only_roots)
    for path in paths:
        original = Path(path).absolute()
        resolved = original.resolve()
        if any(parent.is_symlink() for parent in (original, *original.parents)) or (
            resolved.is_file() and resolved.stat().st_nlink != 1
        ):
            raise ValueError(f"Use a separate experiment copy, not a link: {path}")
        if resolved.is_relative_to(backup_root):
            raise ValueError(f"Do not write into the original backup folder: {path}")
        if any(resolved.is_relative_to(root) for root in read_only_roots):
            raise ValueError(
                f"Do not write into a backup, evaluation, or practice input folder: {path}"
            )
        for parent in (resolved, *resolved.parents):
            marker = parent / "metadata.json"
            if not marker.is_file():
                continue
            try:
                metadata = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(metadata, dict) and metadata.get("backup_kind") in (
                "completed_batch",
                "training_milestone",
            ):
                raise ValueError(f"Do not write into the original backup folder: {path}")
