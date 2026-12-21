"""Output path safeguards shared by isolated training experiments."""

import json
import stat
from pathlib import Path


def is_linked(path):
    """Recognize symlinks and Windows junction/reparse points without following them."""
    try:
        info = path.stat(follow_symlinks=False)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def require_isolated_outputs(paths, *, backup_root, read_only_roots=(), allow_backup_root=False):
    """Reject output paths that use original backups or protected source folders."""
    backup_root = Path(backup_root).resolve()
    read_only_roots = tuple(Path(root).resolve() for root in read_only_roots)
    for path in paths:
        original = Path(path).absolute()
        resolved = original.resolve()
        if any(is_linked(parent) for parent in (original, *original.parents)) or (
            resolved.is_file() and resolved.stat().st_nlink != 1
        ):
            raise ValueError(f"Use a separate experiment copy, not a link: {path}")
        if resolved.is_relative_to(backup_root) and not (
            allow_backup_root and resolved == backup_root
        ):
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
