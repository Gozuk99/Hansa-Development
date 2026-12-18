"""Atomic publication of validated local HTN text."""

import os
from pathlib import Path
import tempfile


def write_htn(path, text, *, newline=None):
    """Publish only a complete local file, without replacing another writer's file."""
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline=newline,
            dir=path.parent,
            prefix=".htn-",
            suffix=".tmp",
            delete=False,
        ) as output:
            staged = Path(output.name)
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        # Linking creates the final name atomically and fails if it already exists.
        os.link(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
