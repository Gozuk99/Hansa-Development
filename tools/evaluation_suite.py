"""Lightweight fingerprint shared by the lineage writer and paired report."""

import hashlib
import json
from pathlib import Path


def suite_fingerprint(directory, entries):
    """Hash the selected manifest and its artifacts in lineage's recorded order."""
    root = Path(directory).resolve()
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode("utf-8"))
    save_hashes = set()
    for entry in entries:
        for field in ("save_file", "metadata_file"):
            path = (root / entry[field]).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Fixture path is outside the suite: {entry[field]}")
            with path.open("rb") as source:
                artifact_hash = hashlib.file_digest(source, "sha256").digest()
            digest.update(artifact_hash)
            if field == "save_file":
                save_hashes.add(artifact_hash)
    return digest.hexdigest(), save_hashes
