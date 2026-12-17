"""Lossless, local evaluation records. These are not portable HTN or public positions."""

import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from game.action_schema import action_schema_metadata, validate_action_schema_metadata
from game.persistence import load_game


FORMAT = "hansa-evaluation-v1"


def _write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_evaluation_record(directory, start, trajectory, row):
    """Archive the already-selected trace, sharing identical starting saves across batches."""
    directory = Path(directory)
    snapshot = Path(start).read_bytes()
    start_id = hashlib.sha256(snapshot).hexdigest()
    start_path = directory / "starts" / f"{start_id}.hansa"
    if not start_path.exists() or start_path.read_bytes() != snapshot:
        _write_atomic(start_path, snapshot)

    record = {
        "format": FORMAT,
        **action_schema_metadata(),
        "start_sha256": start_id,
        "source": Path(start).name,
        "batch": row["batch#"],
        "game": row["game#"],
        "run": row["run"],
        "scenario": row["scenario"],
        "map": row["map"],
        "player_count": row["player_count"],
        "suite_version": row["evaluation_suite_version"],
        "state_seed": row["state_seed"],
        "action_seed": row["action_seed"],
        "retry_count": row["retry_count"],
        "seat_tiers": trajectory.seat_tiers,
        "completion_reason": row["completion_reason"],
        "scores": trajectory.final_scores,
        "winner_seats": [index + 1 for index in trajectory.winner_indices],
        "action_trace": trajectory.action_trace,
    }
    raw = json.dumps(record, separators=(",", ":")).encode()
    game_id = hashlib.sha256(raw).hexdigest()
    path = directory / f"batch-{record['batch']}" / f"game-{record['game']}-{game_id[:16]}.json.gz"
    _write_atomic(path, gzip.compress(raw, mtime=0))
    return path


def load_evaluation_record(path):
    """Read only trusted local archives: the starting save contains Python objects."""
    path = Path(path)
    raw = gzip.decompress(path.read_bytes())
    record = json.loads(raw)
    if record.get("format") != FORMAT:
        raise ValueError("Unsupported evaluation record format")
    validate_action_schema_metadata(record, "Evaluation record")
    if not path.name.endswith(f"-{hashlib.sha256(raw).hexdigest()[:16]}.json.gz"):
        raise ValueError("Evaluation record checksum mismatch")
    start_id = record["start_sha256"]
    if len(start_id) != 64 or any(c not in "0123456789abcdef" for c in start_id):
        raise ValueError("Invalid starting save ID")
    start = path.parent.parent / "starts" / f"{start_id}.hansa"
    if hashlib.sha256(start.read_bytes()).hexdigest() != start_id:
        raise ValueError("Evaluation starting save checksum mismatch")
    game = load_game(start)
    game.set_interactive_errors(False)
    return record, game
