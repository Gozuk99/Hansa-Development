"""Lossless, local evaluation records. These are not portable HTN or public positions."""

import gzip
import zlib
import hashlib
import json
from pathlib import Path
import tempfile

from game.action_schema import (
    action_schema_metadata,
    validate_action_schema_metadata,
    validate_action_trace_schema,
)
from game.persistence import load_game
from game.game_runner import FAVOUR_ACTION_TIMING_VERSION, configure_simulation_rules
from training.results_schema import (
    ADAPTIVE_GOAL_COUNT_FIELDS,
    ROUTE_PLAN_COUNT_FIELDS,
    STRATEGIC_COACH_COUNT_FIELDS,
)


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
        "model_layout_version": row.get("model_layout_version", 1),
        "owner_input_version": row.get("owner_input_version", 1),
        "post_symmetry_version": row.get("post_symmetry_version", 0),
        "hidden_width_version": row.get("hidden_width_version", 0),
        "action_selection_protocol": row.get("action_selection_protocol", "legacy"),
        "reward_attribution_protocol": row.get("reward_attribution_protocol")
        or "legacy-reward-to-go",
        "state_seed": row["state_seed"],
        "action_seed": row["action_seed"],
        "retry_count": row["retry_count"],
        "seat_tiers": trajectory.seat_tiers,
        "completion_reason": row["completion_reason"],
        "scores": trajectory.final_scores,
        "winner_seats": [index + 1 for index in trajectory.winner_indices],
        "action_trace": trajectory.action_trace,
        "explicit_bonus_end_turn": getattr(trajectory, "explicit_bonus_end_turn", False),
        "britannia_rules_version": getattr(trajectory, "britannia_rules_version", 0),
        "green_city_tribute_rules_version": getattr(
            trajectory, "green_city_tribute_rules_version", 0
        ),
    }
    earned_east_west = getattr(trajectory, "earned_east_west_awards_by_seat", None)
    if earned_east_west is not None and getattr(trajectory, "completed", True):
        record["earned_east_west_awards"] = sum(earned_east_west)
        record["earned_east_west_awards_by_seat"] = earned_east_west
    if getattr(trajectory, "completed", True):
        optional = getattr(trajectory, "optional_goal_stats", None)
        if optional is not None:
            record["optional_goal_stats"] = optional
        for field in (
            "observed_full_player_turns",
            "longest_claimless_player_turn_streak",
            "longest_all_move_player_turn_streak",
        ):
            value = getattr(trajectory, field, None)
            if value is not None:
                record[field] = value
    # The trace is replayed exactly, independent of whichever policy selected it.
    # Add the opt-in policy provenance only to new planner-enabled records.
    if row.get("route_planning_enabled") is True:
        record["route_planning_enabled"] = True
        record["route_planning_protocol"] = row["route_planning_protocol"]
        record.update({field: row[field] for field in ROUTE_PLAN_COUNT_FIELDS})
        record["route_plan_seconds"] = row["route_plan_seconds"]
        record.update({field: row[field] for field in STRATEGIC_COACH_COUNT_FIELDS if field in row})
        if "adaptive_goal_mode" in row:
            record["adaptive_goal_mode"] = row["adaptive_goal_mode"]
            record.update({field: row[field] for field in ADAPTIVE_GOAL_COUNT_FIELDS})
            record["adaptive_goal_seconds"] = row["adaptive_goal_seconds"]
    favour = getattr(trajectory, "use_emperors_favour", None)
    if favour is None:
        favour = row.get("emperors_favour_enabled")
    if favour is True:
        record["favour_action_timing_version"] = FAVOUR_ACTION_TIMING_VERSION
    raw = json.dumps(record, separators=(",", ":")).encode()
    game_id = hashlib.sha256(raw).hexdigest()
    path = directory / f"batch-{record['batch']}" / f"game-{record['game']}-{game_id[:16]}.json.gz"
    _write_atomic(path, gzip.compress(raw, mtime=0))
    return path


def load_evaluation_record(path, *, restore_ai_model=True, expected_archive_sha256=None):
    """Read only trusted local archives: the starting save contains Python objects."""
    _, record, game = _load_evaluation_record(
        path, restore_ai_model, expected_archive_sha256, include_digest=False
    )
    return record, game


def load_evaluation_record_with_digest(
    path, *, restore_ai_model=True, expected_archive_sha256=None
):
    """Return the compressed archive hash and data from a single read."""
    return _load_evaluation_record(
        path, restore_ai_model, expected_archive_sha256, include_digest=True
    )


def _load_evaluation_record(path, restore_ai_model, expected_archive_sha256, *, include_digest):
    path = Path(path)
    archive = path.read_bytes()
    digest = (
        hashlib.sha256(archive).hexdigest()
        if include_digest or expected_archive_sha256 is not None
        else None
    )
    if expected_archive_sha256 is not None and digest != expected_archive_sha256:
        raise ValueError("Evaluation archive changed since selection")
    try:
        raw = gzip.decompress(archive)
    except zlib.error as error:
        raise ValueError(f"Could not decompress evaluation archive: {error}") from error
    record = json.loads(raw)
    if record.get("format") != FORMAT:
        raise ValueError("Unsupported evaluation record format")
    validate_action_schema_metadata(record, "Evaluation record")
    validate_action_trace_schema(record, record["action_trace"], "Evaluation record")
    if not path.name.endswith(f"-{hashlib.sha256(raw).hexdigest()[:16]}.json.gz"):
        raise ValueError("Evaluation record checksum mismatch")
    start_id = record["start_sha256"]
    if len(start_id) != 64 or any(c not in "0123456789abcdef" for c in start_id):
        raise ValueError("Invalid starting save ID")
    start = path.parent.parent / "starts" / f"{start_id}.hansa"
    snapshot = start.read_bytes()
    if hashlib.sha256(snapshot).hexdigest() != start_id:
        raise ValueError("Evaluation starting save checksum mismatch")
    # Load the exact verified bytes even if the original archive is being synced.
    with tempfile.TemporaryDirectory(prefix="hansa-evaluation-start-") as directory:
        verified_start = Path(directory) / start.name
        verified_start.write_bytes(snapshot)
        game = load_game(verified_start, restore_ai_model=restore_ai_model)
    explicit_end = record.get("explicit_bonus_end_turn", False)
    britannia_version = record.get("britannia_rules_version", 0)
    green_city_version = record.get("green_city_tribute_rules_version", 0)
    if (
        type(green_city_version) is not int
        or green_city_version not in (0, 1, 2)
        or (game.map_num != 2 and green_city_version)
    ):
        raise ValueError("Evaluation Green-city Tribute rules version is invalid")
    # Fixed starts may predate the policy used by the actual simulation.
    configure_simulation_rules(
        game,
        explicit_bonus_end_turn=explicit_end,
        britannia_rules_version=britannia_version,
        green_city_tribute_rules_version=green_city_version,
    )
    game.set_interactive_errors(False)
    return digest, record, game
