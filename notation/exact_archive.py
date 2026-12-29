"""Permanent exact desktop game archives, independent of portable HTN syntax."""

import json
from hashlib import sha256
from pathlib import Path

from game.action_schema import (
    TILE_TYPES,
    validate_action_schema_metadata,
    validate_action_trace_schema,
    preserve_existing_action_schema,
)
from game.game_runner import FAVOUR_ACTION_TIMING_VERSION, ReplayRecord
from notation.desktop_recording import capture_recording, restore_recording
from notation.export_base import _public_outcome
from notation.played_archive import MAX_INTERACTIONS, MAX_PROVENANCE_BYTES, _write_once
from notation.recorded_action import valid_recorded_action


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def history_key(record, tiles):
    return digest(
        [
            record.map_num,
            record.num_players,
            record.seed,
            record.action_trace,
            tiles,
            record.explicit_bonus_end_turn,
            record.britannia_rules_version,
            record.green_city_tribute_rules_version,
            record.favour_action_timing_version if record.use_emperors_favour else 0,
        ]
    )


def outcome(game):
    winners = game.end_the_game()
    return {
        "scores": [p.final_score for p in game.players],
        "winners": sorted(game.players.index(p) + 1 for p in winners),
        "board_sha256": digest(_public_outcome(game)),
    }


def save_exact_game(game, actions, tiles, humans, *, timing, root=None):
    from training.practice_positions import PRACTICE_ROOT

    recording = capture_recording(game, actions, tiles, favour_action_timing_version=timing)
    if not game.game_end or not actions or restore_recording(game, recording) is None:
        raise ValueError("Exact history does not reproduce the completed game")
    if (
        not humans
        or tuple(sorted(set(humans))) != humans
        or any(type(seat) is not int or not 1 <= seat <= len(game.players) for seat in humans)
    ):
        raise ValueError("Invalid human seats")
    record = ReplayRecord(
        game.map_num,
        len(game.players),
        game.seed,
        tuple(actions),
        use_emperors_favour=game.use_emperors_favour,
        explicit_bonus_end_turn=recording["explicit_bonus_end_turn"],
        britannia_rules_version=recording["britannia_rules_version"],
        green_city_tribute_rules_version=recording["green_city_tribute_rules_version"],
        favour_action_timing_version=timing if tiles is not None else FAVOUR_ACTION_TIMING_VERSION,
    )
    identity = history_key(record, tiles)
    payload = {
        "format": "hansa-exact-played-game-v1",
        "archive_id": identity,
        "recording": recording,
        "human_seats": humans,
        "outcome": outcome(game),
    }
    from tools.audit_played_archive import _verified_decisions

    _verified_decisions(payload["outcome"], None, record, tiles, humans=humans)
    folder = (
        Path(PRACTICE_ROOT if root is None else root)
        / "played_games"
        / f"map{game.map_num}"
        / f"{len(game.players)}p"
    )
    path = folder / f"{identity}.exact"
    if any(p.is_symlink() for p in (path, folder, *folder.parents)):
        raise ValueError("The learning archive cannot use linked paths")
    folder.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as source:
            raw = source.read(MAX_PROVENANCE_BYTES + 1)
        if len(raw) > MAX_PROVENANCE_BYTES:
            raise ValueError("Played-game provenance exceeds the read budget")
        old = json.loads(raw)
        try:
            if old["sha256"] != digest(old["payload"]):
                raise ValueError("Invalid exact archive integrity")
            preserve_existing_action_schema(
                recording, old["payload"]["recording"], actions, "Exact played game"
            )
        except (KeyError, TypeError) as error:
            raise ValueError("Invalid exact archive integrity") from error
    document = {"payload": payload, "sha256": digest(payload)}
    _write_once(path, json.dumps(document, indent=2) + "\n")
    return path


def read_exact_archive(path, root):
    path = Path(path).absolute()
    root = Path(root).absolute() / "played_games"
    if (
        path.suffix != ".exact"
        or not path.is_relative_to(root)
        or ".." in path.relative_to(root).parts
        or any(p.is_symlink() for p in (path, *path.parents))
    ):
        raise ValueError("Choose an unlinked exact played-game archive")
    with path.open("rb") as source:
        raw = source.read(MAX_PROVENANCE_BYTES + 1)
    if len(raw) > MAX_PROVENANCE_BYTES:
        raise ValueError("Played-game provenance exceeds the read budget")
    doc = json.loads(raw)
    data = doc["payload"]
    if doc["sha256"] != digest(data) or data["format"] != "hansa-exact-played-game-v1":
        raise ValueError("Invalid exact archive integrity or format")
    saved = data["recording"]
    validate_action_schema_metadata(saved, "Exact played game")
    board, count, seed, ef = saved["setup"]
    trace, humans, tiles = saved["action_trace"], data["human_seats"], saved["initial_favours"]
    explicit = saved["explicit_bonus_end_turn"]
    britannia = saved["britannia_rules_version"]
    green = saved["green_city_tribute_rules_version"]
    timing = saved.get("favour_action_timing_version", FAVOUR_ACTION_TIMING_VERSION)
    if (
        type(board) is not int
        or board not in (1, 2, 3)
        or type(count) is not int
        or count not in (3, 4, 5)
        or type(seed) is not int
        or type(ef) is not bool
        or type(explicit) is not bool
        or type(britannia) is not int
        or britannia not in (0, 1)
        or (board != 3 and britannia)
        or type(green) is not int
        or green not in (0, 1, 2)
        or (board != 2 and green)
        or type(timing) is not int
        or timing not in (0, 1, FAVOUR_ACTION_TIMING_VERSION)
        or type(saved["version"]) is not int
        or saved["version"] not in (1, 2)
        or not isinstance(trace, list)
        or not 1 <= len(trace) <= MAX_INTERACTIONS
        or any(
            not valid_recorded_action(event, allow_exact=saved["version"] == 2) for event in trace
        )
        or not isinstance(humans, list)
        or not humans
        or any(type(seat) is not int or not 1 <= seat <= count for seat in humans)
        or humans != sorted(set(humans))
        or (
            ef
            and (
                not isinstance(tiles, list)
                or len(tiles) != count
                or any(t not in TILE_TYPES for t in tiles)
                or len(set(tiles)) != count
            )
        )
        or (not ef and (tiles is not None or "favour_action_timing_version" in saved))
    ):
        raise ValueError("Invalid exact played-game provenance")
    validate_action_trace_schema(saved, trace, "Exact played game")
    record = ReplayRecord(
        board,
        count,
        seed,
        tuple(trace),
        use_emperors_favour=ef,
        explicit_bonus_end_turn=explicit,
        britannia_rules_version=britannia,
        green_city_tribute_rules_version=green,
        favour_action_timing_version=timing,
    )
    expected = data["outcome"]
    if (
        not isinstance(expected["scores"], list)
        or len(expected["scores"]) != count
        or any(type(score) is not int for score in expected["scores"])
        or not isinstance(expected["winners"], list)
        or not expected["winners"]
        or any(type(seat) is not int or not 1 <= seat <= count for seat in expected["winners"])
        or expected["winners"] != sorted(set(expected["winners"]))
        or not isinstance(expected["board_sha256"], str)
        or len(expected["board_sha256"]) != 64
    ):
        raise ValueError("Invalid exact game outcome")
    identity = history_key(record, tiles)
    if data["archive_id"] != identity or path.relative_to(root).parts != (
        f"map{board}",
        f"{count}p",
        f"{identity}.exact",
    ):
        raise ValueError("Exact game archive identity does not match")
    return (
        identity,
        data["outcome"],
        None,
        record,
        set(humans),
        tuple(tiles) if tiles is not None else None,
    )
