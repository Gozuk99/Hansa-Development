"""Archive an already verified desktop export and its local seat provenance."""

import json
from hashlib import sha256
from pathlib import Path
import re

from game.action_schema import (
    TILE_TYPES,
    action_schema_metadata,
    validate_action_schema_metadata,
    validate_action_trace_schema,
    preserve_existing_action_schema,
)
from game.game_runner import FAVOUR_ACTION_TIMING_VERSION, ReplayRecord
from notation.htn import parse
from notation.setup import BOARDS
from notation.export_file import write_htn
from notation.recorded_action import valid_recorded_action
from training.practice_positions import PRACTICE_ROOT

MAX_INTERACTIONS = 20_000
MAX_PROVENANCE_BYTES = 4 * 1024 * 1024


def _require_compatible(path, text):
    if path.is_symlink():
        raise ValueError("The learning archive cannot use linked paths")
    if path.exists() and (not path.is_file() or path.read_bytes() != text.encode("utf-8")):
        raise ValueError("An archive file already exists with different data")


def _write_once(path, text):
    """Accept an exact existing file on repeat clicks, never overwrite a conflict."""
    _require_compatible(path, text)
    try:
        write_htn(path, text, newline="")
    except FileExistsError:
        if path.is_symlink() or path.read_bytes() != text.encode("utf-8"):
            raise ValueError("An archive file already exists with different data") from None


def save_played_game(
    text,
    *,
    map_num,
    player_count,
    setup_seed,
    human_seats,
    action_trace,
    initial_favours=None,
    explicit_bonus_end_turn=False,
    britannia_rules_version=0,
    green_city_tribute_rules_version=0,
    favour_action_timing_version=None,
    root=None,
):
    """Save one trusted completed export; an HTN exists only after matching provenance."""
    if map_num not in (1, 2, 3) or player_count not in (3, 4, 5):
        raise ValueError("Choose a supported map and player count")
    if type(britannia_rules_version) is not int or britannia_rules_version not in (0, 1):
        raise ValueError("The learning archive needs a valid Britannia rules version")
    if (
        type(green_city_tribute_rules_version) is not int
        or green_city_tribute_rules_version not in (0, 1, 2)
        or (map_num != 2 and green_city_tribute_rules_version != 0)
    ):
        raise ValueError("The learning archive needs a valid green-city Tribute rules version")
    if type(explicit_bonus_end_turn) is not bool:
        raise ValueError("The learning archive needs a valid bonus end-turn mode")
    if type(setup_seed) is not int:
        raise ValueError("The learning archive needs a verified setup seed")
    if (
        not human_seats
        or any(type(seat) is not int or not 1 <= seat <= player_count for seat in human_seats)
        or tuple(sorted(set(human_seats))) != human_seats
    ):
        raise ValueError("The learning archive needs verified human seats")
    if (
        not isinstance(action_trace, tuple)
        or not action_trace
        or any(not valid_recorded_action(event, allow_exact=True) for event in action_trace)
    ):
        raise ValueError("The learning archive needs a valid recorded action trace")
    if initial_favours is not None and (
        not isinstance(initial_favours, tuple)
        or len(initial_favours) != player_count
        or any(tile not in TILE_TYPES for tile in initial_favours)
        or len(set(initial_favours)) != player_count
    ):
        raise ValueError("The learning archive needs a valid starting Favour display")
    if favour_action_timing_version is None:
        favour_action_timing_version = (
            FAVOUR_ACTION_TIMING_VERSION if initial_favours is not None else 0
        )
    if (
        type(favour_action_timing_version) is not int
        or favour_action_timing_version not in (0, 1, FAVOUR_ACTION_TIMING_VERSION)
        or (favour_action_timing_version and initial_favours is None)
    ):
        raise ValueError("The learning archive needs a valid Favour action timing version")
    digest = sha256(text.encode("utf-8")).hexdigest()
    # Portable HTN may normalize the exact interaction order or omit the setup seed.
    # Keep genuinely distinct histories, but don't key on attribution.
    identity_parts = [digest, setup_seed, action_trace]
    if (
        explicit_bonus_end_turn
        or britannia_rules_version
        or green_city_tribute_rules_version
        or favour_action_timing_version
    ):
        identity_parts.append(
            {
                "explicit_bonus_end_turn": explicit_bonus_end_turn,
                "britannia_rules_version": britannia_rules_version,
            }
        )
    if green_city_tribute_rules_version:
        identity_parts[-1]["green_city_tribute_rules_version"] = green_city_tribute_rules_version
    if favour_action_timing_version:
        identity_parts[-1]["favour_action_timing_version"] = favour_action_timing_version
    identity = sha256(json.dumps(identity_parts, separators=(",", ":")).encode("utf-8")).hexdigest()
    folder = (
        Path(root if root is not None else PRACTICE_ROOT)
        / "played_games"
        / f"map{map_num}"
        / f"{player_count}p"
    )
    path = folder / f"{identity}.htn"
    if any(item.is_symlink() for item in (path, folder, *folder.parents)):
        raise ValueError("The learning archive cannot use linked paths")
    provenance = {
        "format": (
            "hansa-played-game-v1"
            if all(type(event) is int for event in action_trace)
            else "hansa-played-game-v2"
        ),
        "archive_id": identity,
        "htn_sha256": digest,
        "map_num": map_num,
        "player_count": player_count,
        "setup_seed": setup_seed,
        "human_seats": human_seats,
        "initial_favours": initial_favours,
        "action_trace": action_trace,
        **action_schema_metadata(),
    }
    if (
        explicit_bonus_end_turn
        or britannia_rules_version
        or green_city_tribute_rules_version
        or favour_action_timing_version
    ):
        provenance["explicit_bonus_end_turn"] = explicit_bonus_end_turn
        provenance["britannia_rules_version"] = britannia_rules_version
    if green_city_tribute_rules_version:
        provenance["green_city_tribute_rules_version"] = green_city_tribute_rules_version
    if favour_action_timing_version:
        provenance["favour_action_timing_version"] = favour_action_timing_version
    folder.mkdir(parents=True, exist_ok=True)
    # If publication stops midway, retrying the same game recovers the identical
    # provenance; a future reader must pair HTN bytes with this SHA-bound record.
    _require_compatible(path, text)
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        if sidecar.is_symlink():
            raise ValueError("The learning archive cannot use linked paths")
        with sidecar.open("rb") as source:
            raw = source.read(MAX_PROVENANCE_BYTES + 1)
        if len(raw) > MAX_PROVENANCE_BYTES:
            raise ValueError("Played-game provenance exceeds the read budget")
        preserve_existing_action_schema(provenance, json.loads(raw), action_trace, "Played game")
    _write_once(sidecar, json.dumps(provenance, indent=2) + "\n")
    _write_once(path, text)
    return path


def canonical_played_archive_parent(path):
    """Return the root parameter for a canonical archive name, or None for portable HTN."""
    path = Path(path)
    archive = path.parent.parent.parent
    if (
        archive.name == "played_games"
        and path.parent.parent.name in {"map1", "map2", "map3"}
        and path.parent.name in {"3p", "4p", "5p"}
        and re.fullmatch(r"[0-9a-f]{64}", path.stem)
    ):
        return archive.parent
    return None


def read_played_archive(path, root, *, raw=None, max_sidecar_bytes=None):
    """Validate the exact SHA-bound local trace and recorded rule provenance."""
    path = Path(path).absolute()
    root = Path(root).absolute() / "played_games"
    sidecar = path.with_suffix(".json")
    if (
        path.suffix != ".htn"
        or not path.is_relative_to(root)
        or ".." in path.relative_to(root).parts
        or any(part.is_symlink() for part in (path, sidecar, *path.parents))
    ):
        raise ValueError("Choose an unlinked HTN inside the local played_games archive")
    if max_sidecar_bytes is None:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    else:
        with sidecar.open("rb") as source:
            payload = source.read(max_sidecar_bytes + 1)
        if len(payload) > max_sidecar_bytes:
            raise ValueError("Played-game provenance exceeds the read budget")
        data = json.loads(payload)
    if not isinstance(data, dict) or data.get("format") not in (
        "hansa-played-game-v1",
        "hansa-played-game-v2",
    ):
        raise ValueError("Unsupported played-game provenance")
    validate_action_schema_metadata(data, "Played game")
    raw = path.read_bytes() if raw is None else raw
    digest = sha256(raw).hexdigest()
    board, count, seed = data["map_num"], data["player_count"], data["setup_seed"]
    trace, humans = data["action_trace"], data["human_seats"]
    allow_exact = data["format"] == "hansa-played-game-v2"
    if isinstance(trace, list) and len(trace) > MAX_INTERACTIONS:
        raise ValueError(f"Played games are limited to {MAX_INTERACTIONS:,} interactions")
    if (
        type(board) is not int
        or board not in (1, 2, 3)
        or type(count) is not int
        or count not in (3, 4, 5)
        or type(seed) is not int
        or not isinstance(trace, list)
        or not trace
        or any(not valid_recorded_action(action, allow_exact=allow_exact) for action in trace)
        or not isinstance(humans, list)
        or not humans
        or any(type(seat) is not int or not 1 <= seat <= count for seat in humans)
        or humans != sorted(set(humans))
    ):
        raise ValueError("Invalid board, action trace or human seat provenance")
    validate_action_trace_schema(data, trace, "Played game")
    explicit_end = data.get("explicit_bonus_end_turn", False)
    britannia_version = data.get("britannia_rules_version", 0)
    if type(britannia_version) is not int or britannia_version not in (0, 1):
        raise ValueError("Invalid recorded Britannia rules version")
    green_city_tribute_rules_version = data.get("green_city_tribute_rules_version", 0)
    if (
        type(green_city_tribute_rules_version) is not int
        or green_city_tribute_rules_version not in (0, 1, 2)
        or (board != 2 and green_city_tribute_rules_version != 0)
    ):
        raise ValueError("Invalid recorded green-city Tribute rules version")
    if type(explicit_end) is not bool:
        raise ValueError("Invalid recorded bonus end-turn mode")
    favour_action_timing_version = data.get("favour_action_timing_version", 0)
    if type(favour_action_timing_version) is not int or favour_action_timing_version not in (
        0,
        1,
        FAVOUR_ACTION_TIMING_VERSION,
    ):
        raise ValueError("Invalid recorded Favour action timing version")
    identity_parts = [digest, seed, trace]
    if (
        explicit_end
        or britannia_version
        or green_city_tribute_rules_version
        or favour_action_timing_version
    ):
        identity_parts.append(
            {
                "explicit_bonus_end_turn": explicit_end,
                "britannia_rules_version": britannia_version,
            }
        )
    if green_city_tribute_rules_version:
        identity_parts[-1]["green_city_tribute_rules_version"] = green_city_tribute_rules_version
    if favour_action_timing_version:
        identity_parts[-1]["favour_action_timing_version"] = favour_action_timing_version
    identity = sha256(json.dumps(identity_parts, separators=(",", ":")).encode("utf-8")).hexdigest()
    if (
        data["htn_sha256"] != digest
        or data["archive_id"] != identity
        or path.relative_to(root).parts != (f"map{board}", f"{count}p", f"{identity}.htn")
    ):
        raise ValueError("The HTN, sidecar and archive identity do not match")
    text = raw.decode("utf-8")
    parsed = parse(text)
    module = parsed.headers.get("Modules")
    header_board = BOARDS.get(parsed.headers.get("Board"))
    if (
        header_board is None
        or header_board[0] != board
        or count not in header_board[1]
        or parsed.headers.get("Players") != str(count)
        or (board != 3 and britannia_version != 0)
    ):
        raise ValueError("The HTN and recorded board or rules version do not match")
    if (
        parsed.profile is not None
        or module not in ("-", "EF")
        or parsed.headers.get("StartSeat", "1") != "1"
    ):
        raise ValueError("Only standard games, optionally with Emperor's Favour, are supported")
    tiles = data["initial_favours"]
    if module == "EF":
        if (
            not isinstance(tiles, list)
            or len(tiles) != count
            or any(tile not in TILE_TYPES for tile in tiles)
            or len(set(tiles)) != count
        ):
            raise ValueError("Invalid recorded Emperor's Favour display")
        tiles = tuple(tiles)
    elif tiles is not None or favour_action_timing_version:
        raise ValueError("A standard game without Emperor's Favour cannot have a Favour display")
    record = ReplayRecord(
        board,
        count,
        seed,
        tuple(trace),
        use_emperors_favour=module == "EF",
        explicit_bonus_end_turn=explicit_end,
        britannia_rules_version=britannia_version,
        green_city_tribute_rules_version=green_city_tribute_rules_version,
        favour_action_timing_version=(
            favour_action_timing_version if module == "EF" else FAVOUR_ACTION_TIMING_VERSION
        ),
    )
    return identity, text, parsed, record, set(humans), tiles
