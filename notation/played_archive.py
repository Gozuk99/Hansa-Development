"""Archive an already verified desktop export and its local seat provenance."""

import json
from hashlib import sha256
from pathlib import Path

from game.action_schema import TILE_TYPES, action_schema_metadata
from notation.export_file import write_htn
from notation.recorded_action import valid_recorded_action
from training.practice_positions import PRACTICE_ROOT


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
    root=None,
):
    """Save one trusted completed export; an HTN exists only after matching provenance."""
    if map_num not in (1, 2, 3) or player_count not in (3, 4, 5):
        raise ValueError("Choose a supported map and player count")
    if type(britannia_rules_version) is not int or britannia_rules_version not in (0, 1):
        raise ValueError("The learning archive needs a valid Britannia rules version")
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
    digest = sha256(text.encode("utf-8")).hexdigest()
    # Portable HTN may normalize the exact interaction order or omit the setup seed.
    # Keep genuinely distinct histories, but don't key on attribution.
    identity_parts = [digest, setup_seed, action_trace]
    if explicit_bonus_end_turn or britannia_rules_version:
        identity_parts.append(
            {
                "explicit_bonus_end_turn": explicit_bonus_end_turn,
                "britannia_rules_version": britannia_rules_version,
            }
        )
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
    if explicit_bonus_end_turn or britannia_rules_version:
        provenance["explicit_bonus_end_turn"] = explicit_bonus_end_turn
        provenance["britannia_rules_version"] = britannia_rules_version
    folder.mkdir(parents=True, exist_ok=True)
    # If publication stops midway, retrying the same game recovers the identical
    # provenance; a future reader must pair HTN bytes with this SHA-bound record.
    _require_compatible(path, text)
    _write_once(path.with_suffix(".json"), json.dumps(provenance, indent=2) + "\n")
    _write_once(path, text)
    return path
