"""Versioned, exact snapshots for trusted local Hansa save files."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pickle
import tempfile
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

from game.action_schema import action_schema_metadata, validate_action_schema_metadata
from game.game_info import Game
from game.green_city_rules import historical_green_city_overflow
from game.game_runner import clear_favour_replay_timing
from game.loaded_state_validation import validate_loaded_game

SAVE_FORMAT = "hansa-exact-game"
SAVE_FORMAT_VERSION = 1
SAVE_EXTENSION = ".hansa"


class SaveGameError(ValueError):
    """Raised when a saved game is invalid or incompatible."""


class _LegacyPlayerBoard:
    """Load-only target for player-board layout stored by older saves."""


_SAFE_GLOBALS = {
    ("builtins", "bytearray"),
    ("builtins", "complex"),
    ("builtins", "frozenset"),
    ("builtins", "set"),
    ("builtins", "slice"),
    ("collections", "deque"),
    ("random", "Random"),
    ("pygame.rect", "Rect"),
}
_PROJECT_MODULE_PREFIXES = ("game.", "map_data.", "player_info.")


class _GameSavePickler(pickle.Pickler):
    def persistent_id(self, obj):
        object_type = type(obj)
        if object_type.__module__ == "ai.ai_model" and object_type.__name__ == "HansaNN":
            return ("external_ai_model",)
        return None

    def reducer_override(self, obj):
        if isinstance(obj, Enum):
            return type(obj), (obj.value,)
        return NotImplemented


class _GameSaveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("player_info.player_attributes", "PlayerBoard"):
            return _LegacyPlayerBoard
        if (module, name) in _SAFE_GLOBALS or module.startswith(_PROJECT_MODULE_PREFIXES):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Save file references forbidden type {module}.{name}")

    def persistent_load(self, persistent_id):
        if persistent_id == ("external_ai_model",):
            return
        raise pickle.UnpicklingError("Save file contains an unknown external reference")


def _serialize_snapshot(game, controller_rng_state, *, desktop_htn=None) -> bytes:
    output = io.BytesIO()
    payload = {"game": game, "controller_rng_state": controller_rng_state}
    if desktop_htn is not None:
        payload["desktop_htn"] = desktop_htn
    _GameSavePickler(output, protocol=pickle.HIGHEST_PROTOCOL).dump(payload)
    return output.getvalue()


def _deserialize_snapshot(payload: bytes):
    return _GameSaveUnpickler(io.BytesIO(payload)).load()


def _restore_office_printed_privileges(game: Game) -> None:
    """Backfill immutable printed office data absent from older exact saves."""
    if all(
        hasattr(office, "printed_privilege")
        for city in game.selected_map.cities
        for office in city.offices
    ):
        return

    template = Game(game.map_num, len(game.players), seed=game.seed).selected_map
    template_cities = {city.name: city for city in template.cities}
    for city in game.selected_map.cities:
        printed = iter(template_cities[city.name].offices)
        for office in city.offices:
            if office.place_adjacent_office:
                office.printed_privilege = None
            else:
                template_office = next(printed, None)
                office.printed_privilege = (
                    template_office.printed_privilege if template_office else "WHITE"
                )


def _remove_legacy_player_state(game: Game) -> None:
    for player in game.players:
        if hasattr(player, "hansa_nn"):
            del player.hansa_nn
        if hasattr(player, "reward"):
            del player.reward
        if hasattr(player, "reward_structure"):
            del player.reward_structure
        if hasattr(player, "board"):
            del player.board
        # Older saves stored the second Bank level with the incorrect capacity.
        if player.bank == 4:
            player.bank = 5
        player.consecutive_paid_move_actions = getattr(player, "consecutive_paid_move_actions", 0)
        player.paid_actions_spent_this_turn = getattr(player, "paid_actions_spent_this_turn", 0)
        player.paid_move_actions_spent_this_turn = getattr(
            player, "paid_move_actions_spent_this_turn", 0
        )
        player.pending_move_claim_route_slots = getattr(
            player, "pending_move_claim_route_slots", frozenset()
        )
        player.rewarded_move_focus_route_slots = getattr(
            player, "rewarded_move_focus_route_slots", frozenset()
        )
        player.visible_move_claim_route_slots = getattr(
            player, "visible_move_claim_route_slots", frozenset()
        )
        player.visible_move_focus_route_slots = getattr(
            player, "visible_move_focus_route_slots", frozenset()
        )


def default_save_directory() -> Path:
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "Hansa Teutonica" / "saves"
    return Path.home() / ".local" / "share" / "hansa-teutonica" / "saves"


def suggested_save_name(game: Game) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"hansa-map{game.map_num}-turn{game.turn_number}-{timestamp}{SAVE_EXTENSION}"


def _position_summary(game: Game) -> dict[str, object]:
    return {
        "map_num": game.map_num,
        "player_count": len(game.players),
        "turn_number": game.turn_number,
        "round_number": game.round_number,
        "current_player_index": game.current_player_index,
        "turn_phase": game.turn_phase.value,
        "game_end": game.game_end,
        "explicit_bonus_end_turn": getattr(game, "explicit_bonus_end_turn", False),
        "britannia_rules_version": getattr(game, "britannia_rules_version", 0),
        "green_city_tribute_rules_version": getattr(game, "green_city_tribute_rules_version", 0),
    }


def _metadata(game: Game, payload_hash: str) -> dict[str, object]:
    return {
        "save_format": SAVE_FORMAT,
        "save_format_version": SAVE_FORMAT_VERSION,
        **action_schema_metadata(),
        "created_at": datetime.now(UTC).isoformat(),
        **_position_summary(game),
        "payload_sha256": payload_hash,
    }


def save_game(
    game: Game,
    filename: str | Path,
    *,
    controller_rng_state=None,
    desktop_htn=None,
) -> Path:
    """Atomically save the complete engine object to a trusted local file."""
    try:
        validate_loaded_game(game)
    except Exception as error:
        raise SaveGameError(f"Cannot save invalid game state: {error}") from error
    if game.map_num == 3 and game.game_end and getattr(game, "britannia_rules_version", 0) == 0:
        raise SaveGameError("Historical Britannia results are read-only")
    target = Path(filename)
    if target.suffix.lower() != SAVE_EXTENSION:
        target = target.with_suffix(SAVE_EXTENSION)
    target.parent.mkdir(parents=True, exist_ok=True)

    try:
        payload = _serialize_snapshot(game, controller_rng_state, desktop_htn=desktop_htn)
    except (pickle.PickleError, TypeError, AttributeError) as error:
        raise SaveGameError(f"Could not serialize game state: {error}") from error
    payload_hash = hashlib.sha256(payload).hexdigest()
    document = {
        "metadata": _metadata(game, payload_hash),
        "payload": base64.b64encode(payload).decode("ascii"),
    }

    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_name = Path(temporary.name)
            json.dump(document, temporary, indent=2)
            temporary.flush()
        temporary_name.replace(target)
    finally:
        if temporary_name is not None and temporary_name.exists():
            temporary_name.unlink()
    return target


def load_game(
    filename: str | Path,
    *,
    restore_ai_model: bool = True,
    restore_desktop_htn: bool = False,
    expected_payload_sha256: str | None = None,
    allow_legacy_terminal_review: bool = False,
) -> Game:
    """Load an exact game snapshot created by :func:`save_game`.

    Save files contain Python object data and must only be opened when they
    were created locally or came from a trusted source.
    """
    source = Path(filename)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        RecursionError,
    ) as error:
        raise SaveGameError(f"Could not read saved game: {error}") from error
    if not isinstance(document, dict):
        raise SaveGameError("Saved game must contain a JSON object")
    metadata = document.get("metadata")
    encoded_payload = document.get("payload")
    if not isinstance(metadata, dict):
        raise SaveGameError("Saved game metadata must be a JSON object")
    if not isinstance(encoded_payload, str):
        raise SaveGameError("Saved game payload must be text")

    if metadata.get("save_format") != SAVE_FORMAT:
        raise SaveGameError("This is not a Hansa exact-game save file")
    if metadata.get("save_format_version") != SAVE_FORMAT_VERSION:
        raise SaveGameError(
            "Saved game uses an incompatible save format: "
            f"{metadata.get('save_format_version')!r}; expected {SAVE_FORMAT_VERSION}"
        )
    try:
        validate_action_schema_metadata(metadata, "Saved game")
    except ValueError as error:
        raise SaveGameError(str(error)) from error

    try:
        payload = base64.b64decode(encoded_payload, validate=True)
    except (ValueError, TypeError) as error:
        raise SaveGameError("Saved game payload is not valid") from error
    actual_hash = hashlib.sha256(payload).hexdigest()
    if actual_hash != metadata.get("payload_sha256"):
        raise SaveGameError("Saved game is damaged or has been modified")
    if expected_payload_sha256 is not None and actual_hash != expected_payload_sha256:
        raise SaveGameError("Saved game does not match the expected position")

    try:
        restored = _deserialize_snapshot(payload)
    except Exception as error:
        raise SaveGameError(f"Could not restore saved game: {error}") from error
    if not isinstance(restored, dict) or not isinstance(restored.get("game"), Game):
        raise SaveGameError("Saved payload does not contain a Hansa game")
    game = restored["game"]
    clear_favour_replay_timing(game)
    game.explicit_bonus_end_turn = getattr(game, "explicit_bonus_end_turn", False)
    game.britannia_rules_version = getattr(game, "britannia_rules_version", 0)
    game.green_city_tribute_rules_version = getattr(game, "green_city_tribute_rules_version", 0)
    if (
        type(game.green_city_tribute_rules_version) is not int
        or game.green_city_tribute_rules_version not in (0, 1, 2)
        or (game.map_num != 2 and game.green_city_tribute_rules_version)
    ):
        raise SaveGameError("Saved game contains an invalid Green-city Tribute rules version")
    if type(game.britannia_rules_version) is not int or game.britannia_rules_version not in (0, 1):
        raise SaveGameError("Saved game contains an invalid Britannia rules version")
    if type(game.explicit_bonus_end_turn) is not bool:
        raise SaveGameError("Saved game contains an invalid bonus end-turn mode")
    _remove_legacy_player_state(game)
    _restore_office_printed_privileges(game)
    if not hasattr(game, "normal_move_pre_board_snapshot"):
        game.normal_move_pre_board_snapshot = None
    game._saved_controller_rng_state = restored.get("controller_rng_state")
    vars(game).pop("_saved_desktop_htn", None)
    if restore_desktop_htn and "desktop_htn" in restored:
        game._saved_desktop_htn = restored["desktop_htn"]
    try:
        validate_loaded_game(game)
    except Exception as error:
        raise SaveGameError(f"Saved game contains invalid engine state: {error}") from error

    expected = _position_summary(game)
    if "explicit_bonus_end_turn" not in metadata:
        expected.pop("explicit_bonus_end_turn")
    elif type(metadata["explicit_bonus_end_turn"]) is not bool:
        raise SaveGameError("Saved game contains an invalid bonus end-turn summary")
    if "britannia_rules_version" not in metadata:
        expected.pop("britannia_rules_version")
    elif type(metadata["britannia_rules_version"]) is not int:
        raise SaveGameError("Saved game contains an invalid Britannia rules summary")
    if (
        "green_city_tribute_rules_version" not in metadata
        and not game.green_city_tribute_rules_version
    ):
        expected.pop("green_city_tribute_rules_version")
    elif type(metadata.get("green_city_tribute_rules_version")) is not int:
        raise SaveGameError("Saved game contains an invalid Green-city Tribute rules summary")
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise SaveGameError(
            "Saved-game summary does not match its engine state: " + ", ".join(mismatches)
        )
    if game.map_num == 3 and game.game_end and game.britannia_rules_version == 0:
        if not allow_legacy_terminal_review:
            raise SaveGameError("Historical Britannia results require read-only review")
        vars(game).pop("_saved_desktop_htn", None)
        game.ai_model = None
        return game
    if historical_green_city_overflow(game):
        game.ai_model = None
        return game
    configuration = getattr(game, "configuration", None)
    if configuration is not None and restore_ai_model:
        try:
            game.ai_model = configuration._load_ai_model() if configuration.has_ai_players else None
        except Exception as error:
            raise SaveGameError(f"Could not restore AI model: {error}") from error
    return game
