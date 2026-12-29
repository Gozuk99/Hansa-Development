"""Trusted local practice snapshots, separate from regular saves and evaluation."""

import json
import os
import re
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from game.persistence import _serialize_snapshot, load_game, save_game
from game.green_city_rules import green_city_overflow
from game.turn_state import TurnPhase

_GENERATED = Path(__file__).resolve().parents[1] / "training_data" / "generated"
PRACTICE_ROOT = _GENERATED / "training"
PRACTICE_STAGES = ("fresh", "early", "mid", "late", "end")
_SOURCES = ("manual", "close_calls", "upgrade_claims", "move_claims", "near_term_wins")
_FORMAT = "hansa-practice-v1"


class RetiredPracticePositionError(ValueError):
    """An exact practice position has already been retired."""


def message_neutral_position_key(game):
    """Compare loaded engine state and both RNGs, ignoring only message settings."""
    quiet = deepcopy(game)
    quiet.set_interactive_errors(False)
    # Missing public history in a legacy save has the same meaning as empty
    # history. Preserve existing mixed-batch position hashes for those saves.
    for player in quiet.players:
        for field in ("visible_move_claim_route_slots", "visible_move_focus_route_slots"):
            if not getattr(player, field, ()):
                vars(player).pop(field, None)
    payload = _serialize_snapshot(quiet, getattr(quiet, "_saved_controller_rng_state", None))
    return sha256(payload).hexdigest()


def _root(root):
    path = Path(root if root is not None else PRACTICE_ROOT).absolute()
    _require_unlinked(path)
    return path.resolve()


def _require_unlinked(path):
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("Practice paths must not contain symbolic links")


def _active_path(path, root):
    path = Path(path).absolute()
    _require_unlinked(path)
    path = path.resolve()
    try:
        source, map_dir, seats_dir, name = path.relative_to(root).parts
    except ValueError as error:
        raise ValueError(
            "Choose an active practice position inside the training library"
        ) from error
    if (
        source not in _SOURCES
        or map_dir not in ("map1", "map2", "map3")
        or seats_dir not in ("3p", "4p", "5p")
        or not path.is_file()
        or not re.fullmatch(r"(fresh|early|mid|late|end)-[0-9a-f]{64}\.hansa", name)
    ):
        raise ValueError("Choose a managed active practice snapshot")
    return path


def _document(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("metadata"), dict):
        raise ValueError("Invalid practice position document")
    return document


def _settings(game):
    configuration = getattr(game, "configuration", None)
    # The exact snapshot remains authoritative; this data is a readable filter.
    return {
        "configuration": json.loads(json.dumps(asdict(configuration))) if configuration else None,
        "seed": game.seed,
        "mission_cards": game.use_mission_cards,
        "tiles": game.use_emperors_favour,
        "promo_markers": configuration.use_promo_markers if configuration else None,
    }


def _require_playable(game):
    if green_city_overflow(game):
        raise ValueError("Historical green-city position exceeds the ten-office training limit")
    if game.game_end or game.turn_phase is not TurnPhase.ACTIONS:
        raise ValueError("Save a practice position during a playable turn, not during a response")


def _target(root, game, source, stage, digest):
    return (
        root / source / f"map{game.map_num}" / f"{len(game.players)}p" / f"{stage}-{digest}.hansa"
    )


def _require_not_retired(root, game, source, stages, digest):
    retired_root = root / "retired"
    found = False
    for stage in stages:
        retired = _target(retired_root, game, source, stage, digest)
        _require_unlinked(retired)
        if retired.exists():
            # Validate the tombstone itself without performing the eligibility check again.
            _load_practice_position(retired, retired_root)
            found = True
    if found:
        raise RetiredPracticePositionError("This exact practice position was retired")


def _publish(document, game, *, source, stage, root, discovery=None):
    _require_playable(game)
    if stage not in PRACTICE_STAGES:
        raise ValueError("Choose a practice stage: fresh, early, mid, late, or end")
    digest = document["metadata"].get("payload_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid practice position digest")
    target = _target(root, game, source, stage, digest)
    _require_unlinked(target)
    # A close call is the saved payload, not its stage label. A resolved AI
    # position must not return if the original save is captured under another stage.
    retired_stages = PRACTICE_STAGES if source == "close_calls" else (stage,)
    _require_not_retired(root, game, source, retired_stages, digest)
    document["practice"] = {
        "format": _FORMAT,
        "source": source,
        "stage": stage,
        "map_num": game.map_num,
        "player_count": len(game.players),
        "settings": _settings(game),
        "payload_sha256": digest,
    }
    if discovery is not None:
        document["practice"]["discovery"] = discovery
    # Finish the document before creating the first library folder. A hard link
    # publishes atomically without replacing another writer's prior snapshot.
    encoded = json.dumps(document, indent=2, allow_nan=False) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".practice-", dir=target.parent) as directory:
        temporary = Path(directory) / "position.hansa"
        temporary.write_text(encoded, encoding="utf-8")
        try:
            os.link(temporary, target)
        except FileExistsError:
            load_practice_position(target, root=root)
            return target, False
    return target, True


def save_practice_position(game, *, stage, root=None, controller_rng_state=None):
    """Capture a manually selected exact board without moving its ordinary save."""
    return _save_practice_snapshot(
        game, source="manual", stage=stage, root=root, controller_rng_state=controller_rng_state
    )


def save_upgrade_practice_position(game, *, claim, root=None):
    """Save a generated upgrade-claim example outside existing practice pools."""
    return _save_practice_snapshot(
        game, source="upgrade_claims", stage="mid", root=root, discovery=claim
    )


def save_move_claim_practice_position(game, *, stage, discovery, root=None):
    """Save a generated Move→Claim example outside the default practice pool."""
    return _save_practice_snapshot(
        game, source="move_claims", stage=stage, root=root, discovery=discovery
    )


def save_near_term_win_practice_position(game, *, discovery, root=None):
    """Save a reviewed endgame witness outside the existing selectable practice pools."""
    return _save_practice_snapshot(
        game, source="near_term_wins", stage="end", root=root, discovery=discovery
    )


def _save_practice_snapshot(
    game, *, source, stage, root, controller_rng_state=None, discovery=None
):
    _require_playable(game)
    if stage not in PRACTICE_STAGES:
        raise ValueError("Choose a practice stage: fresh, early, mid, late, or end")
    with TemporaryDirectory(prefix="hansa-practice-save-") as directory:
        snapshot = save_game(
            game, Path(directory) / "position.hansa", controller_rng_state=controller_rng_state
        )
        target, _ = _publish(
            _document(snapshot),
            game,
            source=source,
            stage=stage,
            root=_root(root),
            discovery=discovery,
        )
        return target


def _read_metadata(path, root):
    path = _active_path(path, root)
    document = _document(path)
    metadata = document.get("practice")
    if not isinstance(metadata, dict) or metadata.get("format") != _FORMAT:
        raise ValueError("Snapshot lacks practice provenance")
    stage, digest = metadata.get("stage"), metadata.get("payload_sha256")
    source, map_dir, seats_dir, _ = path.relative_to(root).parts
    if (
        metadata.get("source") != source
        or stage not in PRACTICE_STAGES
        or not isinstance(digest, str)
        or path.name != f"{stage}-{digest}.hansa"
        or digest != document["metadata"].get("payload_sha256")
        or map_dir != f"map{metadata.get('map_num')}"
        or seats_dir != f"{metadata.get('player_count')}p"
        or not isinstance(metadata.get("settings"), dict)
    ):
        raise ValueError("Practice position metadata does not match its file")
    return path, metadata


def practice_position_metadata(path, *, root=None):
    """Read index metadata only; load and verify the board before using it."""
    return _read_metadata(path, _root(root))[1]


def load_practice_position(path, *, root=None):
    """Load a trusted active practice snapshot and verify its readable metadata."""
    root = _root(root)
    game, metadata = _load_practice_position(path, root)
    if metadata["source"] == "close_calls":
        _require_not_retired(root, game, "close_calls", PRACTICE_STAGES, metadata["payload_sha256"])
    return game, metadata


def _load_practice_position(path, root):
    path, metadata = _read_metadata(path, root)
    source, stage, digest = (metadata[key] for key in ("source", "stage", "payload_sha256"))
    game = load_game(path, restore_ai_model=False, expected_payload_sha256=digest)
    _require_playable(game)
    if (
        path != _target(root, game, source, stage, digest)
        or metadata.get("map_num") != game.map_num
        or metadata.get("player_count") != len(game.players)
        or metadata.get("settings") != _settings(game)
    ):
        raise ValueError("Practice position settings do not match the saved board")
    return game, metadata


def retire_practice_position(path, *, root=None):
    """Remove one trusted position from active discovery, without deleting its data."""
    root = _root(root)
    path = _active_path(path, root)
    try:
        load_practice_position(path, root=root)
    except RetiredPracticePositionError:
        # Explicit retirement may move an older stage alias that is already ineligible.
        _load_practice_position(path, root)
    target = root / "retired" / path.relative_to(root)
    _require_unlinked(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(path, target)
    try:
        path.unlink()
    except OSError:
        with suppress(OSError):
            target.unlink()
        raise
    return target


def trusted_close_call_input(path, *, root=None):
    """Vet an explicitly selected non-evaluation exact save, before scoring."""
    path = Path(path).absolute()
    _require_unlinked(path)
    path = path.resolve()
    if path.is_relative_to(_GENERATED / "evaluation"):
        raise ValueError("Evaluation positions are not eligible for practice")
    if path.suffix.lower() != ".hansa" or not path.is_file():
        raise ValueError("Choose one trusted local .hansa snapshot")
    sidecar = path.with_name("capture.json")
    _require_unlinked(sidecar)
    if sidecar.exists():
        provenance = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(provenance, dict) or "source_evaluation" in provenance:
            raise ValueError("Evaluation or unverified capture provenance is not eligible")
    root = _root(root)
    document = _document(path)
    if "source_evaluation" in document or "source_evaluation" in document["metadata"]:
        raise ValueError("Evaluation positions are not eligible for practice")
    if path.is_relative_to(root) or "practice" in document:
        game, metadata = load_practice_position(path, root=root)
        if metadata["source"] != "manual":
            raise ValueError("An existing close call cannot be collected as a new practice source")
    else:
        digest = document["metadata"].get("payload_sha256")
        if not isinstance(digest, str):
            raise ValueError("Practice source requires an exact save payload digest")
        game = load_game(path, restore_ai_model=False, expected_payload_sha256=digest)
    _require_playable(game)
    return game, document


def save_close_call_practice(game, document, *, stage, discovery, root=None):
    """Publish bytes from a vetted non-evaluation input; caller verifies holdout."""
    if "source_evaluation" in document or "source_evaluation" in document.get("metadata", {}):
        raise ValueError("Evaluation positions are not eligible for practice")
    return _publish(
        document, game, source="close_calls", stage=stage, root=_root(root), discovery=discovery
    )
