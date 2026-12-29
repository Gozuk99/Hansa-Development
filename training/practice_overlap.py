"""Keep known evaluation starts and their descendants out of practice."""

import hashlib
import json
from pathlib import Path

from game.persistence import load_game

_FIXED_SUITE = Path(__file__).resolve().parents[1] / "training_data/generated/evaluation"


def _game_origin(game):
    # Turns and save bytes can change while the original setup seed stays the same.
    return game.map_num, len(game.players), game.seed


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _held_out_origins(directory, *, assets=None):
    root = Path(directory).resolve()
    try:
        manifest = root / "manifest.json"
        contents = manifest.read_bytes()
        entries = json.loads(contents)
        if assets is not None:
            assets.append(("manifest.json", hashlib.sha256(contents).hexdigest()))
        if not isinstance(entries, list) or not entries:
            raise ValueError("manifest must list at least one starting position")
        origins = set()
        for entry in entries:
            path = (root / entry["save_file"]).resolve()
            if not path.is_relative_to(root) or path.suffix != ".hansa":
                raise ValueError("manifest points outside its suite or to a non-save file")
            if assets is not None:
                save_digest = _digest(path)
                assets.append((entry["save_file"], save_digest))
                metadata_file = entry.get("metadata_file")
                if metadata_file:
                    metadata_path = (root / metadata_file).resolve()
                    if not metadata_path.is_relative_to(root):
                        raise ValueError("manifest metadata points outside its suite")
                    assets.append((metadata_file, _digest(metadata_path)))
            game = load_game(path, restore_ai_model=False)
            if assets is not None and _digest(path) != save_digest:
                raise ValueError("evaluation save changed while checking it")
            map_num, count, seed = _game_origin(game)
            if type(seed) is not int:
                raise ValueError(f"{path.name} has no verifiable setup seed")
            if (map_num, count) != (entry["map_num"], entry["player_count"]):
                raise ValueError(f"{path.name} does not match its manifest map and player count")
            origins.add((map_num, count, seed))
        if assets is not None and _digest(manifest) != assets[0][1]:
            raise ValueError("evaluation manifest changed while checking it")
        return origins
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot verify held-out suite at {root}: {error}") from error


def verified_holdout(additional_suites=(), *, pin_assets=False):
    """Return known held-out origins and optionally a stable digest of the suite bytes."""
    held_out = set()
    suites = []
    for directory in dict.fromkeys(
        Path(path).resolve() for path in (_FIXED_SUITE, *additional_suites)
    ):
        assets = [] if pin_assets else None
        held_out.update(_held_out_origins(directory, assets=assets))
        if assets is not None and assets not in suites:
            # Separate code worktrees may carry an exact immutable copy of a
            # suite. Verify each directory above, then count identical named
            # asset digests once; different bytes still change the fingerprint.
            suites.append(assets)
    fingerprint = hashlib.sha256(json.dumps(suites).encode()).hexdigest() if pin_assets else None
    return frozenset(held_out), fingerprint


def verify_practice_disjoint(games, additional_suites=(), *, held_out=None):
    """Reject overlap with tracked evaluation and explicitly supplied private suites."""
    if held_out is None:
        held_out, _ = verified_holdout(additional_suites)
    for game in games:
        map_num, count, seed = _game_origin(game)
        if (map_num, count, seed) in held_out:
            raise ValueError(
                f"Map {map_num}, {count} players, seed {seed} belongs to held-out eval. "
                "Use a position from a different game for practice."
            )
