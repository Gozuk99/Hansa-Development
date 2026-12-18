"""Keep known evaluation starts and their descendants out of practice."""

import json
from pathlib import Path

from game.persistence import load_game

_FIXED_SUITE = Path(__file__).resolve().parents[1] / "training_data/generated/evaluation"


def _game_origin(game):
    # Turns and save bytes can change while the original setup seed stays the same.
    return game.map_num, len(game.players), game.seed


def _held_out_origins(directory):
    root = Path(directory).resolve()
    try:
        entries = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not entries:
            raise ValueError("manifest must list at least one starting position")
        origins = set()
        for entry in entries:
            path = (root / entry["save_file"]).resolve()
            if not path.is_relative_to(root) or path.suffix != ".hansa":
                raise ValueError("manifest points outside its suite or to a non-save file")
            game = load_game(path, restore_ai_model=False)
            map_num, count, seed = _game_origin(game)
            if type(seed) is not int:
                raise ValueError(f"{path.name} has no verifiable setup seed")
            if (map_num, count) != (entry["map_num"], entry["player_count"]):
                raise ValueError(f"{path.name} does not match its manifest map and player count")
            origins.add((map_num, count, seed))
        return origins
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot verify held-out suite at {root}: {error}") from error


def verify_practice_disjoint(games, additional_suites=()):
    """Reject overlap with tracked evaluation and explicitly supplied private suites."""
    held_out = set()
    for directory in dict.fromkeys((_FIXED_SUITE, *map(Path, additional_suites))):
        held_out.update(_held_out_origins(directory))
    for game in games:
        map_num, count, seed = _game_origin(game)
        if (map_num, count, seed) in held_out:
            raise ValueError(
                f"Map {map_num}, {count} players, seed {seed} belongs to held-out eval. "
                "Use a position from a different game for practice."
            )
