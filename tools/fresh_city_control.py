"""Count winner-controlled cities from one trusted fresh-game archive batch.

Provide batch-N with its sibling starts/ directory. Curriculum and incomplete
games are excluded. Mission assignments are never filters or reported fields.
Public tiles and visible route markers come from the exact archived starting
save, before replay. Marker layouts use zero-based route slots within the
selected map. The archive has no model hash; use one known batch and do not
treat counts as proof of model improvement.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.action_schema import TILE_TYPES  # noqa: E402
from map_data.constants import MAX_ROUTES, STARTING_BONUS_MARKER_TYPES  # noqa: E402
from tools.review_evaluation import _replay_loaded_evaluation  # noqa: E402
from training.evaluation_records import load_evaluation_record  # noqa: E402


def _marker_option(value):
    slot, separator, marker = value.partition("=")
    if (
        not separator
        or not slot.isascii()
        or not slot.isdecimal()
        or marker not in STARTING_BONUS_MARKER_TYPES
    ):
        raise argparse.ArgumentTypeError("Use ROUTE_SLOT=TYPE from a reported marker layout")
    if not 0 <= int(slot) < MAX_ROUTES:
        raise argparse.ArgumentTypeError("Starting marker route slot is outside the action schema")
    return int(slot), marker


def _marker_labels(layout):
    return [f"{slot}={marker}" for slot, marker in layout]


def count_winner_city_control(
    batch, map_num, player_count, *, starting_tiles=None, starting_markers=None
):
    """Return one numerator per city and one completed-game denominator."""
    tiles = None if starting_tiles is None else sorted(starting_tiles)
    if tiles and (
        len(tiles) != player_count
        or len(set(tiles)) != len(tiles)
        or any(tile not in TILE_TYPES for tile in tiles)
    ):
        raise ValueError(
            "Specify the complete starting tile pool with one distinct tile per player"
        )
    markers = None if starting_markers is None else tuple(sorted(starting_markers))
    if markers is not None and (
        len(markers) != len(STARTING_BONUS_MARKER_TYPES)
        or {name for _, name in markers} != set(STARTING_BONUS_MARKER_TYPES)
        or len({slot for slot, _ in markers}) != len(markers)
        or any(not 0 <= slot < MAX_ROUTES for slot, _ in markers)
    ):
        raise ValueError("Specify all three distinct starting marker types and route slots")
    batch = Path(batch)
    paths = sorted(batch.glob("game-*.json.gz"))
    if not paths:
        raise ValueError("Specify one batch directory containing evaluation records")

    seen = set()
    city_counts = Counter()
    marker_cohorts = Counter()
    matched_games = 0
    suite_version = None
    for path in paths:
        record, game = load_evaluation_record(path, restore_ai_model=False)
        if batch.name != f"batch-{record['batch']}":
            raise ValueError(f"Evaluation record is in the wrong batch: {path.name}")
        if record["run"] != "evaluation_fresh" or record["completion_reason"] in {
            "action_limit",
            "engine_dead_end",
            "no_replacement_route",
        }:
            continue
        if record["map"] != map_num or record["player_count"] != player_count:
            continue
        if (game.map_num, len(game.players), game.turn_number) != (map_num, player_count, 1):
            raise ValueError(f"Fresh record does not match its starting save: {path.name}")
        if record["game"] in seen:
            raise ValueError(f"Duplicate evaluation game {record['game']} in {batch.name}")

        seen.add(record["game"])
        if suite_version is None:
            suite_version = record["suite_version"]
        elif suite_version != record["suite_version"]:
            raise ValueError("Evaluation batch contains multiple suite versions")
        if tiles is not None and (
            game.use_emperors_favour != bool(tiles) or sorted(game.tile_pool) != tiles
        ):
            continue

        layout = tuple(
            (slot, route.bonus_marker.type)
            for slot, route in enumerate(game.selected_map.routes)
            if route.bonus_marker is not None
        )
        if markers is not None and layout != markers:
            continue

        _replay_loaded_evaluation(record, game, emit=None)
        winners = set(game.end_the_game())
        marker_cohorts[layout] += 1
        matched_games += 1
        for city in game.selected_map.cities:
            city_counts[city.name] += int(city.determine_controller() in winners)

    return {
        "map": map_num,
        "player_count": player_count,
        "batch": batch.name,
        "suite_version": suite_version,
        "starting_tiles": tiles,
        "starting_markers": None if markers is None else _marker_labels(markers),
        "marker_layout_cohorts": [
            {"markers": _marker_labels(layout), "matched_games": count}
            for layout, count in sorted(marker_cohorts.items())
        ],
        "matched_games": matched_games,
        "winner_controlled_games": dict(sorted(city_counts.items())),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Trusted local batch-N directory")
    parser.add_argument("--map", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--players", type=int, choices=(3, 4, 5), required=True)
    tiles = parser.add_mutually_exclusive_group()
    tiles.add_argument(
        "--tile",
        action="append",
        choices=TILE_TYPES,
        help="Repeat for each tile in the exact starting pool; omit to match any pool",
    )
    tiles.add_argument("--tiles-off", action="store_true", help="Match the tile module off")
    parser.add_argument(
        "--marker",
        action="append",
        type=_marker_option,
        metavar="ROUTE_SLOT=TYPE",
        help="Repeat for all three markers from a reported layout; omit to match any layout",
    )
    args = parser.parse_args(argv)
    try:
        result = count_winner_city_control(
            args.batch,
            args.map,
            args.players,
            starting_tiles=[] if args.tiles_off else args.tile,
            starting_markers=args.marker,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cannot count fresh city control: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
