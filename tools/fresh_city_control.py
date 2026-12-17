"""Count winner-controlled cities from one trusted, completed fresh-game archive batch."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.review_evaluation import replay_record  # noqa: E402
from training.evaluation_records import load_evaluation_record  # noqa: E402


def count_winner_city_control(batch, map_num, player_count):
    """Return one numerator per city and one completed-game denominator."""
    batch = Path(batch)
    paths = sorted(batch.glob("game-*.json.gz"))
    if not paths:
        raise ValueError("Specify one batch directory containing evaluation records")

    seen = set()
    city_counts = Counter()
    for path in paths:
        record, game = load_evaluation_record(path)
        if batch.name != f"batch-{record['batch']}":
            raise ValueError(f"Evaluation record is in the wrong batch: {path.name}")
        if record["run"] != "evaluation_fresh" or record["completion_reason"] == "action_limit":
            continue
        if record["map"] != map_num or record["player_count"] != player_count:
            continue
        if (game.map_num, len(game.players), game.turn_number) != (map_num, player_count, 1):
            raise ValueError(f"Fresh record does not match its starting save: {path.name}")
        if record["game"] in seen:
            raise ValueError(f"Duplicate evaluation game {record['game']} in {batch.name}")

        replay_record(record, game, emit=None)
        winners = set(game.end_the_game())
        seen.add(record["game"])
        for city in game.selected_map.cities:
            city_counts[city.name] += int(city.determine_controller() in winners)

    return {
        "map": map_num,
        "player_count": player_count,
        "matched_games": len(seen),
        "winner_controlled_games": dict(sorted(city_counts.items())),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Trusted local batch-N directory")
    parser.add_argument("--map", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--players", type=int, choices=(3, 4, 5), required=True)
    args = parser.parse_args(argv)
    try:
        result = count_winner_city_control(args.batch, args.map, args.players)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cannot count fresh city control: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
