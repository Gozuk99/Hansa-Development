"""Report the starting turn owner's two-action finish from a trusted saved evaluation."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.game_info import GAME_END_SCORE  # noqa: E402
from tools.review_evaluation import replay_record  # noqa: E402
from training.evaluation_records import load_evaluation_record  # noqa: E402


def conversion_result(record, game):
    """Check the actual result, without rewarding a particular route or move."""
    if game.game_end:
        raise ValueError("The starting position is already finished")
    actor = game.current_player
    starting_turn = game.turn_number
    starting_paid = actor.paid_actions_spent_this_turn
    game = replay_record(record, game, emit=None)
    same_turn = game.turn_number == starting_turn and game.current_player is actor
    paid = actor.paid_actions_spent_this_turn - starting_paid if same_turn else None
    if not game.game_end:
        if record["completion_reason"] != "action_limit":
            raise ValueError("An unfinished game cannot count as a completed result")
        winners, triggers, status = [], [], "unfinished"
    else:
        if record["completion_reason"] == "action_limit":
            raise ValueError("Replay finished but was recorded as unfinished")
        winners = record["winner_seats"]
        triggers = []
        if any(player.score >= GAME_END_SCORE for player in game.players):
            triggers.append("score")
        if game.bonus_pool_exhausted_during_claim:
            triggers.append("bonus_markers")
        if game.current_full_cities_count >= game.selected_map.max_full_cities:
            triggers.append("full_cities")
        converted = paid is not None and 0 <= paid <= 2 and winners == [actor.order]
        status = "converted" if converted else "miss"

    return {
        "starting_seat": actor.order,
        "same_turn": same_turn,
        "paid_actions_after_start": paid,
        "status": status,
        "winner_seats": winners,
        "ending_triggers": triggers,
        "completion_reason": record["completion_reason"],
    }


def _read_result(path):
    record, game = load_evaluation_record(path, restore_ai_model=False)
    return record, conversion_result(record, game)


def batch_result(directory):
    paths = sorted(directory.glob("game-*.json.gz"))
    if not paths:
        raise ValueError(f"No evaluation replays found in {directory}")
    games = []
    seen = set()
    counts = dict(converted=0, miss=0, unfinished=0)
    for path in paths:
        record, result = _read_result(path)
        game_number = record["game"]
        if directory.name != f"batch-{record['batch']}" or game_number in seen:
            raise ValueError(f"{path.name}: wrong batch or duplicate game number")
        seen.add(game_number)
        counts[result["status"]] += 1
        games.append({"record": path.name, **result})
    completed = counts["converted"] + counts["miss"]
    return {
        "archived_games": len(games),
        "completed_games": completed,
        "converted": counts["converted"],
        "misses": counts["miss"],
        "unfinished_games": counts["unfinished"],
        "conversion_rate_among_completed": counts["converted"] / completed if completed else None,
        "games": games,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Paid actions are counted after the saved position, or omitted if the turn changed. "
            "This reports one observed finish, not whether the start offered a forced win."
        ),
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("record", nargs="?", type=Path, help="Trusted local game-*.json.gz")
    inputs.add_argument("--batch", type=Path, help="Trusted local batch-N replay folder")
    args = parser.parse_args(argv)
    with redirect_stdout(io.StringIO()):
        result = (
            batch_result(args.batch) if args.batch is not None else _read_result(args.record)[1]
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
