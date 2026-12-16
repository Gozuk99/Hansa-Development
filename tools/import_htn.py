"""Replay an HTN game or check a directory of records. No online or training actions."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.action_codec import DEFAULT_ACTION_CODEC
from game.structured_actions import PostInteraction, RouteInteraction
from notation.htn import HTNError, parse
from notation.replay import replay
from notation.setup import board_addresses
from tools.review_evaluation import describe_choice, suggestions


def choice_label(result, index):
    """Report external seats and addresses even when the local route runs backwards."""
    game = result.game
    action = DEFAULT_ACTION_CODEC.decode(index)
    label = describe_choice(game, index)
    routes, posts = board_addresses(game)
    if isinstance(action, PostInteraction):
        address = next(addr for addr, slot in posts.items() if slot == action.post_slot)
        _, post = game.post_context(action.post_slot)
        if label.startswith("Displace seat"):
            label = f"Displace seat {result.seat(post.owner.order - 1)} with {action.shape.value}"
        else:
            label = label.rsplit(" ", 1)[0]
        return f"{label} {address}"
    if isinstance(action, RouteInteraction):
        code = next(key for key, slot in routes.items() if slot == action.route_slot)
        return f"{code}: {label}"
    return label


def report(result, top, model_path):
    game = result.game
    if game.game_end:
        scores = sorted((result.seat(i), p.final_score) for i, p in enumerate(game.players))
        print("Game over. Scores: " + ", ".join(f"seat {s}: {score}" for s, score in scores))
        print("Winners:", [result.seat(p.order - 1) for p in game.end_the_game()])
        return
    remaining = game.current_player.actions_remaining
    print(
        f"Turn {game.turn_number}, active seat {result.seat(game.active_player)}, "
        f"{game.turn_phase.value}, {remaining} action{'s' if remaining != 1 else ''} left for "
        f"seat {result.seat(game.current_player_index)}"
    )
    if top:
        if not model_path.is_file():
            raise HTNError(f"Missing model: {model_path}")
        from ai.ai_model import HansaNN

        for group, score in suggestions(game, HansaNN(model_file=model_path), top):
            print(f"  Q {score:.3f}: {choice_label(result, group[0])}")


def check_corpus(directory, missions):
    files = sorted(directory.glob("*.htn"))
    if not files:
        raise HTNError("No .htn files in directory")
    parsed = finished = ok = 0
    for path in files:
        try:
            record = parse(path.read_text(encoding="utf-8"))
            parsed += 1
            result = replay(record, missions=missions)
            finished += int(result.game.game_end)
            ok += 1
            print(path.name, "game over" if result.game.game_end else "in progress")
        except (HTNError, OSError, UnicodeError) as error:
            print(f"{path.name}: {error}")
    print(
        f"{len(files)} files: {parsed} parsed, {ok} replayed, {finished} reached game end, "
        f"{len(files) - ok} blocked"
    )
    return int(ok != len(files))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="UTF-8 .htn file, directory of .htn files, or - for stdin")
    parser.add_argument("--through-turn", type=int, help="Replay through this turn (0 = setup)")
    parser.add_argument(
        "--top", type=int, default=0, help="Rank N next legal choices without playing"
    )
    parser.add_argument("--model", type=Path, default=ROOT / "hansa_nn_model.pth")
    parser.add_argument("--missions", type=Path, help="Confirmed mission ID to city names JSON")
    args = parser.parse_args(argv)
    if args.top < 0:
        parser.error("--top must be nonnegative")
    try:
        missions = None
        if args.missions:
            missions = json.loads(args.missions.read_text(encoding="utf-8"))
            if not isinstance(missions, dict):
                raise HTNError("Mission mapping must be a JSON object")
        if args.source == "-":
            text = sys.stdin.buffer.read().decode("utf-8")
        else:
            path = Path(args.source)
            if path.is_dir():
                if args.top or args.through_turn is not None:
                    parser.error("Choose a single game for analysis")
                return check_corpus(path, missions)
            text = path.read_text(encoding="utf-8")
        result = replay(parse(text), through_turn=args.through_turn, missions=missions)
        report(result, args.top, args.model)
    except (HTNError, OSError, UnicodeError, json.JSONDecodeError) as error:
        parser.exit(1, f"HTN import stopped: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
