"""Replay an HTN game or check a directory of standard records."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notation.htn import HTNError, PROMO_PROFILE, parse
from notation.replay import replay
from notation.review import choice_label, suggestions
from notation.setup import BOARDS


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
        from ai.ai_model import HansaNN
        from ai.current_model import WIDE_PLAYABLE_PATH, verify_default_playable

        try:
            model_path = (
                model_path
                if model_path is not None
                else verify_default_playable(WIDE_PLAYABLE_PATH)
            )
            model = HansaNN()
            model.load_model(model_path)
        except (OSError, ValueError, RuntimeError) as error:
            raise HTNError(str(error)) from error
        for group, score in suggestions(game, model, top):
            print(f"  Q {score:.3f}: {choice_label(result, group[0])}")


def report_board_only(record, *, through_turn=None):
    headers = record.headers
    board = BOARDS.get(headers["Board"])
    if record.profile is not None or board is None or board[0] != 1:
        raise HTNError("Board-only Mission Card review requires a standard Base-board game")
    modules = headers["Modules"]
    if modules not in ("MC", "MC+EF"):
        raise HTNError("Board-only review is for records with Mission Cards enabled")

    # These hidden cards do not affect moves or when the game ends. Leave the
    # normal replay, final scoring and model suggestions on their strict path.
    public_headers = headers | {"Modules": "EF" if modules == "MC+EF" else "-"}
    public_headers.pop("Missions", None)
    result = replay(replace(record, headers=public_headers), through_turn=through_turn)
    game = result.game
    print(
        f"Board only: {'game over' if game.game_end else 'game in progress'}, turn {game.turn_number}."
    )
    print("Mission points, final scores, and winners cannot be verified.")
    for player in sorted(game.players, key=lambda p: result.seat(p.order - 1)):
        cities = [
            city.name for city in game.selected_map.cities if city.has_office_owned_by(player)
        ]
        print(f"Seat {result.seat(player.order - 1)} offices: {', '.join(cities) or 'none'}")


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
    parser.add_argument("--model", type=Path)
    parser.add_argument("--missions", type=Path, help="Confirmed mission ID to city names JSON")
    parser.add_argument(
        "--board-only", action="store_true", help="Inspect one Mission Card game without scoring"
    )
    parser.add_argument(
        "--experimental-profile",
        choices=[PROMO_PROFILE],
        help="Replay the pinned promo proposal for analysis only",
    )
    args = parser.parse_args(argv)
    if args.experimental_profile and (args.top or args.missions):
        parser.error("Experimental promo replay does not support suggestions or Mission Cards")

    if args.board_only and (args.top or args.model or args.missions or args.experimental_profile):
        parser.error("--board-only cannot be combined with model, mapping or promo options")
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
                if (
                    args.top
                    or args.through_turn is not None
                    or args.experimental_profile
                    or args.board_only
                ):
                    parser.error("Choose a single game for analysis")
                return check_corpus(path, missions)
            text = path.read_text(encoding="utf-8")
        record = parse(text, profile=args.experimental_profile)
        if args.board_only:
            report_board_only(record, through_turn=args.through_turn)
        else:
            result = replay(record, through_turn=args.through_turn, missions=missions)
            report(result, args.top, args.model)
    except (HTNError, OSError, UnicodeError, json.JSONDecodeError) as error:
        parser.exit(1, f"HTN import stopped: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
