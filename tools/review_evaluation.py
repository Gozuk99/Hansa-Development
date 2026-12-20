"""Review a trusted local evaluation record without playing or learning new moves."""

import argparse
from contextlib import redirect_stdout
from itertools import groupby
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drawing.action_ui import action_label  # noqa: E402
from game.game_info import apply_replay_action, is_recorded_green_city_skip  # noqa: E402
from game.action_codec import DEFAULT_ACTION_CODEC  # noqa: E402
from game.action_schema import ROUTE_OFFICE_SLOT_START, ROUTE_OUTCOME_SLOT_START  # noqa: E402
from game.score_details import score_details  # noqa: E402
from game.structured_actions import ControlInteraction, PostInteraction, RouteInteraction  # noqa: E402
from game.turn_state import TurnPhase  # noqa: E402
from notation.review import suggestions  # noqa: E402
from training.evaluation_records import load_evaluation_record  # noqa: E402


def _route_name(route):
    return "-".join(city.name for city in route.cities)


def describe_choice(game, index):
    """Use local board order, not the draft HTN registry's post numbering."""
    if is_recorded_green_city_skip(game, index):
        return "Skip the green office"
    action = DEFAULT_ACTION_CODEC.decode(index)
    if isinstance(action, ControlInteraction) and (
        game.waiting_for_bm_move3 or game.waiting_for_bm_move_any_2
    ):
        return "Finish marker pickups"
    if isinstance(action, PostInteraction):
        route, post = game.post_context(action.post_slot)
        address = f"{_route_name(route)}.{route.posts.index(post) + 1}"
        if game.waiting_for_bm_block_trade_route:
            return f"Block {_route_name(route)}"
        if game.waiting_for_bm_tribute_trading_post:
            return f"Establish tribute on {_route_name(route)}"
        if game.turn_phase == TurnPhase.DISPLACEMENT:
            displaced = game.displaced_player
            if post.owner is not None:
                verb = "Lift fallback"
            elif (
                not displaced.played_displaced_shape
                and not displaced.use_optional_displaced_shape
                and action.shape.value
                == ("merchant" if displaced.displaced_shape == "circle" else "trader")
            ):
                verb = "Relocate displaced"
            else:
                verb = "Place extra"
        elif post.owner is None:
            verb = "Put down" if game.current_player.holding_pieces else "Place"
        elif (
            post.owner is game.current_player
            or game.waiting_for_bm_move3
            or game.waiting_for_bm_move_any_2
        ):
            verb = "Pick up"
        else:
            verb = f"Displace seat {post.owner.order} with"
        piece = action.shape.value
        if verb in ("Pick up", "Lift fallback"):
            piece = "merchant" if post.owner_piece_shape == "circle" else "trader"
        return f"{verb} {piece} {address}"
    if isinstance(action, RouteInteraction):
        route = game.selected_map.routes[action.route_slot]
        if game.turn_phase == TurnPhase.REPLACE_BONUS_MARKERS:
            return f"Replace {game.pending_bonus_markers[0]} on {_route_name(route)}"
        outcome = action_label(index, game) if action.interaction_slot else "no optional reward"
        result = f"Claim {_route_name(route)}: {outcome}"
        if route.bonus_marker:
            result += f"; take {route.bonus_marker.type}"
        if route.permanent_bonus_marker:
            result += f"; permanent {route.permanent_bonus_marker.type}"
        return result
    return action_label(index, game)


def review(path, *, step=None, emit=print):
    record, game = load_evaluation_record(path, restore_ai_model=False)
    return replay_record(record, game, step=step, emit=emit)


def replay_record(record, game, *, step=None, emit=print, before_interaction=None):
    """Replay a loaded record and verify its recorded result."""
    trace = record["action_trace"]
    stop = len(trace) if step is None else step
    if not 0 <= stop <= len(trace):
        raise ValueError(f"Step must be between 0 and {len(trace)}")
    if emit is not None:
        emit(f"Map {game.map_num}, {len(game.players)} seats, tiers {record['seat_tiers']}")
    for number, index in enumerate(trace[:stop], 1):
        if type(index) is not int or game.game_end:
            raise ValueError(f"Unexpected interaction at step {number}")
        if before_interaction is not None:
            before_interaction(number - 1, game)
        if emit is None:
            apply_replay_action(game, index)
            continue
        turn = f"Turn {game.turn_number}, seat {game.current_player_index + 1}"
        seat = game.active_player + 1
        if game.active_player != game.current_player_index:
            turn += f" (response by seat {seat})"
        phase = game.turn_phase.value
        pool_size = len(game.selected_map.bonus_marker_pool)
        label = describe_choice(game, index)
        apply_replay_action(game, index)
        if len(game.selected_map.bonus_marker_pool) < pool_size:
            label += f"; draw {game.pending_bonus_markers[-1]}"
        emit(f"{number:4}  {turn} [{phase}] {label}")
    if stop == len(trace):
        limited = record["completion_reason"] == "action_limit"
        if limited and game.game_end:
            raise ValueError(
                "Replay reached game end but was recorded as an interaction-limit result"
            )
        if not limited and not game.game_end:
            raise ValueError("Replay did not reach the recorded game end")
        scores = game.projected_scores() if limited else [p.final_score for p in game.players]
        winners = [] if limited else [p.order for p in game.end_the_game()]
        if list(scores) != record["scores"] or winners != record["winner_seats"]:
            raise ValueError("Replay scores or winners differ from the recorded result")
        if emit is None:
            return game
        if limited:
            emit(f"Interaction limit: unfinished, projected scores {list(scores)}")
        else:
            emit(f"{record['completion_reason']}: scores {list(scores)}, winners {winners}")
    return game


def _turn_summary(interactions):
    # An archive can start or stop within a turn. Use interior turns for repeat counts.
    turns = []
    for (_, seat), actions in groupby(interactions, key=lambda item: item[:2]):
        turns.append((seat, tuple(item[2:] for item in actions)))
    previous = {}
    repeats = 0
    for seat, actions in turns[1:-1]:
        repeats += previous.get(seat) == actions
        previous[seat] = actions
    return {
        "turns_with_interactions": len(turns),
        "fully_observed_turns": max(len(turns) - 2, 0),
        "repeated_turn_sequences": repeats,
    }


def summarize(path):
    """Measure observed turns without changing the archive or claiming a stall."""
    interactions = []

    def observe(step, game):
        interactions.append(
            (
                game.turn_number,
                game.current_player_index,
                game.active_player,
                game.turn_phase.value,
                record["action_trace"][step],
            )
        )

    with redirect_stdout(sys.stderr):
        record, game = load_evaluation_record(path, restore_ai_model=False)
        replay_record(record, game, emit=None, before_interaction=observe)
    return {
        "completion_reason": record["completion_reason"],
        "interactions": len(interactions),
        **_turn_summary(interactions),
    }


def _claim_kind(route, slot):
    if ROUTE_OFFICE_SLOT_START <= slot < ROUTE_OUTCOME_SLOT_START:
        return "office"
    if slot >= ROUTE_OUTCOME_SLOT_START:
        if any("SpecialPrestigePoints" in city.upgrade_city_type for city in route.cities):
            return "other"
        return "upgrade"
    return "other"


def summarize_claim_choices(path):
    """Count only paid claims where the claimed route offered both reward kinds."""
    try:
        with redirect_stdout(sys.stderr):
            record, game = load_evaluation_record(path, restore_ai_model=False)
            reason = record["completion_reason"]
            if reason == "action_limit":
                replay_record(record, game, emit=None)
                return {"status": "unfinished", "completion_reason": reason}

            counts = [{"office": 0, "upgrade": 0, "other": 0} for _player in game.players]

            def observe(step, position):
                if position.turn_phase is not TurnPhase.ACTIONS:
                    return
                action = DEFAULT_ACTION_CODEC.decode(record["action_trace"][step])
                if not isinstance(action, RouteInteraction):
                    return
                route = position.selected_map.routes[action.route_slot]
                kinds = {
                    _claim_kind(route, choice.interaction_slot)
                    for choice in position.get_legal_actions()
                    if isinstance(choice, RouteInteraction)
                    and choice.route_slot == action.route_slot
                }
                if {"office", "upgrade"} <= kinds:
                    chosen = _claim_kind(route, action.interaction_slot)
                    counts[position.current_player_index][chosen] += 1

            replay_record(record, game, emit=None, before_interaction=observe)
    except (EOFError, OSError, ValueError) as error:
        return {"status": "unsupported", "reason": str(error)}
    return {
        "status": "completed",
        "completion_reason": reason,
        "map": game.map_num,
        "player_count": len(game.players),
        "by_seat": [
            {
                "seat": player.order,
                "claims_with_office_and_upgrade": sum(choices.values()),
                "chosen": choices,
                "city_control_points": score.categories["City Control Points"],
                "largest_network_points": score.categories["Largest Network Points"],
            }
            for player, choices, score in zip(game.players, counts, score_details(game))
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="Trusted local game-*.json.gz")
    parser.add_argument("--step", type=int, help="Stop after N interactions (0 = start)")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Count observed turns and exact repeats, rather than listing every interaction",
    )
    parser.add_argument(
        "--claim-summary",
        action="store_true",
        help="Count office-versus-upgrade choices on claimed routes in a completed game",
    )
    parser.add_argument("--top", type=int, default=0, help="Show N legal next choices")
    parser.add_argument("--model", type=Path, default=ROOT / "hansa_nn_model.pth")
    args = parser.parse_args(argv)
    if args.top < 0:
        parser.error("--top must be nonnegative")
    if args.claim_summary:
        if args.summary or args.step is not None or args.top:
            parser.error("--claim-summary cannot be combined with --summary, --step or --top")
        result = summarize_claim_choices(args.record)
        print(json.dumps(result, indent=2))
        return 1 if result["status"] == "unsupported" else 0
    if args.summary:
        if args.step is not None or args.top:
            parser.error("--summary cannot be combined with --step or --top")
        print(json.dumps(summarize(args.record), indent=2))
        return
    game = review(args.record, step=args.step)
    if args.top and not game.game_end:
        from ai.ai_model import HansaNN

        if not args.model.is_file():
            parser.error(f"Missing model: {args.model}")
        print(f"Next choices for seat {game.active_player + 1} using {args.model}:")
        for group, score in suggestions(game, HansaNN(model_file=args.model), args.top):
            print(f"  Q {score:.3f}: {describe_choice(game, group[0])}")


if __name__ == "__main__":
    main()
