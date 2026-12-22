"""Review a trusted local evaluation record without playing or learning new moves."""

import argparse
from collections import Counter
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
from game.game_actions import InvalidActionError  # noqa: E402
from game.persistence import load_game  # noqa: E402
from game.score_details import score_details  # noqa: E402
from game.structured_actions import (  # noqa: E402
    ControlInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase  # noqa: E402
from notation.export_base import _public_outcome  # noqa: E402
from notation.review import suggestions  # noqa: E402
from tools.generate_move_claim_early import board_fingerprint  # noqa: E402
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
    return _replay_loaded_evaluation(record, game, step=step, emit=emit)


def _replay_loaded_evaluation(record, game, **kwargs):
    """Allow older Favour timing only while reviewing a verified archive."""
    timing = record.get("favour_action_timing_version", 0 if game.use_emperors_favour else 1)
    if type(timing) is not int or timing not in (0, 1):
        raise ValueError("Evaluation Favour action timing version must be 0 or 1")
    if not game.use_emperors_favour or timing == 1:
        return replay_record(record, game, **kwargs)
    game._replay_legacy_favour_timing = True
    try:
        return replay_record(record, game, **kwargs)
    finally:
        vars(game).pop("_replay_legacy_favour_timing", None)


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


_PROGRESS_KINDS = (
    "prestige_changed",
    "office_established",
    "ability_advanced",
    "marker_inventory_changed",
    "route_occupancy_increased",
    "route_claimed",
    "end_condition_advanced",
)


def _progress_snapshot(game):
    return {
        "prestige": tuple(player.score for player in game.players),
        "offices": sum(
            office.controller is not None
            for city in game.selected_map.cities
            for office in city.offices
        ),
        "abilities": tuple(
            (player.keys_index, player.actions_index, player.privilege, player.book, player.bank)
            for player in game.players
        ),
        "markers": tuple(
            (
                tuple(sorted(marker.type for marker in player.bonus_markers)),
                tuple(sorted(marker.type for marker in player.used_bonus_markers)),
            )
            for player in game.players
        ),
        "occupancy": Counter(
            (route_index, post.owner.order)
            for route_index, route in enumerate(game.selected_map.routes)
            for post in route.posts
            if post.owner is not None
        ),
        "full_cities": game.current_full_cities_count,
        "pool": len(game.selected_map.bonus_marker_pool),
    }


def _is_route_claim(game, index):
    return game.turn_phase in (TurnPhase.ACTIONS, TurnPhase.PLACE_ADJACENT_ROUTE) and isinstance(
        DEFAULT_ACTION_CODEC.decode(index), RouteInteraction
    )


def _progress_events(before, after, claimed):
    return {
        "prestige_changed": before["prestige"] != after["prestige"],
        "office_established": before["offices"] < after["offices"],
        "ability_advanced": before["abilities"] != after["abilities"],
        "marker_inventory_changed": before["markers"] != after["markers"],
        "route_occupancy_increased": bool(after["occupancy"] - before["occupancy"]),
        "route_claimed": claimed,
        "end_condition_advanced": (
            max(after["prestige"]) > max(before["prestige"])
            or before["full_cities"] < after["full_cities"]
            or before["pool"] > after["pool"]
        ),
    }


class _ReplayProgress:
    """Compare interior turn boundaries; omit the potentially partial first and last."""

    def __init__(self):
        self.turn = None
        self.start = None
        self.claimed = False
        self.past_first = False
        self.by_kind = dict.fromkeys(_PROGRESS_KINDS, 0)
        self.without_progress = 0
        self.run = 0
        self.longest = 0
        self.layouts = {}
        self.repeated_layouts = 0

    def observe(self, game, index):
        turn = game.turn_number, game.current_player_index
        if turn != self.turn:
            snapshot = _progress_snapshot(game)
            if self.past_first:
                events = _progress_events(self.start, snapshot, self.claimed)
                for kind, happened in events.items():
                    self.by_kind[kind] += happened
                if any(events.values()):
                    self.run = 0
                else:
                    self.without_progress += 1
                    self.run += 1
                    self.longest = max(self.longest, self.run)
            if self.turn is not None:
                layout = board_fingerprint(game)
                seat = game.current_player_index
                self.repeated_layouts += self.layouts.get(seat) == layout
                self.layouts[seat] = layout
                self.past_first = True
            self.turn = turn
            self.start = snapshot
            self.claimed = False
        claimed = _is_route_claim(game, index)
        self.claimed |= claimed
        return claimed

    def summary(self):
        return {
            "fully_observed_turns_with_progress_by_kind": self.by_kind,
            "fully_observed_turns_without_progress": self.without_progress,
            "longest_run_without_progress": self.longest,
            "repeated_route_layouts_on_next_same_seat_turn": self.repeated_layouts,
            "progress_interpretation": (
                "Net changes in interior observed turns and recorded claims, not a stall judgment. "
                "Income or repositioning may still be useful. A repeated layout is not a repeated state."
            ),
        }


def summarize(path):
    """Measure observed turns without changing the archive or claiming a stall."""
    interactions = []
    progress = _ReplayProgress()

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
        progress.observe(game, record["action_trace"][step])

    with redirect_stdout(sys.stderr):
        record, game = load_evaluation_record(path, restore_ai_model=False)
        _replay_loaded_evaluation(record, game, emit=None, before_interaction=observe)
    return {
        "completion_reason": record["completion_reason"],
        "interactions": len(interactions),
        **_turn_summary(interactions),
        **progress.summary(),
    }


def summarize_failure(directory):
    """Review one trusted interaction-limit failure, without a model or writes."""
    with redirect_stdout(sys.stderr):
        directory = Path(directory)
        details = json.loads((directory / "diagnostics.json").read_text(encoding="utf-8"))
        trace = json.loads((directory / "action_trace.json").read_text(encoding="utf-8"))
        if not isinstance(details, dict) or details.get("failure_kind") != "interaction_limit":
            raise ValueError("Choose an interaction-limit failure directory.")
        if (
            not isinstance(trace, list)
            or not trace
            or any(type(index) is not int for index in trace)
            or len(trace) != details.get("recorded_interactions")
        ):
            raise ValueError("Failure trace does not match the recorded interaction count.")
        game = load_game(directory / "source_state.hansa", restore_ai_model=False)
        latest = load_game(directory / "latest_state.hansa", restore_ai_model=False)
        expected = (details.get("map"), details.get("player_count"))
        if (
            (game.map_num, len(game.players)) != expected
            or (latest.map_num, len(latest.players)) != expected
            or latest.turn_number != details.get("turn_number")
            or game.game_end
            or latest.game_end
        ):
            raise ValueError("Failure saves do not match the diagnostics.")
        # Use the same legal replay path as evaluation review, including recorded green skips.
        game.set_interactive_errors(False)
        interactions = []
        ordinary_actions = Counter()
        phases = Counter()
        last_claim_turn = None
        progress = _ReplayProgress()
        start_scores = [player.score for player in game.players]

        def observe(step, position):
            nonlocal last_claim_turn
            index = trace[step]
            turn = position.turn_number
            seat = position.current_player_index
            phase = position.turn_phase
            interactions.append((turn, seat, position.active_player, phase.value, index))
            phases[phase.value] += 1
            claimed = progress.observe(position, index)
            if claimed:
                ordinary_actions["claim route"] += 1
                last_claim_turn = turn
            elif phase is TurnPhase.ACTIONS:
                action = DEFAULT_ACTION_CODEC.decode(index)
                if isinstance(action, IncomeInteraction):
                    ordinary_actions["income"] += 1
                elif isinstance(action, PostInteraction):
                    _, post = position.post_context(action.post_slot)
                    kind = (
                        "start move"
                        if post.owner is position.current_player
                        else "displace"
                        if post.owner is not None
                        else "place"
                    )
                    ordinary_actions[kind] += 1

        # These values come directly from the verified saved board and diagnostics.
        record = {
            "action_trace": trace,
            "completion_reason": "action_limit",
            "scores": list(latest.projected_scores()),
            "winner_seats": [],
        }
        replay_record(record, game, emit=None, before_interaction=observe)
        if (
            _public_outcome(game) != _public_outcome(latest)
            or game.rng.getstate() != latest.rng.getstate()
            or tuple(game.selected_map.bonus_marker_pool)
            != tuple(latest.selected_map.bonus_marker_pool)
            or _held_pieces(game) != _held_pieces(latest)
        ):
            raise ValueError(
                "Replay does not match the saved observable board; use its original engine version."
            )

    return {
        "failure_kind": "interaction_limit",
        "map": game.map_num,
        "player_count": len(game.players),
        "interactions": len(interactions),
        **_turn_summary(interactions),
        **progress.summary(),
        "ordinary_actions": dict(sorted(ordinary_actions.items())),
        "interactions_by_phase": dict(sorted(phases.items())),
        "last_claim_turn": last_claim_turn,
        "starting_prestige": start_scores,
        "ending_prestige": [player.score for player in game.players],
        "projected_scores": list(record["scores"]),
        "end_phase": game.turn_phase.value,
        "legal_engine_choices_at_limit": len(game.get_legal_actions()),
        "observable_board_match": True,
        "interpretation": "Observed events and core board agreement, not proof of the cause.",
    }


def _held_pieces(game):
    return tuple(
        tuple((shape, owner.order, region) for shape, owner, region in player.holding_pieces)
        for player in game.players
    )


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
                _replay_loaded_evaluation(record, game, emit=None)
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

            _replay_loaded_evaluation(record, game, emit=None, before_interaction=observe)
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
    parser.add_argument(
        "record", type=Path, help="Trusted local game-*.json.gz or failure directory"
    )
    parser.add_argument("--step", type=int, help="Stop after N interactions (0 = start)")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Count observed turn progress and exact repeats instead of every interaction",
    )
    parser.add_argument(
        "--claim-summary",
        action="store_true",
        help="Count office-versus-upgrade choices on claimed routes in a completed game",
    )
    parser.add_argument(
        "--failure-summary",
        action="store_true",
        help="Review an interaction-limit failure directory without loading a model",
    )
    parser.add_argument("--top", type=int, default=0, help="Show N legal next choices")
    parser.add_argument("--model", type=Path, default=ROOT / "hansa_nn_model.pth")
    args = parser.parse_args(argv)
    if args.top < 0:
        parser.error("--top must be nonnegative")
    if args.failure_summary:
        if args.summary or args.claim_summary or args.step is not None or args.top:
            parser.error("--failure-summary cannot be combined with other review options")
        try:
            result = summarize_failure(args.record)
        except (OSError, ValueError, InvalidActionError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return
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
