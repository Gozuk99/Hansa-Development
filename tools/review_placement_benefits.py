"""Read-only opening placement observations, not evidence of strategically bad moves."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.action_codec import DEFAULT_ACTION_CODEC  # noqa: E402
from game.action_schema import special_prestige_endpoint  # noqa: E402
from game.game_actions import get_adjacent_routes  # noqa: E402
from game.structured_actions import PostInteraction, RouteInteraction  # noqa: E402
from game.turn_state import TurnPhase  # noqa: E402
from map_data.constants import DARK_GREEN, UPGRADE_MAX_VALUES  # noqa: E402
from tools.review_evaluation import _replay_loaded_evaluation  # noqa: E402
from training.evaluation_records import load_evaluation_record  # noqa: E402

OPENING_ROUNDS = 4
_SPECIAL_POST_FLAGS = (
    "waiting_for_bm_move_any_2",
    "waiting_for_place2_from_route",
    "waiting_for_place2_in_scotland_or_wales",
    "waiting_for_bm_move3",
    "waiting_for_bm_tribute_trading_post",
    "waiting_for_bm_block_trade_route",
)


def merchant_capacity(game, route, actor):
    """Upper bound on each seat's currently unlocked, reusable merchants.

    Use the actual required post shapes, not map numbers or hard-coded route
    names. Personal supply, stock, and board pieces can eventually be used;
    locked Book pieces and merchants spent in an office/prestige box cannot.
    A held or displaced piece is temporarily off-board, not a new merchant.
    Pending route-piece choices are already counted in general stock.
    This does not prove a legal same-turn completion: regional permissions,
    actions, transfers, and opponent occupancy may still prevent it.
    """
    required = sum(post.required_shape == "circle" for post in route.posts)
    if required < 2:
        return None
    board = Counter(
        post.owner.order
        for candidate in game.selected_map.routes
        for post in candidate.posts
        if post.owner is not None and post.owner_piece_shape == "circle"
    )
    held = Counter(
        owner.order
        for holder in game.players
        for shape, owner, _region in holder.holding_pieces
        if shape == "circle"
    )
    displaced = game.displaced_player
    seats = []
    for player in game.players:
        relocating = int(
            game.waiting_for_displaced_player
            and displaced.player is player
            and not displaced.played_displaced_shape
            and displaced.displaced_shape == "circle"
        )
        available = (
            player.personal_supply_circles
            + player.general_stock_circles
            + board[player.order]
            + held[player.order]
            + relocating
        )
        seats.append(
            {
                "seat": player.order,
                "personal_supply": player.personal_supply_circles,
                "general_stock": player.general_stock_circles,
                "route_posts": board[player.order],
                "temporarily_off_board": held[player.order] + relocating,
                "currently_reusable": available,
                "locked_book": player.locked_ability_merchants,
                "currently_short": available < required,
                "book_unlock_could_supply_enough": (
                    available < required <= available + player.locked_ability_merchants
                ),
            }
        )
    return {
        "required_merchants": required,
        "by_seat": seats,
        "actor_short": next(row["currently_short"] for row in seats if row["seat"] == actor.order),
        "all_seats_short": all(row["currently_short"] for row in seats),
    }


def route_reasons(game, route, player):
    """Conservative potential, not a prediction or a legal-action mask.

    Opponent offices are public and checked for every seat; their hidden bonus
    marker hands are deliberately not inspected. A shape that might be supplied
    later is protected rather than treated as impossible.
    """
    reasons = set()
    if route.bonus_marker or route.permanent_bonus_marker:
        reasons.add("route_marker")
    if route.region or route.required_circles or route.block_marker_owners or route.tribute_owners:
        reasons.add("special_route")
    other_players = [other for other in game.players if other is not player]
    if any(post.owner in other_players for post in route.posts):
        reasons.add("opponent_presence")
    for city in route.cities:
        if city.determine_controller() is player:
            reasons.add("own_endpoint_points")
        if city.color == DARK_GREEN:
            reasons.add("green_city")
        if city.has_empty_office() and city.color != DARK_GREEN:
            color = city.get_next_open_office_color()
            if player.player_can_claim_office(color):
                if city.has_required_piece_shape(player, route):
                    reasons.add("own_office")
                else:
                    reasons.add("possible_office_shape")
            else:
                reasons.add("future_privilege")
            if any(other.player_can_claim_office(color) for other in other_players):
                reasons.add("opponent_office")
        if city.upgrade_city_type and special_prestige_endpoint(route) is None:
            for upgrade in city.upgrade_city_type:
                ability = upgrade.lower()
                if ability not in UPGRADE_MAX_VALUES:
                    reasons.add("unknown_upgrade")
                elif getattr(player, ability) != UPGRADE_MAX_VALUES[ability]:
                    reasons.add("own_upgrade")
                elif any(
                    getattr(other, ability) != UPGRADE_MAX_VALUES[ability]
                    for other in other_players
                ):
                    reasons.add("opponent_upgrade")
    if special_prestige_endpoint(route) is not None:
        # A future merchant or privilege increase may enable prestige.
        reasons.add("prestige_route")
        if any(post.owner is player and post.owner_piece_shape == "circle" for post in route.posts):
            if game.selected_map.specialprestigepoints.can_claim_prestige(player):
                reasons.add("own_prestige")
    if any(
        marker.type in ("PlaceAdjacent", "ExchangeBonusMarker") for marker in player.bonus_markers
    ):
        if any(
            city.can_claim_additional_office(player, route, shape, game)
            for city in route.cities
            for shape in ("square", "circle")
        ):
            reasons.add("additional_office")
        else:
            reasons.add("possible_additional_office")
    # A displacement can supply extra pieces to a nearby useful route. Do not
    # flag such placements as apparent misses merely because this route itself
    # offers no claim. This also protects possible strategic bait when the
    # opponent's actual plan is unknown.
    for adjacent in get_adjacent_routes(route, route.region):
        if not any(post.owner is None for post in adjacent.posts):
            continue
        if (
            adjacent.bonus_marker
            or adjacent.permanent_bonus_marker
            or any(
                city.determine_controller() is player
                or city.color == DARK_GREEN
                or city.has_empty_office()
                or city.upgrade_city_type
                for city in adjacent.cities
            )
        ):
            reasons.add("possible_displacement_bait")
            break
    if not any(
        post.owner is player
        for other in game.selected_map.routes
        if other is not route
        for post in other.posts
    ):
        reasons.add("board_presence")
    return sorted(reasons)


_DIRECT_REASONS = {
    "route_marker",
    "own_endpoint_points",
    "own_office",
    "own_upgrade",
    "additional_office",
    "own_prestige",
}


def _layout(game, player):
    return Counter(
        (route_index, post.owner_piece_shape)
        for route_index, route in enumerate(game.selected_map.routes)
        for post in route.posts
        if post.owner is player
    )


class PlacementAudit:
    """Observe completed paid workflows using snapshots around replay interactions."""

    def __init__(self, game):
        self.game = game
        self.pending = None
        self.move = None
        self.events = []
        self.candidates = []
        self.round_counts = Counter()
        self.incomplete_moves = 0

    def _finish_previous(self):
        if self.pending is None:
            return
        pending = self.pending
        self.pending = None
        actor, round_number, step, kind, route_index, post = pending
        if kind == "place" and post.owner is actor:
            self._event(actor, round_number, step, kind, [route_index])
        elif kind == "move" and not actor.holding_pieces:
            before = self.move
            self.move = None
            if before is None:
                return
            start_round, start_step, old_layout = before
            added = _layout(self.game, actor) - old_layout
            # Restorations / same-route rearrangements are not a new destination.
            routes = sorted({index for index, _shape in added})
            self._event(actor, start_round, start_step, "move", routes)

    def _event(self, actor, round_number, step, kind, routes):
        if not 1 <= round_number <= OPENING_ROUNDS:
            return
        self.round_counts[(round_number, kind)] += 1
        destinations = [
            {
                "route_slot": index,
                "cities": [city.name for city in self.game.selected_map.routes[index].cities],
                "reasons": route_reasons(self.game, self.game.selected_map.routes[index], actor),
            }
            for index in routes
        ]
        for destination in destinations:
            capacity = merchant_capacity(
                self.game, self.game.selected_map.routes[destination["route_slot"]], actor
            )
            if capacity is not None:
                destination["merchant_capacity"] = capacity
            destination["no_known_direct_self_benefit"] = not bool(
                _DIRECT_REASONS.intersection(destination["reasons"])
            )
        if not destinations:
            status = "no_net_new_destination"
        elif all(not item["reasons"] for item in destinations):
            status = "no_apparent_route_benefit"
        elif any(not item["reasons"] for item in destinations):
            status = "mixed_destinations"
        else:
            status = "benefit_or_uncertainty"
        event = {
            "step": step,
            "round": round_number,
            "seat": actor.order,
            "kind": kind,
            "status": status,
            "destinations": destinations,
        }
        self.events.append(event)
        if status == "no_apparent_route_benefit":
            for destination in destinations:
                destination["later_observation"] = "not_observed"
                index = destination["route_slot"]
                self.candidates.append((actor, index, destination))

    def before(self, step, action_index):
        self._finish_previous()
        game = self.game
        action = DEFAULT_ACTION_CODEC.decode(action_index)
        actor = game.current_player
        # Follow only observed route occupancy and claims, never infer intent or
        # identify a physical piece after interchangeable pieces move.
        retained = []
        for owner, route_index, destination in self.candidates:
            route = game.selected_map.routes[route_index]
            if game.turn_phase in (TurnPhase.ACTIONS, TurnPhase.PLACE_ADJACENT_ROUTE) and (
                isinstance(action, RouteInteraction)
                and action.route_slot == route_index
                and actor is owner
                and route.is_controlled_by(owner)
            ):
                destination["later_observation"] = "own_claim"
            elif not any(post.owner is owner for post in route.posts):
                destination["later_observation"] = "own_presence_removed"
            else:
                retained.append((owner, route_index, destination))
        self.candidates = retained

        if not isinstance(action, PostInteraction):
            return
        if (
            game.active_player != game.current_player_index
            or any(getattr(game, flag, False) for flag in _SPECIAL_POST_FLAGS)
            or game.turn_phase not in (TurnPhase.ACTIONS, TurnPhase.MOVE_PIECES)
        ):
            return
        route, post = game.post_context(action.post_slot)
        route_index = game.selected_map.routes.index(route)
        if game.turn_phase == TurnPhase.ACTIONS and not actor.holding_pieces:
            if post.owner is None:
                self.pending = (actor, game.round_number, step, "place", route_index, post)
            elif post.owner is actor:
                self.move = (game.round_number, step, _layout(game, actor))
        elif (
            game.turn_phase == TurnPhase.MOVE_PIECES
            and actor.holding_pieces
            and post.owner is None
            and self.move is not None
        ):
            self.pending = (actor, game.round_number, step, "move", route_index, post)

    def finish(self, *, censored):
        self._finish_previous()
        if self.move is not None:
            self.incomplete_moves += int(1 <= self.move[0] <= OPENING_ROUNDS)
        for owner, route_index, dest in self.candidates:
            if not any(
                post.owner is owner for post in self.game.selected_map.routes[route_index].posts
            ):
                dest["later_observation"] = "own_presence_removed"
            else:
                dest["later_observation"] = "censored" if censored else "present_at_game_end"
        return {
            "counts": dict(Counter(e["status"] for e in self.events)),
            "destinations_without_known_direct_self_benefit": sum(
                destination["no_known_direct_self_benefit"]
                for event in self.events
                for destination in event["destinations"]
            ),
            "multi_merchant_destinations": sum(
                "merchant_capacity" in destination
                for event in self.events
                for destination in event["destinations"]
            ),
            "multi_merchant_destinations_actor_short": sum(
                destination.get("merchant_capacity", {}).get("actor_short", False)
                for event in self.events
                for destination in event["destinations"]
            ),
            "multi_merchant_destinations_all_seats_short": sum(
                destination.get("merchant_capacity", {}).get("all_seats_short", False)
                for event in self.events
                for destination in event["destinations"]
            ),
            "events": self.events,
            "incomplete_moves_excluded": self.incomplete_moves,
            "by_round_and_kind": [
                {"round": r, "kind": k, "observed": n}
                for (r, k), n in sorted(self.round_counts.items())
            ],
        }


def summarize(path):
    record, game = load_evaluation_record(path, restore_ai_model=False)
    initial_round = game.round_number
    # Developed positions are not evidence of actual opening decisions.
    if (
        record["run"] != "evaluation_fresh"
        or initial_round != 1
        or game.turn_number != 1
        or any(post.owner is not None for route in game.selected_map.routes for post in route.posts)
        or any(
            office.controller is not None
            for city in game.selected_map.cities
            for office in city.offices
        )
    ):
        return {"excluded": "not_fresh_round_one", "starting_round": initial_round}
    audit = PlacementAudit(game)
    _replay_loaded_evaluation(
        record,
        game,
        emit=None,
        before_interaction=lambda step, _game: audit.before(step + 1, record["action_trace"][step]),
    )
    return {
        "map": record["map"],
        "player_count": record["player_count"],
        "batch": record["batch"],
        "game": record["game"],
        "starting_round": initial_round,
        "completion_reason": record["completion_reason"],
        **audit.finish(censored=record["completion_reason"] == "action_limit"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, nargs="+", help="Trusted local evaluation .json.gz")
    args = parser.parse_args(argv)
    for path in args.record:
        print(json.dumps({"record": str(path), **summarize(path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
