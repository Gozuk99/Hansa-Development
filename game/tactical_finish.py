"""Bounded, deterministic proof of a same-turn finish. Not an exhaustive search."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from time import monotonic

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase


@dataclass(frozen=True)
class TacticalFinish:
    winner_seat: int
    final_scores: tuple[int, ...]
    action_indices: tuple[int, ...]


def _prove(game, actions, stopped):
    trial = deepcopy(game)
    seat = trial.current_player_index
    actor = trial.current_player
    actor.messages_enabled = False
    random_state = trial.rng.getstate()
    for action in actions:
        if (
            stopped()
            or trial.game_end
            or trial.current_player_index != seat
            or trial.turn_phase not in (TurnPhase.ACTIONS, TurnPhase.MOVE_PIECES)
            or action not in trial.get_legal_actions()
        ):
            return None
        trial.apply_structured_action(action)
        if trial.rng.getstate() != random_state:
            return None
    result = _finished(trial, seat, actions)
    if result is not None:
        return result
    # This Map 2 choice belongs to the player who just claimed, not a defender.
    if (
        trial.current_player_index == seat
        and trial.active_player == seat
        and trial.waiting_for_bm_green_city
    ):
        for choice in trial.get_legal_actions():
            if stopped():
                break
            if not isinstance(choice, CityInteraction):
                continue
            branch = deepcopy(trial)
            branch.apply_structured_action(choice)
            if branch.rng.getstate() == random_state:
                result = _finished(branch, seat, (*actions, choice))
                if result is not None:
                    return result
    return None


def _finished(game, seat, actions):
    if game.game_end and game.end_the_game() == [game.players[seat]]:
        return TacticalFinish(
            seat + 1,
            tuple(player.final_score for player in game.players),
            tuple(DEFAULT_ACTION_CODEC.encode(action) for action in actions),
        )
    return None


def _grant_for(legal, remaining, cost):
    for extra in (3, 4):
        grant = BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[f"{extra}Actions"])
        if remaining + extra >= cost and grant in legal:
            return grant
    return None


def _stock_fill(actor, empty):
    circles = sum(post.required_shape == "circle" for _, post in empty)
    squares = min(actor.personal_supply_squares, len(empty) - circles)
    if len(empty) - squares > actor.personal_supply_circles:
        return ()
    actions = []
    for slot, post in empty:
        shape = PieceShape.MERCHANT
        if post.required_shape != "circle" and squares:
            squares -= 1
            shape = PieceShape.TRADER
        actions.append(PostInteraction(slot, shape))
    return tuple(actions)


def _stock_line(actor, legal, route_slot, empty):
    if not 1 <= len(empty) <= 4:
        return ()
    cost = len(empty) + 1
    prefix = ()
    if cost > actor.actions_remaining:
        grant = _grant_for(legal, actor.actions_remaining, cost)
        if grant is None:
            return ()
        prefix = (grant,)
    fill = _stock_fill(actor, empty)
    return (*prefix, *fill, RouteInteraction(route_slot, 0)) if fill else ()


def _lines(game, stopped):
    routes = game.selected_map.routes
    legal = game.get_legal_actions()
    for action in legal:
        if isinstance(action, RouteInteraction):
            route = routes[action.route_slot]
            if route.bonus_marker is None and (
                not route.has_permanent_bm_type
                or (
                    route.has_permanent_bm_type == "ClaimGreenCity"
                    and action.interaction_slot in (1, 2)
                )
            ):
                yield (action,)

    actor = game.current_player
    # The +1 tile has already been applied by start_turn, when relevant.
    prefix = ()
    if actor.actions_remaining < 2:
        grant = _grant_for(legal, actor.actions_remaining, 2)
        if actor.actions_remaining != 1 or grant is None:
            return
        prefix = (grant,)
    catalogue = tuple(game._post_catalogue)
    origins = [
        (
            slot,
            route,
            PieceShape.MERCHANT if post.owner_piece_shape == "circle" else PieceShape.TRADER,
        )
        for slot, (route, post) in enumerate(catalogue)
        if post.owner is actor
    ]
    targets = sorted(
        enumerate(routes),
        key=lambda pair: -sum(city.get_controller() is actor for city in pair[1].cities),
    )
    stock_lines = []
    for route_slot, route in targets:
        if stopped():
            return
        if route.bonus_marker is not None or route.has_permanent_bm_type:
            continue
        if any(post.owner is not None and post.owner is not actor for post in route.posts):
            continue
        empty = [
            (slot, post)
            for slot, (owner, post) in enumerate(catalogue)
            if owner is route and post.owner is None
        ]
        stock = _stock_line(actor, legal, route_slot, empty)
        if stock:
            stock_lines.append(stock)
        if not 1 <= len(empty) <= actor.book:
            continue
        choices = [
            [
                (slot, shape)
                for slot, source, shape in origins
                if source is not route
                and (post.required_shape != "circle" or shape is PieceShape.MERCHANT)
            ]
            for _, post in empty
        ]
        for sources in product(*choices):
            if stopped():
                return
            if len({slot for slot, _ in sources}) != len(sources):
                continue
            yield (
                *prefix,
                *(PostInteraction(slot, shape) for slot, shape in sources),
                *(
                    PostInteraction(slot, shape)
                    for (slot, _), (_, shape) in zip(empty, sources, strict=True)
                ),
                RouteInteraction(route_slot, 0),
            )

    yield from sorted(stock_lines, key=len)


def find_tactical_finish(game, *, should_stop=None, max_lines=96, max_seconds=0.4):
    """Try a Claim, one Move, or a stock fill before Claim, with at most one grant."""
    if game.game_end or game.turn_phase is not TurnPhase.ACTIONS or game.use_mission_cards:
        return None
    deadline = monotonic() + max_seconds

    def stopped():
        return monotonic() >= deadline or (should_stop is not None and should_stop())

    for number, actions in enumerate(_lines(game, stopped)):
        if number >= max_lines or stopped():
            break
        result = _prove(game, actions, stopped)
        if result is not None:
            return result
    return None
