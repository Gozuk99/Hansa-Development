"""Bounded, deterministic proof of a same-turn finish. Not an exhaustive search."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from time import monotonic

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import (
    BONUS_MARKER_SLOT_BY_TYPE,
    GREEN_CITY_SLOT_START,
    green_city_catalogue,
)
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    IncomeInteraction,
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


def _outcomes(game, actions, stopped, can_expand, *, empty_green_only=False):
    if not can_expand():
        return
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
            or trial.active_player != seat
            or trial.turn_phase not in (TurnPhase.ACTIONS, TurnPhase.MOVE_PIECES)
            or action not in trial.get_legal_actions()
        ):
            return None
        trial.apply_structured_action(action)
        if trial.rng.getstate() != random_state:
            return None
    # A sole legal Tribute payout is forced, not a choice for the opponent.
    while trial.turn_phase is TurnPhase.TRIBUTE_INCOME_RESPONSE:
        if stopped() or trial.current_player_index != seat:
            return
        responses = trial.get_legal_actions()
        if len(responses) != 1 or not isinstance(responses[0], IncomeInteraction):
            return
        if not can_expand():
            return
        response = responses[0]
        trial.apply_structured_action(response)
        if trial.rng.getstate() != random_state:
            return
        actions = (*actions, response)
    # This Map 2 choice belongs to the player who just claimed, not a defender.
    if (
        trial.current_player_index == seat
        and trial.active_player == seat
        and trial.waiting_for_bm_green_city
    ):
        cities = green_city_catalogue(trial.selected_map.cities)
        for choice in trial.get_legal_actions():
            if stopped():
                break
            if not isinstance(choice, CityInteraction):
                continue
            if (
                empty_green_only
                and cities[choice.city_interaction_slot - GREEN_CITY_SLOT_START][0].city_is_full()
            ):
                continue
            if not can_expand():
                return
            branch = deepcopy(trial)
            branch.apply_structured_action(choice)
            if branch.rng.getstate() == random_state:
                yield branch, (*actions, choice)
    else:
        yield trial, actions


def _prove(game, actions, stopped, can_expand=lambda: True):
    for branch, trace in _outcomes(game, actions, stopped, can_expand):
        result = _finished(branch, game.current_player_index, trace)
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


def _stock_fill(actor, empty, *, need_merchant=False):
    circles = sum(post.required_shape == "circle" for _, post in empty)
    squares = min(actor.personal_supply_squares, len(empty) - circles)
    if need_merchant and circles == 0:
        squares = min(squares, len(empty) - 1)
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


def _stock_line(actor, legal, route_slot, empty, *, claim_slot=0, need_merchant=False):
    if not 1 <= len(empty) <= 4:
        return ()
    cost = len(empty) + 1
    prefix = ()
    if cost > actor.actions_remaining:
        grant = _grant_for(legal, actor.actions_remaining, cost)
        if grant is None:
            # A full four-post stock fill plus Claim can need five paid actions.
            # Use two +3 markers only when neither single grant can cover the cost.
            grant = BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["3Actions"])
            if (
                grant not in legal
                or actor.actions_remaining + 6 < cost
                or sum(marker.type == "3Actions" for marker in actor.bonus_markers) < 2
            ):
                return ()
            prefix = (grant, grant)
        else:
            prefix = (grant,)
    fill = _stock_fill(actor, empty, need_merchant=need_merchant)
    return (*prefix, *fill, RouteInteraction(route_slot, claim_slot)) if fill else ()


def _lines(game, stopped):
    routes = game.selected_map.routes
    legal = game.get_legal_actions()
    empty_marker_pool = not game.selected_map.bonus_marker_pool
    for action in legal:
        if isinstance(action, RouteInteraction):
            route = routes[action.route_slot]
            if (route.bonus_marker is None or empty_marker_pool) and (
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
    final_city_claims = {}
    if game.current_full_cities_count == game.selected_map.max_full_cities - 1:
        for route_slot, route in enumerate(routes):
            claims = tuple(
                RouteInteraction(route_slot, endpoint)
                for endpoint, city in enumerate(route.cities, 1)
                if not city.city_is_full()
                and sum(office.controller is None for office in city.offices) == 1
                and actor.player_can_claim_office(city.get_next_open_office_color())
            )
            if claims:
                final_city_claims[route_slot] = claims
    targets = sorted(
        enumerate(routes),
        # With no replacement left, collecting a marker is itself an end condition.
        key=lambda pair: (
            not (empty_marker_pool and pair[1].bonus_marker is not None),
            pair[0] not in final_city_claims,
            -sum(city.determine_controller() is actor for city in pair[1].cities),
        ),
    )
    stock_lines = []
    for route_slot, route in targets:
        if stopped():
            return
        if route.has_permanent_bm_type or (route.bonus_marker and not empty_marker_pool):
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
        office_claims = final_city_claims.get(route_slot, ())
        for claim in office_claims:
            city = route.cities[claim.interaction_slot - 1]
            need_merchant = city.get_next_open_office_shape() == "circle" and not any(
                post.owner_piece_shape == "circle" for post in route.posts
            )
            office_stock = _stock_line(
                actor,
                legal,
                route_slot,
                empty,
                claim_slot=claim.interaction_slot,
                need_merchant=need_merchant,
            )
            if office_stock:
                yield office_stock
        for claim in (*office_claims, RouteInteraction(route_slot, 0)):
            yield from _move_claim_lines(actor, route, origins, empty, claim, prefix, stopped)

    yield from sorted(stock_lines, key=len)


def _move_claim_lines(actor, route, origins, empty, claim, prefix, stopped):
    if not 1 <= len(empty) <= actor.book:
        return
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
            claim,
        )


def _green_move_lines(game, route_slot, office, prefix, stopped):
    actor = game.current_player
    route = game.selected_map.routes[route_slot]
    catalogue = tuple(game._post_catalogue)
    origins = [
        (
            slot,
            source,
            PieceShape.MERCHANT if post.owner_piece_shape == "circle" else PieceShape.TRADER,
        )
        for slot, (source, post) in enumerate(catalogue)
        if post.owner is actor
    ]
    empty = [
        (slot, post)
        for slot, (owner, post) in enumerate(catalogue)
        if owner is route and post.owner is None
    ]
    return _move_claim_lines(
        actor,
        route,
        origins,
        empty,
        RouteInteraction(route_slot, office),
        prefix,
        stopped,
    )


def _double_green(game, stopped, can_expand):
    """Try two Move-to-office claims on the one permanent green-city route."""
    if game.map_num != 2 or game.current_full_cities_count < 7:
        return None
    routes = game.selected_map.routes
    route_slot = next(
        (
            slot
            for slot, route in enumerate(routes)
            if route.has_permanent_bm_type == "ClaimGreenCity"
        ),
        None,
    )
    if route_slot is None:
        return None
    route = routes[route_slot]
    actor = game.current_player
    seat = game.current_player_index
    if route.bonus_marker is not None or any(post.owner is not None for post in route.posts):
        return None
    if any(
        sum(office.controller is None for office in city.offices) != 1
        or not actor.player_can_claim_office(city.get_next_open_office_color())
        for city in route.cities
    ):
        return None
    prefix = ()
    if actor.actions_remaining < 4:
        grant = _grant_for(game.get_legal_actions(), actor.actions_remaining, 4)
        if grant is None:
            return None
        prefix = (grant,)
    for office in (2, 1):
        for first in _green_move_lines(game, route_slot, office, prefix, stopped):
            for branch, trace in _outcomes(game, first, stopped, can_expand, empty_green_only=True):
                if branch.game_end:
                    result = _finished(branch, seat, trace)
                    if result is not None:
                        return result
                    continue
                if (
                    len(trace) == len(first)
                    or branch.current_player_index != seat
                    or branch.active_player != seat
                    or branch.turn_phase is not TurnPhase.ACTIONS
                    or branch.current_player.actions_remaining < 2
                ):
                    continue
                for second in _green_move_lines(branch, route_slot, 3 - office, (), stopped):
                    for end, suffix in _outcomes(
                        branch, second, stopped, can_expand, empty_green_only=True
                    ):
                        result = _finished(end, seat, (*trace, *suffix))
                        if result is not None:
                            return result
    return None


def find_tactical_finish(game, *, should_stop=None, max_lines=96, max_seconds=0.4):
    """Try a same-turn Claim, Move/Claim, or stock fill, with bounded action grants."""
    if game.game_end or game.turn_phase is not TurnPhase.ACTIONS or game.use_mission_cards:
        return None
    deadline = monotonic() + max_seconds

    expansions = 0

    def stopped():
        return monotonic() >= deadline or (should_stop is not None and should_stop())

    def exhausted():
        return expansions >= max_lines or stopped()

    def can_expand():
        nonlocal expansions
        if exhausted():
            return False
        expansions += 1
        return True

    special = _double_green(game, exhausted, can_expand)
    if special is not None:
        return special
    for actions in _lines(game, exhausted):
        if exhausted():
            break
        result = _prove(game, actions, stopped, can_expand)
        if result is not None:
            return result
    return None
