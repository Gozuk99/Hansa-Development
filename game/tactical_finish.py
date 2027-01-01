"""Bounded, deterministic proof of a same-turn finish. Not an exhaustive search."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, product
from time import monotonic

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import (
    BONUS_MARKER_SLOT_BY_TYPE,
    GREEN_CITY_SLOT_START,
    green_city_catalogue,
    PRESTIGE_VALUES,
    special_prestige_endpoint,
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
from map_data.constants import DARK_GREEN, UPGRADE_MAX_VALUES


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
            or (
                trial.turn_phase not in (TurnPhase.ACTIONS, TurnPhase.MOVE_PIECES)
                and not (
                    trial.turn_phase in (TurnPhase.REPLACE_BONUS_MARKERS, TurnPhase.TURN_COMPLETE)
                    and isinstance(action, BonusMarkerInteraction)
                    and action.marker_slot
                    in (
                        BONUS_MARKER_SLOT_BY_TYPE["3Actions"],
                        BONUS_MARKER_SLOT_BY_TYPE["4Actions"],
                    )
                )
            )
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


def _claim_options(game, route_slot):
    """Public claim outcomes, ordered by potential scoring swing (not a proof)."""
    route = game.selected_map.routes[route_slot]
    actor = game.current_player
    points = sum(
        1 if city.determine_controller() is actor else -1 if city.determine_controller() else 0
        for city in route.cities
    )
    options = [(points, RouteInteraction(route_slot, 0), None)]
    for i, city in enumerate(route.cities):
        if (
            city.color != DARK_GREEN
            and city.has_empty_office()
            and actor.player_can_claim_office(city.get_next_open_office_color())
        ):
            shape = city.get_next_open_office_shape()
            controller = city.determine_controller()
            swing = 1 + (0 if controller is actor else 2 if controller is None else 4)
            if any(
                c.has_office_owned_by(actor) for r in city.routes for c in r.cities if c is not city
            ):
                swing += 1
            swing += next(o.awards_points for o in city.offices if o.controller is None)
            options.append((points + swing, RouteInteraction(route_slot, i + 1), shape))
    prestige = special_prestige_endpoint(route)
    if prestige is not None:
        for i, value in enumerate(PRESTIGE_VALUES):
            if game.selected_map.specialprestigepoints.can_claim_prestige(actor, value):
                options.append((points + value, RouteInteraction(route_slot, i + 3), "circle"))
    else:
        for i, city in enumerate(route.cities):
            for j, upgrade in enumerate(city.upgrade_city_type[:2]):
                ability = upgrade.lower()
                if getattr(actor, ability) != UPGRADE_MAX_VALUES[ability]:
                    value = game.calculate_largest_network(actor) if ability == "keys" else 2
                    options.append(
                        (points + value, RouteInteraction(route_slot, 3 + i * 2 + j), None)
                    )
    return sorted(options, key=lambda item: -item[0])


def _chain_fills(game, route_slot, shape, stopped):
    """Generate mixed Move/Place fills; each chosen origin is picked up once."""
    actor = game.current_player
    route = game.selected_map.routes[route_slot]
    empty = [
        (slot, post)
        for slot, (r, post) in enumerate(game._post_catalogue)
        if r is route and post.owner is None
    ]
    occupied_shapes = {p.owner_piece_shape for p in route.posts if p.owner is actor}
    stocks = actor.personal_supply_squares, actor.personal_supply_circles
    if not empty:
        if shape is None or shape in occupied_shapes:
            yield ()
        return
    origins = [
        (slot, post.owner_piece_shape)
        for slot, (r, post) in enumerate(game._post_catalogue)
        if r is not route
        and post.owner is actor
        and actor.is_valid_region_transition(post.region, route.region)
    ]
    # Spend as few paid actions as possible; preserve spare merchants where possible.
    for moves in range(min(len(empty), actor.book, len(origins)), -1, -1):
        places = len(empty) - moves
        if 1 + bool(moves) + places > actor.actions_remaining or places > sum(stocks):
            continue
        for circles in range(moves + 1):
            if stopped():
                return
            traders = moves - circles
            circle_sources = [s for s, kind in origins if kind == "circle"]
            trader_sources = [s for s, kind in origins if kind == "square"]
            if circles > len(circle_sources) or traders > len(trader_sources):
                continue
            for stock_circles in range(min(places, stocks[1]) + 1):
                stock_traders = places - stock_circles
                if stock_traders > stocks[0]:
                    continue
                total_circles = circles + stock_circles
                if total_circles < sum(p.required_shape == "circle" for _, p in empty):
                    continue
                if shape == "circle" and shape not in occupied_shapes and total_circles == 0:
                    continue
                if (
                    shape == "square"
                    and shape not in occupied_shapes
                    and total_circles == len(empty)
                ):
                    continue
                # Circle destinations first, then the remaining ordinary posts. This
                # canonical ordering avoids permutations of equivalent free posts.
                dst = sorted(empty, key=lambda item: item[1].required_shape != "circle")
                circle_targets = [s for s, _ in dst[:total_circles]]
                trader_targets = [s for s, _ in dst[total_circles:]]
                for c_sources in combinations(circle_sources, circles):
                    for t_sources in combinations(trader_sources, traders):
                        if stopped():
                            return
                        yield (
                            *(PostInteraction(s, PieceShape.MERCHANT) for s in c_sources),
                            *(PostInteraction(s, PieceShape.TRADER) for s in t_sources),
                            *(
                                PostInteraction(s, PieceShape.MERCHANT)
                                for s in circle_targets[:circles]
                            ),
                            *(
                                PostInteraction(s, PieceShape.TRADER)
                                for s in trader_targets[:traders]
                            ),
                            *(
                                PostInteraction(s, PieceShape.MERCHANT)
                                for s in circle_targets[circles:]
                            ),
                            *(
                                PostInteraction(s, PieceShape.TRADER)
                                for s in trader_targets[traders:]
                            ),
                        )


def _chain_lines(game, stopped, *, grant_only=False, final_only=False):
    """Rank legal-route candidates; engine replay, not this ranking, proves wins."""
    actor = game.current_player
    pool_empty = not game.selected_map.bonus_marker_pool
    candidates = []
    for i, route in enumerate(game.selected_map.routes):
        if stopped():
            return
        if route.has_permanent_bm_type or any(
            p.owner is not None and p.owner is not actor for p in route.posts
        ):
            continue
        marker = route.bonus_marker
        grant = marker and marker.type in ("3Actions", "4Actions") and not pool_empty
        if grant_only and not grant:
            continue
        if not grant_only and grant:
            # A subsequent grant is outside this particular bounded search.
            continue
        empty = sum(p.owner is None for p in route.posts)
        if empty and actor.actions_remaining < 2:
            continue
        # If only the last claim remains, skip outcomes which cannot end the game.
        score_trigger = any(
            p.score + sum(c.determine_controller() is p for c in route.cities) >= 20
            for p in game.players
        )
        for value, claim, shape in _claim_options(game, i):
            full_trigger = (
                claim.interaction_slot in (1, 2)
                and game.current_full_cities_count == game.selected_map.max_full_cities - 1
                and sum(
                    o.controller is None for o in route.cities[claim.interaction_slot - 1].offices
                )
                == 1
            )
            possible_end = (
                score_trigger
                or full_trigger
                or (pool_empty and marker is not None)
                # Printed office points or an East-West connection may also end play.
                or (claim.interaction_slot in (1, 2) and actor.score >= 9)
            )
            if final_only and not possible_end:
                continue
            candidates.append((value, empty, claim, shape, marker.type if grant else None))
    # Prefer strategic score swings; empty posts break ties in favor of cheap claims.
    candidates.sort(key=lambda x: (-x[0], x[1], x[2].route_slot, x[2].interaction_slot))
    # Interleave origin variants so a single route cannot spend the entire budget.
    generators = [
        (claim, marker, _chain_fills(game, claim.route_slot, shape, stopped))
        for _, _, claim, shape, marker in candidates
    ]
    while generators and not stopped():
        next_round = []
        for claim, marker, fills in generators:
            fill = next(fills, None)
            if fill is not None:
                yield (*fill, claim), marker
                next_round.append((claim, marker, fills))
        generators = next_round


def _acquire_action_grant(game, stopped, can_expand):
    """Prove a public +3/+4 acquisition followed by up to two more claims."""
    if not game.selected_map.bonus_marker_pool or not any(
        r.bonus_marker and r.bonus_marker.type in ("3Actions", "4Actions")
        for r in game.selected_map.routes
    ):
        return None
    seat = game.current_player_index
    for opening, marker in _chain_lines(game, stopped, grant_only=True):
        for branch, trace in _outcomes(game, opening, stopped, can_expand):
            result = _finished(branch, seat, trace)
            if result is not None:
                return result
            if (
                branch.game_end
                or branch.current_player_index != seat
                or branch.turn_phase
                not in (TurnPhase.ACTIONS, TurnPhase.REPLACE_BONUS_MARKERS, TurnPhase.TURN_COMPLETE)
            ):
                continue
            grant = BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[marker])
            for extended, activation in _outcomes(branch, (grant,), stopped, can_expand):
                if (
                    extended.current_player_index != seat
                    or extended.turn_phase is not TurnPhase.ACTIONS
                ):
                    continue
                for line, _ in _chain_lines(extended, stopped):
                    for mid, suffix in _outcomes(extended, line, stopped, can_expand):
                        all_actions = (*trace, *activation, *suffix)
                        result = _finished(mid, seat, all_actions)
                        if result is not None:
                            return result
                        if (
                            mid.game_end
                            or mid.current_player_index != seat
                            or mid.turn_phase is not TurnPhase.ACTIONS
                        ):
                            continue
                        for last, _ in _chain_lines(mid, stopped, final_only=True):
                            result = _prove(mid, last, stopped, can_expand)
                            if result is not None:
                                return TacticalFinish(
                                    result.winner_seat,
                                    result.final_scores,
                                    (
                                        *map(DEFAULT_ACTION_CODEC.encode, all_actions),
                                        *result.action_indices,
                                    ),
                                )
    return None


def _marker_exhaustion_chain(game, stopped, can_expand):
    """Prove a same-turn exhaustion win using publicly visible marker routes."""
    actor_seat = game.current_player_index

    def visit(board, trace):
        if stopped():
            return None
        result = _finished(board, actor_seat, trace)
        if result is not None:
            return result
        if board.game_end or board.current_player_index != actor_seat:
            return None
        actor = board.current_player
        # Only the remaining count is public. Never branch on hidden draw types.
        needed = len(board.selected_map.bonus_marker_pool) + 1
        candidates = []
        for i, route in enumerate(board.selected_map.routes):
            if (
                not route.bonus_marker
                or route.has_permanent_bm_type
                or any(p.owner not in (None, actor) for p in route.posts)
            ):
                continue
            empty = [
                (slot, p)
                for slot, (r, p) in enumerate(board._post_catalogue)
                if r is route and p.owner is None
            ]
            kind = route.bonus_marker.type
            grant = int(kind[0]) if kind in ("3Actions", "4Actions") else 0
            candidates.append((i, route, empty, grant))
        if len(candidates) < needed:
            return None
        candidates.sort(key=lambda x: (-x[3] if needed > 1 else 0, len(x[2]), x[0]))

        def extend_actions():
            for extra in (4, 3):
                grant = BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[f"{extra}Actions"])
                if stopped():
                    return None
                if grant not in board.get_legal_actions():
                    continue
                for extended, suffix in _outcomes(board, (grant,), stopped, can_expand):
                    result = visit(extended, (*trace, *suffix))
                    if result is not None:
                        return result
            return None

        lower_bound = sum(sorted(1 + bool(c[2]) for c in candidates)[:needed])
        needs_grant = actor.actions_remaining < lower_bound
        # Prefer grants early only if the optimistic paid-action bound requires one.
        if needs_grant:
            result = extend_actions()
            if result is not None:
                return result
        for slot, route, empty, _ in candidates:
            if stopped():
                return None
            for _, claim, shape in _claim_options(board, slot):
                if stopped():
                    return None
                # Preserve pieces on the other near-complete marker routes.
                # Prefer stock when feasible, then consider bounded movement fills.
                fills = []
                if not empty:
                    if shape is None or any(p.owner_piece_shape == shape for p in route.posts):
                        fills.append(())
                elif len(empty) + 1 <= actor.actions_remaining:
                    need_merchant = shape == "circle" and not any(
                        p.owner_piece_shape == "circle" for p in route.posts
                    )
                    stock = _stock_fill(actor, empty, need_merchant=need_merchant)
                    if stock:
                        fills.append(stock)
                for fill in _chain_fills(board, slot, shape, stopped):
                    if fill not in fills:
                        fills.append(fill)
                    if len(fills) >= 3:
                        break
                for fill in fills:
                    for branch, suffix in _outcomes(board, (*fill, claim), stopped, can_expand):
                        result = visit(branch, (*trace, *suffix))
                        if result is not None:
                            return result
        # The optimistic bound may underestimate the real cost (e.g. stock-only
        # placement of several missing pieces). A grant can still make it feasible.
        return None if needs_grant else extend_actions()

    return visit(game, ())


def find_tactical_finish(game, *, should_stop=None, max_lines=96, max_seconds=0.4):
    """Prove bounded same-turn claim lines including a public action-marker chain."""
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
    # A ready route can end in the wrong player's favor until a free office
    # swap transfers the tie-controlled endpoint. Keep this proof public and
    # within the existing tactical expansion/time budget.
    from game.swap_terminal_planning import possible_swap_win, winning_swap_plan

    def legal_indices(board):
        return tuple(index for index, allowed in enumerate(board.ai_action_mask()) if allowed)

    direct_checked = False
    if not exhausted() and any(
        marker.type == "SwapOffice" for marker in game.current_player.bonus_markers
    ):
        legal = legal_indices(game)
    else:
        legal = ()
    if possible_swap_win(game, legal):
        # Preserve the existing immediate claim proof even under a tight
        # expansion budget; don't spend that budget twice rejecting a swap.
        for actions in _lines(game, exhausted):
            if len(actions) != 1:
                break
            result = _prove(game, actions, stopped, can_expand)
            if result is not None:
                return result
            if exhausted():
                return None
        direct_checked = True
        swap_deadline = monotonic() + max(0.0, deadline - monotonic()) * 0.5
        swap_limit = expansions + max(1, (max_lines - expansions) // 2)

        def swap_stopped():
            return exhausted() or expansions >= swap_limit or monotonic() >= swap_deadline

        def swap_expand():
            return not swap_stopped() and can_expand()

        swap = winning_swap_plan(
            game,
            legal,
            legal_indices,
            stopped=swap_stopped,
            can_expand=swap_expand,
            check_direct=False,
        )
        if swap is not None:
            return TacticalFinish(
                game.current_player_index + 1,
                swap.final_scores,
                tuple(step.action_index for step in swap.bindings),
            )
    if 0 < len(game.selected_map.bonus_marker_pool) <= 2:
        # Preserve inexpensive ordinary terminal claims, including a one-line budget.
        if not direct_checked:
            for actions in _lines(game, exhausted):
                if len(actions) != 1:
                    break
                result = _prove(game, actions, stopped, can_expand)
                if result is not None:
                    return result
                if exhausted():
                    return None
            direct_checked = True
        marker_deadline = monotonic() + max(0.0, deadline - monotonic()) * 0.5
        marker_limit = expansions + max(1, (max_lines - expansions) // 2)

        def marker_stopped():
            return exhausted() or expansions >= marker_limit or monotonic() >= marker_deadline

        def marker_expand():
            return not marker_stopped() and can_expand()

        marker_finish = _marker_exhaustion_chain(game, marker_stopped, marker_expand)
        if marker_finish is not None:
            return marker_finish
    if (
        max(p.score for p in game.players) >= 15
        or game.current_full_cities_count >= game.selected_map.max_full_cities - 2
        or len(game.selected_map.bonus_marker_pool) <= 2
    ):
        chain_deadline = monotonic() + max(0.0, deadline - monotonic()) * 0.5
        chain_limit = expansions + max(1, (max_lines - expansions) // 2)

        def chain_stopped():
            return exhausted() or expansions >= chain_limit or monotonic() >= chain_deadline

        def chain_expand():
            return not chain_stopped() and can_expand()

        chain = _acquire_action_grant(game, chain_stopped, chain_expand)
        if chain is not None:
            return chain
    for actions in _lines(game, exhausted):
        if exhausted():
            break
        if direct_checked and len(actions) == 1:
            continue
        result = _prove(game, actions, stopped, can_expand)
        if result is not None:
            return result
    return None
