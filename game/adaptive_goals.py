"""Bounded public route-goal proposals for adaptive early-game teaching.

These scores order candidate *plans*, not neural rewards or Q targets. A setup
proposal is not a promise of a later claim: after the paid action, reconsider
the live board and any real opponent response.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import ceil, isfinite

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import (
    PRESTIGE_VALUES,
    ROUTE_OUTCOME_SLOT_START,
    special_prestige_endpoint,
)
from game.structured_actions import (
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase
from map_data.constants import (
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    CITY_KEYS_MAX_VALUES,
    COLOR_NAMES,
    DARK_GREEN,
    PRIVILEGE_COLORS,
)

_TRACKS = {
    "Actions": ACTIONS_MAX_VALUES,
    "Bank": BANK_MAX_VALUES,
    "Book": BOOK_OF_KNOWLEDGE_MAX_VALUES,
    "Keys": CITY_KEYS_MAX_VALUES,
    "Privilege": PRIVILEGE_COLORS,
}


@dataclass(frozen=True)
class AdaptiveGoal:
    action_index: int
    route: int | None
    claim_index: int | None
    kind: str
    step: str
    paid_cost: int
    estimated_gain: float
    estimated_saved_actions: float = 0.0
    displacement_gift: int = 0
    ready: bool = False
    priority: float = 0.0
    verification: object | None = None


def _track_index(player, ability):
    if ability == "Actions":
        return player.actions_index
    if ability == "Keys":
        return player.keys_index
    return _TRACKS[ability].index(getattr(player, ability.lower()))


def _network_with_office(game, player, extra):
    """Public office-weighted component size with one prospective office."""
    counts = {
        city: sum(office.controller is player for office in city.offices) + (city is extra)
        for city in game.selected_map.cities
    }
    counts = {city: count for city, count in counts.items() if count}
    best = 0
    seen = set()
    for city in counts:
        if city in seen:
            continue
        pending = [city]
        seen.add(city)
        total = 0
        while pending:
            current = pending.pop()
            total += counts[current]
            for route in current.routes:
                for neighbor in route.cities:
                    if neighbor in counts and neighbor not in seen:
                        seen.add(neighbor)
                        pending.append(neighbor)
        best = max(best, total)
    return best


def _controller_with_office(city, player):
    owners = [office.controller for office in city.offices]
    owners[owners.index(None)] = player
    counts = Counter(owner for owner in owners if owner is not None)
    tied = {owner for owner, count in counts.items() if count == max(counts.values())}
    return next(owner for owner in reversed(owners) if owner in tied)


def _regional_delta(game, player, extra_city):
    """Britannia's public regional ladder with one prospective office."""
    if game.map_num != 3:
        return 0, 0
    regions = ("Wales", "Scotland") if len(game.players) > 3 else ("Wales",)
    totals = dict.fromkeys(game.players, 0)
    previous = game.calculate_britannia_region_points()
    awards = (7, 4, 2)
    for region in regions:
        cities = game.selected_map.regional_scoring_cities(region)
        controlled = Counter(
            _controller_with_office(city, player)
            if city is extra_city
            else city.determine_controller()
            for city in cities
        )
        offices = Counter(office.controller for city in cities for office in city.offices)
        if extra_city in cities:
            offices[player] += 1
        standings = sorted(
            ((seat, controlled[seat], offices[seat]) for seat in game.players if offices[seat]),
            key=lambda item: item[1:],
            reverse=True,
        )
        i = 0
        while i < len(standings) and i < len(awards):
            j = i + 1
            while j < len(standings) and standings[j][1:] == standings[i][1:]:
                j += 1
            points = sum(awards[i : min(j, len(awards))]) // (j - i)
            for seat, _, _ in standings[i:j]:
                totals[seat] += points
            i = j
    return (
        totals[player] - previous[player],
        max(
            (previous[seat] - totals[seat] for seat in game.players if seat is not player),
            default=0,
        ),
    )


def _public_payback_horizon(game):
    """Small planning horizon shortened by visible game-ending pressure."""
    max_score = max(player.score for player in game.players)
    full = sum(city.city_is_full() for city in game.selected_map.cities)
    pool = len(game.selected_map.bonus_marker_pool)
    score_left = max(1, 20 - max_score)
    city_left = max(1, game.selected_map.max_full_cities - full)
    if max_score >= 15 or city_left <= 2 or pool <= 3:
        return 1
    if max_score >= 10:
        return min(4, score_left, city_left, pool)
    return max(1, min(6, score_left, city_left, pool))


def own_mission_gain(game, player, city):
    """Exact marginal own-card score for a prospective ordinary office."""
    if (
        not game.use_mission_cards
        or not player.mission_card
        or city.name not in player.mission_card
    ):
        return 0
    gain = int(not city.has_office_owned_by(player))
    mission_cities = [c for c in game.selected_map.cities if c.name in player.mission_card]
    prior_all = all(c.determine_controller() is player for c in mission_cities)
    future_all = all(
        (_controller_with_office(c, player) if c is city else c.determine_controller()) is player
        for c in mission_cities
    )
    return gain + 5 * int(future_all and not prior_all)


def _office_estimates(game, player, network):
    offices = {}
    for city in game.selected_map.cities:
        if not city.has_empty_office() or city.color == DARK_GREEN:
            continue
        old = city.determine_controller()
        new = _controller_with_office(city, player)
        own_control_value = 4 if game.FourPtsPerOwnedCityOwner is player else 2
        denied_control_value = 4 if game.FourPtsPerOwnedCityOwner is old else 2
        gain = own_control_value if new is player and old is not player else 0
        gain += (_network_with_office(game, player, city) - network) * player.keys
        denied = denied_control_value if old not in (None, player) and new is player else 0
        regional, regional_denied = _regional_delta(game, player, city)
        mission_gain = own_mission_gain(game, player, city)
        offices[city] = (
            gain + denied + regional + regional_denied + mission_gain,
            city.get_next_open_office_shape(),
            city.get_next_open_office_color(),
        )
    # This is a small public planning preference, not a reward or a promise.
    from game.east_west_planning import selective_office_bonus

    progress = selective_office_bonus(game, player, offices, _public_payback_horizon)
    return {
        city: (gain + progress.get(city, 0), shape, color)
        for city, (gain, shape, color) in offices.items()
    }


def _q(index, scores):
    return scores[index] if scores is not None else 0.0


def _released_piece_displacement_savings(game, player, route, claim):
    """Certify a useful displacement opened by the extra personal-supply piece.

    A ready claim can cross the actual two-/three-piece payment threshold.
    Count at most one avoided Income action, only for a live, legally
    reachable route with the actor's own existing setup. No speculative
    opponent response or hidden marker draw is executed.
    """
    supply = player.personal_supply_squares + player.personal_supply_circles
    if (
        supply not in (1, 2)
        or player.actions_remaining < 2
        or not route.is_controlled_by(player)
        or not any(
            other is not route
            and any(post.owner is player for post in other.posts)
            and any(post.owner not in (None, player) for post in other.posts)
            for other in game.selected_map.routes
        )
    ):
        return 0
    before = game.ai_action_mask()
    if not before[claim]:
        return 0
    from game.route_planning import _observer_clone, _observer_knowledge
    from game.invariants import GameInvariantError, validate_game

    actor = game.current_player_index
    knowledge = _observer_knowledge(game, actor)
    if knowledge is None:
        return 0
    board = _observer_clone(game, actor, knowledge)
    try:
        board._apply_prevalidated_ai_action(claim, board.ai_action_mask())
        validate_game(board)
    except (ValueError, RuntimeError, GameInvariantError):
        return 0
    if (
        board.game_end
        or board.turn_phase is not TurnPhase.ACTIONS
        or board.current_player_index != actor
        or board.active_player != actor
        or board.turn_number != game.turn_number
    ):
        return 0
    actor_after = board.players[actor]
    if actor_after.personal_supply_squares + actor_after.personal_supply_circles != supply + 1:
        return 0
    for index, allowed in enumerate(board.ai_action_mask()):
        if not allowed or before[index]:
            continue
        action = CODEC.decode(index)
        if not isinstance(action, PostInteraction):
            continue
        other, post = game.post_context(action.post_slot)
        if (
            other is not route
            and post.owner not in (None, player)
            and (2 if post.owner_piece_shape == "square" else 3) == supply + 1
            and any(p.owner is player for p in other.posts)
        ):
            return 1
    return 0


def _imminent_bank_draw(game, player, claimed_route, cost, office_info, old, new, returned_stock):
    """Bound late Bank payback by usable stock before the current turn ends.

    Near an ending trigger, merely having more pieces in GS does not establish
    a future Income saving. Count one or two currently unblocked, ordinary
    scoring routes that could be filled and claimed with this turn's action
    budget; do not speculate about another player's response or marker draw.
    This is a conservative public estimate, not a certified claim sequence.
    """
    if cost != 1 or not claimed_route.is_controlled_by(player) or claimed_route.bonus_marker:
        return 0
    claim_points = Counter(city.determine_controller() for city in claimed_route.cities)
    if any(seat is not None and seat.score + points >= 20 for seat, points in claim_points.items()):
        return 0
    # The Bank claim itself releases one trader into personal supply.
    personal = player.personal_supply_squares + player.personal_supply_circles + 1
    budget = player.actions_remaining - cost - 1  # Reserve one paid Income.
    if budget - 1 - personal <= old:  # At least one paid Claim must still fit.
        return 0
    available_squares = (
        player.personal_supply_squares
        + player.general_stock_squares
        + 1
        + sum(post.owner_piece_shape == "square" for post in claimed_route.posts)
    )
    full_cities_left = game.selected_map.max_full_cities - sum(
        city.city_is_full() for city in game.selected_map.cities
    )
    options = []
    for route in game.selected_map.routes:
        if (
            route.region is not None
            or route.permanent_bonus_marker
            or route.bonus_marker
            or route.block_marker_owners
            or any(post.required_shape not in (None, "square") for post in route.posts)
            or any(post.owner not in (None, player) for post in route.posts)
        ):
            continue
        holes = (
            len(route.posts)
            if route is claimed_route
            else sum(post.owner is None for post in route.posts)
        )
        if not 0 < holes <= min(budget - 1, available_squares, personal + new):
            continue
        own_vp = sum(city.determine_controller() is player for city in route.cities)
        opponents = Counter(
            city.determine_controller()
            for city in route.cities
            if city.determine_controller() not in (None, player)
        )
        net_vp = own_vp - max(opponents.values(), default=0)
        offices = [
            [office for office in city.offices if office.controller is None]
            for city in route.cities
            if city in office_info
            and office_info[city][1] == "square"
            and player.player_can_claim_office(office_info[city][2])
            and net_vp + office_info[city][0] > 0
        ]
        if net_vp <= 0 and not offices:
            continue
        route_points = Counter(city.determine_controller() for city in route.cities)
        # At least the first of two claims must leave the turn alive.
        score_safe = all(
            seat.score + claim_points[seat] + route_points[seat] < 20 for seat in game.players
        )
        safe_first = score_safe and (
            net_vp > 0
            or any(
                (full_cities_left > 1 or len(opened) > 1)
                and player.score
                + claim_points[player]
                + route_points[player]
                + opened[0].awards_points
                < 20
                for opened in offices
            )
        )
        options.append((holes, frozenset(route.cities), safe_first))
    max_places = max((holes for holes, _, _ in options), default=0)
    for i, (holes, cities, safe_first) in enumerate(options):
        for other_holes, other_cities, other_safe_first in options[i + 1 :]:
            if (
                holes + other_holes + 2 <= budget
                and holes + other_holes <= min(available_squares, personal + new)
                and cities.isdisjoint(other_cities)
                and (safe_first or other_safe_first)
            ):
                max_places = max(max_places, holes + other_holes)
    return min(returned_stock, max(0, min(available_squares, max_places) - personal))


def _route_goals(game, route_index, route, player, own, network, horizon, cost, office_info):
    own_vp = sum(city.determine_controller() is player for city in route.cities)
    opponents = Counter(
        city.determine_controller()
        for city in route.cities
        if city.determine_controller() not in (None, player)
    )
    net_vp = own_vp - max(opponents.values(), default=0)
    bm_count = len(player.bonus_markers) + len(player.used_bonus_markers)
    bm_gain = (
        game.get_bonus_marker_points(bm_count + 1) - game.get_bonus_marker_points(bm_count)
        if route.bonus_marker
        else 0
    )
    if net_vp + bm_gain > 0:
        yield (
            CODEC.encode(RouteInteraction(route_index, 0)),
            net_vp + bm_gain,
            0.0,
            None,
            "BM" if route.bonus_marker else "VP",
        )
    stock = player.general_stock_squares + player.general_stock_circles
    circles = player.personal_supply_circles + player.general_stock_circles
    if special_prestige_endpoint(route) is not None:
        prestige = game.selected_map.specialprestigepoints
        has_circle = any(post.owner_piece_shape == "circle" for post in own)
        if circles or has_circle:
            movable_merchants = circles + sum(
                post.owner is player and post.owner_piece_shape == "circle"
                for other in game.selected_map.routes
                for post in other.posts
            )
            # A prestige claim commits a merchant permanently. Early
            # scarcity reduces its attractiveness; near game end, actual
            # points take priority. No training reward is modified.
            merchant_cost = max(0, horizon - 1) / max(1, movable_merchants)
            for slot, value in enumerate(PRESTIGE_VALUES):
                if prestige.can_claim_prestige(player, value):
                    gain = net_vp + bm_gain + value - merchant_cost
                    if gain > 0:
                        yield (
                            CODEC.encode(
                                RouteInteraction(route_index, ROUTE_OUTCOME_SLOT_START + slot)
                            ),
                            gain,
                            0.0,
                            "circle",
                            "Prestige",
                        )
    for endpoint, city in enumerate(route.cities):
        if city in office_info:
            gain, shape, color = office_info[city]
            if (
                player.player_can_claim_office(color)
                and (
                    shape != "circle"
                    or circles
                    or any(p.owner_piece_shape == "circle" for p in own)
                )
                and net_vp + bm_gain + gain > 0
            ):
                yield (
                    CODEC.encode(RouteInteraction(route_index, endpoint + 1)),
                    net_vp + bm_gain + gain,
                    0.0,
                    shape,
                    "Office",
                )
        for choice, ability in enumerate(city.upgrade_city_type):
            if ability not in _TRACKS:
                continue
            track = _TRACKS[ability]
            index = _track_index(player, ability)
            if index >= len(track) - 1:
                continue
            old, new = track[index : index + 2]
            gain = net_vp + bm_gain + 0.25  # Every successful advance releases one piece.
            saved = 0.0
            if ability == "Keys":
                gain += (new - old) * network
            elif index + 1 == len(track) - 1:
                gain += 7 if game.SevenPtsPerCompletedAbilityOwner is player else 4
            if ability == "Actions":
                # Repeated spaces (3→3, 4→4) are only bridges to actual capacity.
                next_capacity = next((v for v in track[index + 1 :] if v > old), old)
                steps = next((j for j, v in enumerate(track[index + 1 :], 1) if v > old), 1)
                effective_actions = player.actions + int(game.OneActionOwner is player)
                saved = (
                    max(0, horizon - ceil(cost * steps / max(1, effective_actions)))
                    * (next_capacity - old)
                    / steps
                )
                # Britannia's four-post route pays back over more than the
                # conservative short horizon, but contested progress still
                # raises the actual candidate's cost.
                if game.map_num == 3 and old == 2 and horizon >= 4:
                    saved += max(0, horizon // 2 - 1)
            elif ability == "Bank":
                # An upgrade claim returns every route piece to GS. A full
                # claim's returned stock is exact; setup estimates subtract
                # the full Income draws needed with the current Bank.
                missing = [post for post in route.posts if post.owner is not player]
                supply_needed = len(missing) + sum(
                    2 if post.owner_piece_shape == "circle" else 1
                    for post in missing
                    if post.owner is not None
                )
                personal = player.personal_supply_squares + player.personal_supply_circles
                draw = min(stock, ceil(max(0, supply_needed - personal) / old) * old)
                returned_stock = stock - draw + len(route.posts)
                if horizon <= 1:
                    returned_stock = _imminent_bank_draw(
                        game, player, route, cost, office_info, old, new, returned_stock
                    )
                saved = max(0, ceil(returned_stock / old) - ceil(returned_stock / new))
            elif ability == "Book":
                # A Book advance also releases a merchant. Its utility is
                # not conditional on a route already having exactly new holes.
                # Consider a scarce merchant and newly reachable maritime
                # routes, with less future value close to an ending trigger.
                merchants = (
                    player.personal_supply_circles
                    + player.general_stock_circles
                    + sum(
                        post.owner is player and post.owner_piece_shape == "circle"
                        for other in game.selected_map.routes
                        for post in other.posts
                    )
                )
                if horizon > 1:
                    gain += min(1.5, (horizon - 1) / 2) * (0.5 + 0.5 / max(1, merchants))
                    circle_offices = sum(
                        shape == "circle" and player.player_can_claim_office(color)
                        for _, shape, color in office_info.values()
                    )
                    prestige = game.selected_map.specialprestigepoints
                    # A merchant can be committed to a permanent office or
                    # prestige slot rather than remain available for movement.
                    # Count accessible destinations, with a bounded preference.
                    merchant_demand = circle_offices + int(
                        prestige is not None and prestige.can_claim_prestige(player)
                    )
                    gain += min(1.0, (horizon - 1) / 2) * min(
                        1.0, merchant_demand / max(1, merchants + 1)
                    )
                    maritime = [
                        other
                        for other in game.selected_map.routes
                        if sum(post.required_shape == "circle" for post in other.posts)
                        == merchants + 1
                        and all(post.owner in (None, player) for post in other.posts)
                    ]
                    # An extra merchant can unlock a route the player could
                    # not fill before; count that opportunity once, not per route.
                    if maritime:
                        gain += min(2.0, (horizon - 1) / 2)
                outside = sum(
                    post.owner is player
                    for other in game.selected_map.routes
                    if other is not route
                    for post in other.posts
                )
                saved = float(
                    horizon > 1
                    and outside >= new
                    and any(
                        sum(post.owner is None for post in other.posts) == new
                        and all(post.owner in (None, player) for post in other.posts)
                        and (
                            other.bonus_marker
                            or any(
                                c.determine_controller() is player or c in office_info
                                for c in other.cities
                            )
                        )
                        for other in game.selected_map.routes
                    )
                )
                if horizon > 1 and any(
                    len(other.posts) >= new
                    and all(post.owner in (None, player) for post in other.posts)
                    for other in game.selected_map.routes
                    if other is not route
                ):
                    # A prospective larger Move is worth at most one saved
                    # paid action, and only if time remains to deploy pieces.
                    setup_turns = ceil(cost / max(1, player.actions))
                    future = min(1.0, max(0, horizon - setup_turns - 1) / 4)
                    saved = max(saved, future)
            elif ability == "Privilege":
                unlock = [
                    office_info[c][0]
                    / max(1, 1 + sum(post.owner is not player for post in other.posts))
                    for other in game.selected_map.routes
                    for c in other.cities
                    if c in office_info
                    and office_info[c][2] == new
                    and (office_info[c][1] != "circle" or circles)
                ]
                if horizon > 1:
                    # Privilege also opens exact public prestige boxes, not
                    # only offices. Compare the best newly accessible outcome
                    # with the best one already accessible, including scarcity
                    # of the merchant that would be committed.
                    prestige = game.selected_map.specialprestigepoints
                    merchants = circles + sum(
                        post.owner is player and post.owner_piece_shape == "circle"
                        for other in game.selected_map.routes
                        for post in other.posts
                    )
                    if prestige is not None and merchants:
                        current_value = max(
                            (
                                slot["value"]
                                for slot in prestige.circle_data
                                if prestige.can_claim_prestige(player, slot["value"])
                            ),
                            default=0,
                        )
                        new_value = max(
                            (
                                slot["value"]
                                for slot in prestige.circle_data
                                if slot["owner"] is None and COLOR_NAMES.get(slot["color"]) == new
                            ),
                            default=0,
                        )
                        merchant_cost = (horizon - 1) / merchants
                        incremental = max(0, new_value - merchant_cost) - max(
                            0, current_value - merchant_cost
                        )
                        if incremental > 0:
                            from game.east_west_planning import route_effort

                            effort = min(
                                (
                                    route_effort(game, player, other, "circle")
                                    for other in game.selected_map.routes
                                    if special_prestige_endpoint(other) is not None
                                ),
                                default=float("inf"),
                            )
                            if effort + cost <= horizon * (
                                player.actions + int(game.OneActionOwner is player)
                            ):
                                unlock.append(incremental / max(1, effort))
                    gain += max(unlock, default=0)
            claim_index = CODEC.encode(RouteInteraction(route_index, 3 + endpoint * 2 + choice))
            saved += _released_piece_displacement_savings(game, player, route, claim_index)
            if gain > 0 or saved > 0:
                yield (claim_index, gain, saved, None, ability)


def adaptive_goal_candidates(game, legal_indices, q_scores=None):
    """Return legal first actions ranked by public payoff and setup cost.

    The estimates are intentionally bounded and approximate. No candidate
    compares or accesses opponents' private missions, hidden marker types,
    or unseen supply order. Only a live legal step can be selected.
    """
    if (
        game.game_end
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
    ):
        return ()
    legal = frozenset(legal_indices)
    if q_scores is not None and not all(isfinite(q_scores[index]) for index in legal):
        return ()
    player = game.current_player
    personal = player.personal_supply_squares, player.personal_supply_circles
    general = player.general_stock_squares, player.general_stock_circles
    network = game.calculate_largest_network(player)
    horizon = _public_payback_horizon(game)
    office_info = _office_estimates(game, player, network)
    by_route = defaultdict(list)
    incomes = []
    for index in legal:
        action = CODEC.decode(index)
        if isinstance(action, IncomeInteraction):
            incomes.append((action.merchant_count, index))
        elif isinstance(action, PostInteraction):
            route, post = game.post_context(action.post_slot)
            if post.owner is not player:
                by_route[route].append((index, action, post))
    items = []
    for route_index, route in enumerate(game.selected_map.routes):
        own = [post for post in route.posts if post.owner is player]
        missing = [post for post in route.posts if post.owner is not player]
        blockers = [post for post in missing if post.owner is not None]
        if (
            sum(post.required_shape == "circle" for post in missing) > personal[1] + general[1]
            or sum(post.required_shape == "square" for post in missing) > personal[0] + general[0]
        ):
            continue
        # Displace costs one paid action plus actual pieces; count visible
        # gift to the opponent unless it also breaks their almost-ready route.
        stock_cost = len(missing) + sum(
            2 if post.owner_piece_shape == "circle" else 1 for post in blockers
        )
        gift = sum(
            2 if post.owner_piece_shape == "circle" else 1
            for post in blockers
            if sum(other.owner is post.owner for other in route.posts) < len(route.posts) - 1
        )
        cost = 1 + len(missing) + ceil(max(0, stock_cost - sum(personal)) / max(1, player.bank))
        for claim, gain, saved, shape, kind in _route_goals(
            game, route_index, route, player, own, network, horizon, cost, office_info
        ):
            if claim in legal:
                items.append(
                    AdaptiveGoal(
                        claim, route_index, claim, kind, "claim", 1, gain, saved, ready=True
                    )
                )
                continue
            if not missing or not by_route[route]:
                continue
            has_circle = any(post.owner_piece_shape == "circle" for post in own)
            choices = []
            for index, action, post in by_route[route]:
                piece = "circle" if action.shape is PieceShape.MERCHANT else "square"
                if shape == "circle" and not has_circle and len(missing) == 1 and piece != "circle":
                    continue
                if post.required_shape and post.required_shape != piece:
                    continue
                preferred = "circle" if shape == "circle" and not has_circle else "square"
                choices.append(
                    (
                        (post.owner is None, piece == preferred, _q(index, q_scores), -index),
                        index,
                    )
                )
            if choices:
                first = max(choices)[1]
                items.append(
                    AdaptiveGoal(first, route_index, claim, kind, "setup", cost, gain, saved, gift)
                )
    from game.tile_planning import ACTION_TILE, action_tile_savings

    tile_savings = action_tile_savings(game, legal, horizon)
    if tile_savings > 0:
        items.append(
            AdaptiveGoal(
                ACTION_TILE,
                None,
                None,
                "ActionTile",
                "tile",
                max(1, player.actions_remaining),
                0.0,
                tile_savings,
                ready=True,
            )
        )
    scoring = max(
        (
            max(0, item.estimated_gain) / item.paid_cost
            for item in items
            if item.kind in ("Office", "VP", "BM", "Keys")
        ),
        default=0.0,
    )
    value = max(1.0, scoring)
    ranked = [
        replace(
            item,
            priority=(item.estimated_gain + item.estimated_saved_actions * value)
            / (item.paid_cost + item.displacement_gift),
        )
        for item in items
    ]
    ranked = [item for item in ranked if item.priority > 0]
    ranked.sort(
        key=lambda item: (
            -item.priority,
            -int(item.ready),
            -_q(item.action_index, q_scores),
            item.route if item.route is not None else -1,
            item.action_index,
            item.claim_index,
        )
    )
    if not ranked and incomes and sum(personal) <= 1 and sum(general):
        # Full legal Income composition is determined by the caller's policy mask.
        ranked.append(AdaptiveGoal(min(incomes)[1], None, None, "Income", "income", 1, 0.0))
    return tuple(ranked)


def select_teacher_goal(
    game, legal_indices, q_scores=None, *, legal_for_board=None, verify=True, candidates=None
):
    """Select one goal; proof covers only the action/prefix actually present.

    The caller rechecks the action against its current policy mask and reranks
    after the paid action. A full hypothetical future turn is never executed.
    """
    ranked = (
        adaptive_goal_candidates(game, legal_indices, q_scores)
        if candidates is None
        else tuple(candidates)
    )
    if not ranked:
        return None
    best = ranked[0]
    if best.action_index not in legal_indices:
        return None
    if not verify or best.route is None:
        return best
    # Lazy import keeps the pure public ranking independent of clone proof.
    from game.adaptive_route_candidates import CandidateBudget, generate_route_candidates

    budget = CandidateBudget(max_clones=8, max_steps=25, max_nodes=128)
    proofs = generate_route_candidates(
        game,
        requested_routes=(best.route,),
        requested_claim=best.claim_index,
        preferred_action=best.action_index,
        q_scores=q_scores,
        legal_for_board=legal_for_board,
        budget=budget,
        max_routes=1,
    )
    relevant = [
        proof
        for proof in proofs
        if proof.action == best.action_index
        and proof.status
        not in (
            "terminal-unproven-win",
            "contingent-private-end",
        )
    ]
    # A legal immediate claim that ends the game is only taught if the
    # observer-safe outcome certifies a win; never imply that a private end is won.
    if relevant:
        proof = min(
            relevant,
            key=lambda p: (
                p.status != "certified",
                p.paid_cost,
                p.remaining,
            ),
        )
        return replace(best, verification=proof)
    return None
