"""Prove public East–West connections, including a visible Place Adjacent marker.

The board graph identifies all possible one-office connections, not just the
shortest printed route. The rules engine verifies each action on an observer-safe
copy; estimates never replace legal checks or touch rewards.
"""

from copy import deepcopy
from math import inf, exp, ceil
import heapq
import itertools
from map_data.constants import DARK_GREEN, PRIVILEGE_COLORS

from game.action_codec import DEFAULT_ACTION_CODEC as C
from game.action_schema import ADDITIONAL_TRADING_POST_SLOT
from game.structured_actions import RouteInteraction, BonusMarkerInteraction
from game.turn_state import TurnPhase
from game.route_planning import _observer_clone, _observer_knowledge, _outcome, _step
from game.invariants import validate_game


def award_available(g, p):
    return p not in g.players_who_completed_east_west and g.east_west_completed_count < 3


def one_gap_cities(g, p):
    if not award_available(g, p):
        return ()
    own = {c for c in g.selected_map.cities if c.has_office_owned_by(p)}
    if len(own) < 2:
        return ()
    names = {c.name: c for c in g.selected_map.cities}
    start, end = [names[n] for n in g.selected_map.east_west_cities]

    def connects(owned):
        if start not in owned or end not in owned:
            return False
        seen = {start}
        q = [start]
        while q:
            c = q.pop()
            if c is end:
                return True
            for r in c.routes:
                for x in r.cities:
                    if x in owned and x not in seen:
                        seen.add(x)
                        q.append(x)
        return False

    return tuple(c for c in g.selected_map.cities if c not in own and connects(own | {c}))


def ready_east_west_plan(g, legal, legal_for_board, *, only_terminal_win=False):
    """Prove one immediate connection, including a visible marker fetch then use."""
    if g.turn_phase is not TurnPhase.ACTIONS or g.active_player != g.current_player_index:
        return None
    p = g.current_player
    gaps = one_gap_cities(g, p)
    if not gaps:
        return None
    knowledge = _observer_knowledge(g, g.active_player)
    if knowledge is None:
        return None
    actor = g.active_player
    turn = g.turn_number
    gapnames = {c.name for c in gaps}
    base = _observer_clone(g, actor, knowledge)
    orig_margin = _outcome(base, actor).margin

    def safe(board, index, steps):
        if index not in legal_for_board(board) or not board.ai_action_mask()[index]:
            return None
        if board.active_player != actor or board.turn_number != turn:
            return None
        step = _step(board, index)
        board._apply_prevalidated_ai_action(index, board.ai_action_mask())
        validate_game(board)
        return (*steps, step)

    def office_actions(board, extra=False):
        for i in legal_for_board(board):
            a = C.decode(i)
            if not isinstance(a, RouteInteraction):
                continue
            r = board.selected_map.routes[a.route_slot]
            if extra and a.interaction_slot >= 3:
                endpoint = (a.interaction_slot - 3) // 2
            elif not extra and a.interaction_slot in (1, 2):
                endpoint = a.interaction_slot - 1
            else:
                continue
            if endpoint < len(r.cities) and r.cities[endpoint].name in gapnames:
                yield i

    candidates = []

    def finish(board, index, prefix):
        b = deepcopy(board)
        steps = safe(b, index, prefix)
        if not steps or b.players[actor] not in b.players_who_completed_east_west:
            return
        outcome = _outcome(b, actor)
        if (only_terminal_win or outcome.terminal) and not outcome.won:
            return
        margin = outcome.margin
        if margin >= orig_margin and (not b.game_end or not b.use_mission_cards):
            candidates.append((int(b.game_end), margin - orig_margin, -len(steps), steps))

    # Don't override a different immediately winning claim.
    for i in legal:
        a = C.decode(i)
        if not isinstance(a, RouteInteraction):
            continue
        b = deepcopy(base)
        steps = safe(b, i, ())
        if steps and _outcome(b, actor).won:
            if b.players[actor] not in b.players_who_completed_east_west:
                return None
    for i in office_actions(base):
        if i in legal:
            finish(base, i, ())
    marker = C.encode(BonusMarkerInteraction(ADDITIONAL_TRADING_POST_SLOT))

    def use_marker(board, prefix):
        b = deepcopy(board)
        steps = safe(b, marker, prefix)
        if steps:
            for idx in office_actions(b, True):
                finish(b, idx, steps)

    if marker in legal:
        use_marker(base, ())
    if g.current_player.actions_remaining >= 2:
        for i in legal:
            a = C.decode(i)
            if not isinstance(a, RouteInteraction) or a.interaction_slot != 0:
                continue
            r = g.selected_map.routes[a.route_slot]
            if not r.bonus_marker or r.bonus_marker.type != "PlaceAdjacent":
                continue
            b = deepcopy(base)
            steps = safe(b, i, ())
            if steps and not b.game_end:
                use_marker(b, steps)
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[:3])[3]


def route_effort(g, p, r, shape=None):
    own = [q for q in r.posts if q.owner is p]
    holes = [q for q in r.posts if q.owner is None]
    blocked = [q for q in r.posts if q.owner not in (None, p)]
    outside = [q for rr in g.selected_map.routes if rr is not r for q in rr.posts if q.owner is p]
    stock = p.personal_supply_squares + p.personal_supply_circles
    reserve = p.general_stock_squares + p.general_stock_circles
    available_circles = (
        p.personal_supply_circles
        + p.general_stock_circles
        + sum(q.owner_piece_shape == "circle" for q in outside)
    )
    own_circle = any(q.owner_piece_shape == "circle" for q in own)
    if shape == "circle" and not own_circle and not available_circles:
        return inf
    if (
        shape == "square"
        and not any(q.owner_piece_shape == "square" for q in own)
        and not (
            p.personal_supply_squares
            + p.general_stock_squares
            + sum(q.owner_piece_shape == "square" for q in outside)
        )
    ):
        return inf
    missing = len(holes) + len(blocked)
    pay = (
        missing
        + sum(2 if q.owner_piece_shape == "circle" else 1 for q in blocked)
        + len(holes) * len(r.block_marker_owners)
    )
    # Count known route fill, potential paid income, and visible contention.
    effort = 1 + missing + len(blocked) * 0.75
    if pay > stock:
        effort += ceil(max(0, min(reserve, pay - stock)) / max(1, p.bank)) if reserve else 0
    if pay > stock + reserve + len(outside):
        effort += 4
    elif (
        holes
        and not blocked
        and len(holes) <= min(p.book, len(outside))
        and len([q for q in holes if q.required_shape == "circle"])
        <= sum(q.owner_piece_shape == "circle" for q in outside)
    ):
        effort = min(effort, 2.0)
    if shape and not any(q.owner_piece_shape == shape for q in own) and not missing:
        # A full route with the wrong office piece cannot be claimed now.
        effort += 1
    if g.map_num == 3 and r.region in ("Wales", "Scotland"):
        perm = (
            p.brown_priv_count if r.region == "Wales" else p.blue_priv_count
        ) + p.london_priv_count
        if not perm:
            effort += 2
    return effort


def city_weight(g, p, c, extra_city=None, owner=None):
    if c.has_office_owned_by(p) or c is extra_city and p is owner:
        return (0.0, inf)
    opened = [o for o in c.offices if o.controller is None]
    if c is extra_city and opened:
        opened = opened[1:]
    ordinary = inf
    if opened and c.color != DARK_GREEN:
        o = opened[0]
        priv = max(0, PRIVILEGE_COLORS.index(o.color) - PRIVILEGE_COLORS.index(p.privilege))
        ordinary = min((route_effort(g, p, r, o.shape) for r in c.routes), default=inf) + priv * 2
    can_extra = (
        c.color == DARK_GREEN
        or any(o.controller is not None and not o.place_adjacent_office for o in c.offices)
        or c is extra_city
    )
    if (
        c.color == DARK_GREEN
        and sum(o.controller is not None for o in c.offices) + int(c is extra_city) >= 10
    ):
        can_extra = False
    extra = min((route_effort(g, p, r) for r in c.routes), default=inf) if can_extra else inf
    return ordinary, extra


def city_weights(g, p, extra_city=None, owner=None):
    return {c: city_weight(g, p, c, extra_city, owner) for c in g.selected_map.cities}


def token_costs(g, p):
    held = sum(bm.type == "PlaceAdjacent" for bm in p.bonus_markers)
    visible = sorted(
        route_effort(g, p, r)
        for r in g.selected_map.routes
        if r.bonus_marker and r.bonus_marker.type == "PlaceAdjacent"
    )
    # Opportunity cost is modest but not free, and each marker can be used once.
    return [0.5] * held + [x + 0.5 for x in visible if x < inf]


def path(g, w, tokens=()):
    byname = {c.name: c for c in g.selected_map.cities}
    start, end = [byname[n] for n in g.selected_map.east_west_cities]
    heap = []
    ctr = itertools.count()
    seen = set()

    def push(cost, c, k, chain):
        if cost < inf:
            heapq.heappush(heap, (cost, next(ctr), c, k, chain))

    push(w[start][0], start, 0, ())
    if tokens:
        push(w[start][1] + tokens[0], start, 1, ())
    while heap:
        d, _, c, k, prev = heapq.heappop(heap)
        if (c, k) in seen:
            continue
        seen.add((c, k))
        chain = prev + (c,)
        if c is end:
            return d, chain, k
        for r in c.routes:
            for x in r.cities:
                if x in chain:
                    continue
                push(d + w[x][0], x, k, chain)
                if k < len(tokens) and w[x][0] > 0:
                    push(d + w[x][1] + tokens[k], x, k + 1, chain)
    return inf, (), 0


def selective_office_bonus(g, p, cities, horizon_for_game):
    prize = (7, 4, 2)[g.east_west_completed_count] if g.east_west_completed_count < 3 else 0
    if not prize:
        return {}
    data = []
    # A visible existing network, not an opening-wide office incentive.
    for rival in g.players:
        if (
            not award_available(g, rival)
            or sum(c.has_office_owned_by(rival) for c in g.selected_map.cities) < 2
        ):
            continue
        w = city_weights(g, rival)
        t = token_costs(g, rival)
        d, chain, k = path(g, w, t)
        if d == inf or d == 0:
            continue
        horizon = max(1, horizon_for_game(g) * rival.actions)
        if d > horizon or sum(c.has_office_owned_by(rival) for c in chain) < 2:
            continue
        # Defense is grounded in a real threat, not every possible opponent path.
        if rival is not p and d > max(2, rival.actions * 2):
            continue
        data.append((rival, w, t, d, horizon))
    result = {}
    for c in cities:
        attack = 0.0
        denial = 0.0
        for rival, w, t, d, h in data:
            if rival is p:
                if w[c][0] == 0:
                    continue
                after, _, _ = path(g, w | {c: (0.0, inf)}, t)
                if after < d:
                    attack = prize if after == 0 else 0.65 * prize * (exp(-after / h) - exp(-d / h))
            elif not c.has_office_owned_by(rival):
                after, _, _ = path(g, w | {c: city_weight(g, rival, c, c, p)}, t)
                if after > d:
                    denial = max(
                        denial,
                        0.8 * prize * (exp(-d / h) - (0 if after == inf else exp(-after / h))),
                    )
        if attack or denial:
            result[c] = attack + denial
    return result
