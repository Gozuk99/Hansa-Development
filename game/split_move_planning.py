"""Bounded public split-Move recovery proposals; engine certifies every step."""

from game.action_codec import DEFAULT_ACTION_CODEC as C
from game.action_groups import post_contexts_by_slot
from game.route_planning import _potential, _shape_index
from map_data.constants import UPGRADE_MAX_VALUES

MAX_PAIR_CHECKS = 8192


def extend_move_prefix(game, route_slot, permitted, base):
    """Fill the claimed route and use spare pickups for useful public-board changes."""
    p = game.current_player
    contexts = post_contexts_by_slot(game)
    n = len(base) // 2
    pickups = [C.decode(i).post_slot for i in base[:n]]
    drops = [C.decode(i).post_slot for i in base[n:]]
    pairlist = list(zip(pickups, drops))
    if n >= p.book:
        return base
    playerlist = list(game.players)
    owner = [post.owner for _, _, post in contexts]
    shapes = [post.owner_piece_shape for _, _, post in contexts]
    slots = {}
    for i, (ri, r, q) in enumerate(contexts):
        slots.setdefault(ri, []).append(i)
    movable = [
        i
        for i, (_, _, q) in enumerate(contexts)
        if owner[i] is p and _shape_index(i, shapes[i]) in permitted
    ]
    empty = [i for i, (_, _, q) in enumerate(contexts) if owner[i] is None]
    capacity = min(p.book, len(movable))
    if capacity <= n:
        return base
    for i, j in pairlist:
        owner[j], shapes[j] = p, shapes[i]
        owner[i], shapes[i] = None, None
    # The primary route will immediately clear; do not assign other pickups to it.
    for i in slots[route_slot]:
        owner[i], shapes[i] = None, None

    def payoff(r, seat):
        v = sum(c.determine_controller() is seat for c in r.cities)
        if r.bonus_marker:
            v += 4 if r.bonus_marker.type in ("4Actions", "3Actions", "UpgradeAbility") else 2
        if r.permanent_bonus_marker:
            v += 1.5
        if any(
            c.has_empty_office() and seat.player_can_claim_office(c.get_next_open_office_color())
            for c in r.cities
        ):
            v += 2
        for c in r.cities:
            for up in c.upgrade_city_type:
                if (
                    up.lower() in UPGRADE_MAX_VALUES
                    and getattr(seat, up.lower()) != UPGRADE_MAX_VALUES[up.lower()]
                ):
                    v += 3 if up == "Actions" and seat.actions < 3 else 1.5
        return v

    values = {
        (ri, seat): payoff(game.selected_map.routes[ri], seat)
        for ri in slots
        for seat in playerlist
    }

    def potential(ri, seat):
        vals = [owner[i] for i in slots[ri]]
        size = len(vals)
        own = vals.count(seat)
        blocked = sum(x not in (seat, None) for x in vals)
        holes = vals.count(None)
        value = values[ri, seat]
        if not value:
            return 0.0
        if seat is p:
            # Real setup, not a bonus for random coverage.
            return value * (own / size) ** 2 / (1 + blocked)
        # Any rival could fill a route via Move, but closer routes with a real
        # presence and insufficient displacement resources are much more urgent.
        supply = seat.personal_supply_squares + seat.personal_supply_circles
        gs = seat.general_stock_squares + seat.general_stock_circles
        fees = sum(
            3 if shapes[i] == "circle" else 2 for i in slots[ri] if owner[i] not in (seat, None)
        )
        costs = 1 + blocked + holes
        if holes and not blocked and holes <= seat.book:
            costs = min(costs, 2)
        if fees > supply:
            costs += 1 if fees <= supply + gs else 3
        if blocked and costs > seat.actions:
            return 0.15 * value * (own / size)
        return value * (0.15 + 0.85 * (own / size) ** 2) / max(1, costs - 1)

    def score(ri):
        x = potential(ri, p)
        for seat in playerlist:
            if seat is p:
                continue
            distance = (seat.order - p.order) % len(playerlist)
            x -= potential(ri, seat) * (1.0 if distance == 1 else 0.45)
        return x

    initial_pickups = set(pickups)
    initial_drops = set(drops)
    pair_checks = 0
    for _ in range(capacity - n):
        before_scores = {ri: score(ri) for ri in slots}
        best = None
        for i in movable:
            if i in initial_pickups or owner[i] is not p:
                continue
            ri, source, post = contexts[i]
            if ri == route_slot:
                continue
            own = sum(owner[k] is p for k in slots[ri])
            other = max(
                (sum(owner[k] is seat for k in slots[ri]) for seat in playerlist if seat is not p),
                default=0,
            )
            if _potential(source, p) and own == len(slots[ri]) or other >= len(slots[ri]) - 1:
                continue
            sh = shapes[i]
            for j in empty:
                if j in initial_drops or owner[j] is not None:
                    continue
                rj, _, dest = contexts[j]
                if (
                    ri == rj
                    or rj == route_slot
                    or dest.required_shape not in (None, sh)
                    or not p.is_valid_region_transition(post.region, dest.region)
                ):
                    continue
                pair_checks += 1
                if pair_checks > MAX_PAIR_CHECKS:
                    return None
                before = before_scores[ri] + before_scores[rj]
                owner[i], shapes[i] = None, None
                owner[j], shapes[j] = p, sh
                gain = score(ri) + score(rj) - before
                owner[i], shapes[i] = p, sh
                owner[j], shapes[j] = None, None
                if gain > 0.05 and (best is None or (gain, -i, -j) > best[:3]):
                    best = (gain, -i, -j, i, j, sh)
        if best is None:
            return None
        _, _, _, i, j, sh = best
        pairlist.append((i, j))
        initial_pickups.add(i)
        initial_drops.add(j)
        owner[i], shapes[i] = None, None
        owner[j], shapes[j] = p, sh
    return tuple(_shape_index(i, contexts[i][2].owner_piece_shape) for i, j in pairlist) + tuple(
        _shape_index(j, contexts[i][2].owner_piece_shape) for i, j in pairlist
    )
