"""Prove a new Britannia regional permission immediately pays off this turn."""

from copy import deepcopy
from math import isfinite

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_grant_combos import (
    _direct_win_or_uncertain,
    _other_single_value,
    _perform,
    _receipt_value,
    _same_turn,
    _search,
    _value,
)
from game.action_groups import post_contexts_by_slot
from game.adaptive_goals import _public_payback_horizon
from game.route_planning import _observer_clone, _observer_knowledge, _outcome
from game.structured_actions import PostInteraction, RouteInteraction
from game.turn_state import TurnPhase

CAPITAL_REGIONS = {
    "Cardiff": {"Wales"},
    "Carlisle": {"Scotland"},
    "London": {"Wales", "Scotland"},
}
MAX_CAPITAL_CLAIMS = 6
MAX_TARGETS = 4
MAX_CLAIMS_PER_TARGET = 4
MAX_CLONES = 32


def _available_permission(player, region):
    return (
        player.brown_priv_count if region == "Wales" else player.blue_priv_count
    ) + player.london_priv_count


def _regional_targets(game):
    player = game.current_player
    post_slots = {post: i for i, (_, _, post) in enumerate(post_contexts_by_slot(game))}
    for slot, route in enumerate(game.selected_map.routes):
        if (
            route.region not in ("Wales", "Scotland")
            or _available_permission(player, route.region)
            or route.bonus_marker
            or route.permanent_bonus_marker
            or route.block_marker_owners
            or any(post.owner not in (None, player) for post in route.posts)
        ):
            continue
        holes = [post for post in route.posts if post.owner is None]
        if len(holes) == 1 and len(route.posts) > 1:
            yield slot, post_slots[holes[0]], route.region


def _capital_claims(game, legal, regions):
    player = game.current_player
    for index in legal:
        action = CODEC.decode(index)
        if not isinstance(action, RouteInteraction) or action.interaction_slot not in (1, 2):
            continue
        route = game.selected_map.routes[action.route_slot]
        if route.bonus_marker or route.permanent_bonus_marker:
            continue
        city = route.cities[action.interaction_slot - 1]
        offered = CAPITAL_REGIONS.get(city.name, set())
        if not offered.intersection(regions):
            continue
        rightmost = next(
            (
                office.controller
                for office in reversed(city.offices)
                if office.controller is not None
            ),
            None,
        )
        if rightmost is not player:
            yield index, offered


def possible_regional_permission_plan(game, legal):
    """Avoid cloning unless a ready office and unfillable one-gap route coexist."""
    if (
        game.game_end
        or game.map_num != 3
        or game.current_player.actions_remaining < 3
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
        or game.has_pending_immediate_workflow
        or game.replace_bonus_marker
    ):
        return False
    regions = {region for _, _, region in _regional_targets(game)}
    return bool(regions and next(_capital_claims(game, legal, regions), None) is not None)


def regional_permission_plan(game, legal, q, legal_for_board, *, only_terminal_win=False):
    """Prove capital Office → newly legal placement → productive regional claim.

    Acquiring permission does not assert durable city control. The live engine
    establishes rightmost ownership and consumes the actual regional privilege,
    including any spent or shared permission. Compare public actual margin and
    bounded existing same-turn alternatives before committing.
    """
    legal = tuple(legal)
    if not possible_regional_permission_plan(game, legal) or (
        q is not None and not all(isfinite(q[index]) for index in legal)
    ):
        return None
    if (
        only_terminal_win
        and max(p.score for p in game.players) < 15
        and (
            game.selected_map.max_full_cities
            - sum(city.city_is_full() for city in game.selected_map.cities)
            > 2
        )
    ):
        return None
    actor, turn = game.active_player, game.turn_number
    knowledge = _observer_knowledge(game, actor)
    if knowledge is None:
        return None
    base = _observer_clone(game, actor, knowledge)
    original = _outcome(base, actor)
    horizon = _public_payback_horizon(base)
    if _direct_win_or_uncertain(base, actor, turn, legal_for_board):
        return None
    targets = tuple(_regional_targets(game))[:MAX_TARGETS]
    regions = {region for _, _, region in targets}
    capitals = list(_capital_claims(game, legal, regions))
    if len(capitals) > MAX_CAPITAL_CLAIMS:
        return None
    clones = 0

    def clone(board):
        nonlocal clones
        if clones >= MAX_CLONES:
            return None
        clones += 1
        return deepcopy(board)

    candidates = []
    for claim, offered in capitals:
        after_office = clone(base)
        if after_office is None:
            break
        first = _perform(after_office, actor, turn, claim, legal_for_board)
        if first is None or not _same_turn(after_office, actor, turn):
            continue
        for route_slot, post_slot, region in targets:
            if region not in offered or not _available_permission(
                after_office.current_player, region
            ):
                continue
            placements = [
                index
                for index in legal_for_board(after_office)
                if isinstance(CODEC.decode(index), PostInteraction)
                and CODEC.decode(index).post_slot == post_slot
                and index not in legal
            ]
            for placement in placements:
                filled = clone(after_office)
                if filled is None:
                    break
                second = _perform(filled, actor, turn, placement, legal_for_board)
                if second is None or not _same_turn(filled, actor, turn):
                    continue
                followups = [
                    index
                    for index in legal_for_board(filled)
                    if isinstance(CODEC.decode(index), RouteInteraction)
                    and CODEC.decode(index).route_slot == route_slot
                ][:MAX_CLAIMS_PER_TARGET]
                for followup in followups:
                    end = clone(filled)
                    if end is None:
                        break
                    final = _perform(end, actor, turn, followup, legal_for_board)
                    if (
                        final is None
                        or end.has_pending_immediate_workflow
                        or end.pending_bonus_markers
                        or end.replace_bonus_marker
                    ):
                        continue
                    outcome = _outcome(end, actor)
                    if outcome.terminal and (not outcome.won or outcome.margin <= 0):
                        continue
                    if only_terminal_win and not outcome.won:
                        continue
                    if outcome.score <= original.score or outcome.margin <= original.margin:
                        continue
                    value = _value(original, outcome, horizon)
                    candidates.append(
                        (
                            value,
                            outcome.margin,
                            outcome.score,
                            -claim,
                            -placement,
                            -followup,
                            (first, second, final),
                        )
                    )
    if not candidates:
        return None
    best = max(candidates, key=lambda item: item[:-1])
    if best[0] == float("inf"):
        return best[-1]

    # Search the existing short ordinary claims and a few full legal Move or
    # place/claim alternatives, not imaginary future benefits from permission.
    initial_paid = base.current_player.paid_actions_spent_this_turn
    single, pairs = _search(base, actor, turn, legal_for_board, q, original, horizon, initial_paid)
    other = _other_single_value(base, actor, legal_for_board, q, original, horizon)
    alternative_value = max(
        0.0,
        _value(original, single[3], horizon) if single else 0.0,
        _receipt_value(other, original, horizon) if other else 0.0,
        max((_value(original, outcome, horizon) for outcome, *_ in pairs), default=0.0),
    )
    return best[-1] if best[0] > alternative_value + 0.25 else None
