"""Bounded, observer-safe proofs for three additional marker combinations.

The planner proposes only complete same-turn interactions. It never relies on
a drawn marker, another player's response, or an unproved terminal win.
"""

from copy import deepcopy
from itertools import permutations
from math import isfinite

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_groups import post_contexts_by_slot
from game.action_schema import ADDITIONAL_TRADING_POST_SLOT, BONUS_MARKER_SLOT_BY_TYPE
from game.adaptive_goals import _public_payback_horizon
from game.adaptive_route_candidates import CandidateBudget, generate_route_candidates
from game.invariants import validate_game
from game.route_planning import (
    _observer_clone,
    _observer_knowledge,
    _outcome,
    _potential,
    _shape_index,
    _step,
)
from game.structured_actions import AbilityInteraction, BonusMarkerInteraction, RouteInteraction
from game.turn_state import TurnPhase
from map_data.constants import ACTIONS_MAX_VALUES

UPGRADE = CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["UpgradeAbility"]))
ADJACENT = CODEC.encode(BonusMarkerInteraction(ADDITIONAL_TRADING_POST_SLOT))
MAX_ROUTES = 4
MAX_DIRECT = 12
MAX_DONORS = 8
MAX_ASSIGNMENTS = 3


def _normal_target(route, player, holes):
    return (
        not route.permanent_bonus_marker
        and not route.bonus_marker
        and any(post.owner is player for post in route.posts)
        and all(post.owner in (None, player) for post in route.posts)
        and sum(post.owner is None for post in route.posts) in holes
    )


def _eligible(game, legal):
    player = game.current_player
    place = ADJACENT in legal and any(
        _normal_target(route, player, (0,)) for route in game.selected_map.routes
    )
    upgrade = UPGRADE in legal and any(
        _normal_target(route, player, (0, 1)) for route in game.selected_map.routes
    )
    move = (
        player.actions_remaining >= 2
        and any(
            route.has_permanent_bm_type == "MoveAny2" and route.is_controlled_by(player)
            for route in game.selected_map.routes
        )
        and any(_normal_target(route, player, (2,)) for route in game.selected_map.routes)
    )
    return place, upgrade, move


def possible_optional_marker_plan(game, legal):
    """Skip all expensive proof work on ordinary states lacking these workflows."""
    if (
        game.game_end
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
        or game.current_player.actions_remaining < 1
    ):
        return False
    if (
        UPGRADE not in legal
        and ADJACENT not in legal
        and (game.map_num == 1 or game.current_player.actions_remaining < 2)
    ):
        return False
    return any(_eligible(game, legal))


def _scope(board, actor, turn):
    return (
        not board.game_end
        and board.active_player == actor
        and board.current_player_index == actor
        and board.turn_number == turn
        and not board.pending_bonus_markers
        and not board.replace_bonus_marker
        and board.pending_exchange_marker is None
    )


def _apply(board, actor, turn, index, legal):
    if not _scope(board, actor, turn) or index not in legal(board):
        return None
    mask = board.ai_action_mask()
    if not mask[index]:
        return None
    binding = _step(board, index)
    board._apply_prevalidated_ai_action(index, mask)
    validate_game(board)
    return binding


def _finished(board, actor):
    return (
        not board.has_pending_immediate_workflow
        and not board.pending_bonus_markers
        and not board.replace_bonus_marker
        and board.pending_exchange_marker is None
        and not board.game_end_pending_immediate_resolution
        and (not board.game_end or _outcome(board, actor).won)
    )


def _value(initial, outcome, horizon, paid, marker_cost=0.0):
    if outcome.won:
        return float("inf")
    # Actual public margin, plus a limited value for actual developed
    # capability when time remains. Keys and maxed points are already scored.
    future = 0.0
    if horizon > 1:
        future += min(3, horizon - 1) * (
            ACTIONS_MAX_VALUES[outcome.upgrades[0]] - ACTIONS_MAX_VALUES[initial.upgrades[0]]
        )
        future += min(1.0, (horizon - 1) / 2) * (outcome.upgrades[2] - initial.upgrades[2])
        future += 0.5 * sum(outcome.upgrades[i] > initial.upgrades[i] for i in (1, 3))
    return outcome.margin - initial.margin + future - marker_cost - 0.25 * max(0, paid - 1)


def _targets(board, holes):
    player = board.current_player
    routes = [
        (
            sum(post.owner is None for post in route.posts),
            -int(any(city.upgrade_city_type for city in route.cities)),
            ri,
        )
        for ri, route in enumerate(board.selected_map.routes)
        if _normal_target(route, player, holes) and _potential(route, player)
    ]
    return tuple(ri for _, _, ri in sorted(routes)[:MAX_ROUTES])


def _certified_claims(board, q, legal, *, holes=(0, 1), include_other=False):
    routes = list(_targets(board, holes))
    if include_other:
        from game.strategic_coach import strategic_goal_candidates

        # Include a couple of highly ranked ordinary alternatives even if a
        # fully empty route can be filled by the remaining resource capacity.
        for goal in strategic_goal_candidates(board, tuple(legal(board)), q):
            if goal.route is None or goal.route in routes or goal.claim_index is None:
                continue
            route = board.selected_map.routes[goal.route]
            if (
                route.bonus_marker
                or route.permanent_bonus_marker
                or any(post.owner not in (None, board.current_player) for post in route.posts)
                or goal.paid_cost > board.current_player.actions_remaining
            ):
                continue
            routes.append(goal.route)
            if len(routes) >= MAX_ROUTES + 2:
                break
    if not routes:
        return ()
    return tuple(
        proof
        for proof in generate_route_candidates(
            board,
            requested_routes=routes,
            legal_for_board=legal,
            q_scores=q,
            budget=CandidateBudget(max_clones=20, max_steps=50, max_nodes=256),
            max_routes=min(MAX_ROUTES + 2, len(routes)),
            split_move=True,
        )
        if proof.status == "certified"
        and not proof.pending_claim
        and (not proof.terminal or proof.sole_public_win)
    )


def _ordinary_value(base, actor, turn, legal_indices, q, legal, initial, horizon):
    """Compare known ordinary alternatives; preserve any immediately proved win."""
    direct = [index for index in legal_indices if isinstance(CODEC.decode(index), RouteInteraction)]
    if len(direct) > MAX_DIRECT:
        return float("inf")
    value = 0.0
    for index in direct:
        route = base.selected_map.routes[CODEC.decode(index).route_slot]
        if route.bonus_marker:
            # A direct claim of a visible marker may end the game or reveal a
            # follow-up outside our proof scope. Never simulate a hidden draw.
            return float("inf")
        branch = deepcopy(base)
        if _apply(branch, actor, turn, index, legal) is None:
            continue
        outcome = _outcome(branch, actor)
        if (
            outcome.won
            or branch.game_end_pending_immediate_resolution
            or (outcome.terminal and branch.use_mission_cards)
        ):
            return float("inf")
        if not outcome.terminal and outcome.margin >= initial.margin:
            # A permanent marker's mandatory continuation is not assumed;
            # count only the actual office/VP/ability achieved so far.
            value = max(value, _value(initial, outcome, horizon, 1))
    for proof in _certified_claims(base, q, legal, holes=(0, 1, 2, 3, 4), include_other=True):
        if proof.sole_public_win:
            return float("inf")
        branch = deepcopy(base)
        if all(_apply(branch, actor, turn, index, legal) for index in proof.steps) and _finished(
            branch, actor
        ):
            value = max(value, _value(initial, _outcome(branch, actor), horizon, proof.paid))
    return value


def _adjacent_plans(base, actor, turn, legal, horizon):
    from game.east_west_planning import one_gap_cities

    board = deepcopy(base)
    activation = _apply(board, actor, turn, ADJACENT, legal)
    if activation is None or not board.waiting_for_bm_place_adjacent:
        return
    # Save an especially useful near-term East–West token unless the
    # certified ordinary alternative actually earns enough to justify it.
    cost = 5.0 if one_gap_cities(base, base.current_player) else (2.0 if horizon > 1 else 1.0)
    choices = [
        i
        for i in legal(board)
        if isinstance(CODEC.decode(i), RouteInteraction)
        and _normal_target(
            board.selected_map.routes[CODEC.decode(i).route_slot], board.current_player, (0,)
        )
    ]
    if len(choices) > MAX_DIRECT:
        return
    for index in choices:
        branch = deepcopy(board)
        claim = _apply(branch, actor, turn, index, legal)
        if claim is not None and _finished(branch, actor):
            yield branch, (activation, claim), cost


def _upgrade_plans(base, actor, turn, q, legal, horizon):
    board = deepcopy(base)
    activation = _apply(board, actor, turn, UPGRADE, legal)
    if activation is None or not board.waiting_for_bm_upgrade_ability:
        return
    for index in legal(board):
        if not isinstance(CODEC.decode(index), AbilityInteraction):
            continue
        improved = deepcopy(board)
        ability = _apply(improved, actor, turn, index, legal)
        if ability is None or not _finished(improved, actor):
            continue
        cost = 2.0 if horizon > 1 else 1.0
        # Value this choice by itself as an alternative to consuming the
        # marker for a different ability + claim, but do not commit such a
        # marker-only prefix; the live policy already has that option.
        yield improved, (activation, ability), cost
        if not _scope(improved, actor, turn) or improved.turn_phase is not TurnPhase.ACTIONS:
            continue
        # Every ability is tested via its actual returned piece, privilege,
        # and current paid capacity. A repeated Actions step grants nothing.
        for proof in _certified_claims(improved, q, legal):
            end = deepcopy(improved)
            prefix = (activation, ability)
            suffix = []
            for step in proof.steps:
                binding = _apply(end, actor, turn, step, legal)
                if binding is None:
                    break
                suffix.append(binding)
            else:
                if _finished(end, actor):
                    yield end, (*prefix, *suffix), cost


def _donor_assignment(board, target_slot, actor, turn, legal):
    """Bounded exact same-country/shape assignment using only safe own donors."""
    player = board.current_player
    target = board.selected_map.routes[target_slot]
    contexts = post_contexts_by_slot(board)
    holes = [
        (slot, post)
        for slot, (ri, _, post) in enumerate(contexts)
        if ri == target_slot and post.owner is None
    ]
    if len(holes) != 2:
        return
    donors = []
    permission = set(legal(board))
    for slot, (ri, route, post) in enumerate(contexts):
        if ri == target_slot or post.owner is not player:
            continue
        own = sum(p.owner is player for p in route.posts)
        if _potential(route, player) and own >= len(route.posts) - 1:
            continue
        if any(
            sum(p.owner is other for p in route.posts) >= len(route.posts) - 1
            for other in board.players
            if other is not player
        ):
            continue
        index = _shape_index(slot, post.owner_piece_shape)
        if index in permission:
            donors.append((own, slot, post.owner_piece_shape, post.region))
    donors.sort()
    tried = 0
    for pair in permutations(donors[:MAX_DONORS], 2):
        if pair[0][1] == pair[1][1]:
            continue
        for destinations in permutations(holes):
            if not all(
                post.required_shape in (None, donor[2])
                and (board.map_num != 3 or donor[3] == post.region)
                and (board.map_num == 3 or player.is_valid_region_transition(donor[3], post.region))
                for donor, (_, post) in zip(pair, destinations, strict=True)
            ):
                continue
            if tried >= MAX_ASSIGNMENTS:
                return
            tried += 1
            branch = deepcopy(board)
            steps = []
            indices = tuple(_shape_index(d[1], d[2]) for d in pair) + tuple(
                _shape_index(slot, d[2]) for d, (slot, _) in zip(pair, destinations, strict=True)
            )
            for index in indices:
                binding = _apply(branch, actor, turn, index, legal)
                if binding is None:
                    break
                steps.append(binding)
            else:
                if (
                    _scope(branch, actor, turn)
                    and branch.turn_phase is TurnPhase.ACTIONS
                    and branch.selected_map.routes[target_slot].is_controlled_by(
                        branch.current_player
                    )
                ):
                    yield branch, tuple(steps)
                    # The first successful assignment is enough; alternative
                    # identical placements cannot justify more search.
                    return


def _move_any2_plans(base, actor, turn, legal):
    moves = [
        index
        for index in legal(base)
        if isinstance(CODEC.decode(index), RouteInteraction)
        and base.selected_map.routes[CODEC.decode(index).route_slot].has_permanent_bm_type
        == "MoveAny2"
    ]
    if len(moves) > MAX_DIRECT:
        return
    for index in moves:
        if CODEC.decode(index).interaction_slot not in (0, 1, 2):
            continue
        branch = deepcopy(base)
        first = _apply(branch, actor, turn, index, legal)
        if first is None or not branch.waiting_for_bm_move_any_2 or not _scope(branch, actor, turn):
            continue
        if branch.active_player != actor or branch.turn_phase is not TurnPhase.BONUS_MARKER_CHOICE:
            continue
        for target in _targets(branch, (2,)):
            for middle, move in _donor_assignment(branch, target, actor, turn, legal):
                for claim in legal(middle):
                    action = CODEC.decode(claim)
                    if not isinstance(action, RouteInteraction) or action.route_slot != target:
                        continue
                    end = deepcopy(middle)
                    final = _apply(end, actor, turn, claim, legal)
                    if final is not None and _finished(end, actor):
                        yield end, (first, *move, final), 0.0


def productive_optional_marker_plan(
    game, legal_indices, q, legal_for_board, *, only_terminal_win=False
):
    """Return complete legal bindings only for worthwhile, public combinations."""
    if not possible_optional_marker_plan(game, legal_indices):
        return None
    if q is not None and not all(isfinite(q[i]) for i in legal_indices):
        return None
    place, upgrade, move = _eligible(game, legal_indices)
    actor, turn = game.active_player, game.turn_number
    knowledge = _observer_knowledge(game, actor)
    if knowledge is None:
        return None
    base = _observer_clone(game, actor, knowledge)
    initial = _outcome(base, actor)
    initial_paid = base.current_player.paid_actions_spent_this_turn
    horizon = _public_payback_horizon(base)
    baseline = _ordinary_value(
        base, actor, turn, legal_indices, q, legal_for_board, initial, horizon
    )
    if baseline == float("inf"):
        return None
    generators = []
    if place:
        generators.append(_adjacent_plans(base, actor, turn, legal_for_board, horizon))
    standalone_upgrade = float("-inf")
    if upgrade:
        upgrades = tuple(_upgrade_plans(base, actor, turn, q, legal_for_board, horizon))
        standalone_upgrade = max(
            (
                _value(initial, _outcome(board, actor), horizon, 0, cost)
                for board, bindings, cost in upgrades
                if len(bindings) == 2
            ),
            default=float("-inf"),
        )
        generators.append(
            ((board, bindings, cost) for board, bindings, cost in upgrades if len(bindings) > 2)
        )
    if move:
        generators.append(_move_any2_plans(base, actor, turn, legal_for_board))
    results = []
    for generator in generators:
        for board, bindings, cost in generator:
            outcome = _outcome(board, actor)
            if only_terminal_win and not outcome.won:
                continue
            paid = board.players[actor].paid_actions_spent_this_turn - initial_paid
            value = _value(initial, outcome, horizon, paid, cost)
            comparison = (
                max(baseline, standalone_upgrade)
                if bindings[0].action_index == UPGRADE
                else baseline
            )
            if paid < 1 or not (
                outcome.won
                or outcome.score >= initial.score
                and outcome.margin >= initial.margin
                and value > comparison + 0.25
            ):
                continue
            results.append(((int(outcome.won), value, -paid, -len(bindings)), bindings))
    return max(results, key=lambda result: result[0])[1] if results else None
