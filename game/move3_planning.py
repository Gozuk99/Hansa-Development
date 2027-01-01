"""Bounded public proof of a productive held Move3 marker.

Only remove opposing pieces from a route the actor already occupies, keep the
relocated pieces away from valuable/risky rival setups, and commit only a
same-turn engine-certified claim. This is a planner, not a reward change.
"""

from copy import deepcopy
from math import isfinite

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.adaptive_goals import _office_estimates, _public_payback_horizon, _route_goals
from game.adaptive_route_candidates import CandidateBudget, generate_route_candidates
from game.invariants import validate_game
from game.route_planning import _observer_clone, _observer_knowledge, _outcome, _step
from game.structured_actions import (
    BonusMarkerInteraction,
    ControlInteraction,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase

MOVE3 = CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["Move3"]))
MAX_TARGETS = 3
MAX_ALTERNATIVES = 4
MAX_DIRECT_CLAIMS = 12
MARKER_OPPORTUNITY_COST = 1.0


def _paid_route_lower_bound(player, holes, outside):
    # A paid Move followed by a claim may fill multiple holes at once.
    movable = min(player.book, outside, holes)
    return 1 + int(movable > 0) + holes - movable


def _post_action(board, route, post, legal):
    return next(
        (
            index
            for index in legal(board)
            if isinstance(CODEC.decode(index), PostInteraction)
            and board.post_context(CODEC.decode(index).post_slot) == (route, post)
        ),
        None,
    )


def _safe_destination(board, target, legal):
    """Choose an actually legal, low-opportunity relocation destination.

    Do not occupy the actor's setups, complete/advance another route for the
    relocated owner, or give them an upgrade/BM route or their printed VP farm.
    Prefer interference with a different rival over a speculative empty route.
    """
    _shape, owner, _region = board.current_player.holding_pieces[0]
    choices = []
    for index in legal(board):
        action = CODEC.decode(index)
        if not isinstance(action, PostInteraction):
            continue
        route, post = board.post_context(action.post_slot)
        if (
            route is target
            or post.owner is not None
            or route.bonus_marker
            or route.permanent_bonus_marker
            or len(route.posts) < 3
            or any(city.upgrade_city_type for city in route.cities)
            or any(city.determine_controller() is owner for city in route.cities)
            or any(p.owner in (owner, board.current_player) for p in route.posts)
        ):
            continue
        # A route already occupied by another rival makes them obstruct one
        # another. One piece on an otherwise empty three/four-post route is
        # permitted; never create a near-complete same-owner setup.
        occupied = sum(p.owner is not None for p in route.posts)
        choices.append((int(occupied == 0), -occupied, -len(route.posts), index))
    return min(choices)[-1] if choices else None


def _clear_route(base, actor, route_slot, legal):
    board = deepcopy(base)
    player = board.players[actor]
    target = board.selected_map.routes[route_slot]
    steps = []
    turn = board.turn_number

    def apply(index):
        if (
            index is None
            or board.game_end
            or board.active_player != actor
            or board.current_player_index != actor
            or board.turn_number != turn
            or index not in legal(board)
        ):
            return False
        mask = board.ai_action_mask()
        if not mask[index]:
            return False
        steps.append(_step(board, index))
        board._apply_prevalidated_ai_action(index, mask)
        validate_game(board)
        return True

    blockers = [post for post in target.posts if post.owner not in (None, player)]
    if not 0 < len(blockers) <= 3 or not apply(MOVE3):
        return None
    for post in blockers:
        if not apply(_post_action(board, target, post, legal)):
            return None
    if player.pieces_to_pickup:
        finish = next(
            (
                index
                for index in legal(board)
                if isinstance(CODEC.decode(index), ControlInteraction)
            ),
            None,
        )
        if not apply(finish):
            return None
    while player.holding_pieces:
        index = _safe_destination(board, target, legal)
        if not apply(index):
            return None
    if board.turn_phase is not TurnPhase.ACTIONS or any(
        post.owner not in (None, player) for post in target.posts
    ):
        return None
    return board, tuple(steps)


def _estimates(board, route_slot, cost, *, context=None):
    player = board.current_player
    route = board.selected_map.routes[route_slot]
    if context is None:
        network = board.calculate_largest_network(player)
        horizon = _public_payback_horizon(board)
        offices = _office_estimates(board, player, network)
    else:
        network, horizon, offices = context
    return {
        claim: (gain, saved if horizon > 1 else 0, kind)
        for claim, gain, saved, _, kind in _route_goals(
            board,
            route_slot,
            route,
            player,
            [post for post in route.posts if post.owner is player],
            network,
            horizon,
            cost,
            offices,
        )
    }


def _proofs(board, route_slot, q, legal, *, conservative=False):
    for proof in generate_route_candidates(
        board,
        requested_routes=(route_slot,),
        q_scores=q,
        legal_for_board=legal,
        budget=CandidateBudget(max_clones=8, max_steps=25, max_nodes=128),
        max_routes=1,
    ):
        if (
            proof.status != "certified"
            or proof.pending_claim
            or proof.paid <= 0
            or proof.terminal
            and not proof.sole_public_win
            or not proof.sole_public_win
            and (
                proof.margin_delta < 0
                or conservative
                and any(delta > 0 for delta in proof.opponent_vp_delta)
            )
        ):
            continue
        if proof.sole_public_win or (
            proof.score_delta > 0
            or proof.offices_delta
            or proof.markers_delta
            or any(delta > 0 for delta in proof.upgrades_delta)
        ):
            yield proof


def _value(board, proof, rate, marker_cost=0.0):
    gain, saved, kind = _estimates(board, proof.goal.route, proof.paid).get(
        proof.goal.claim, (0, 0, "")
    )
    value = max(proof.margin_delta, gain) + rate * saved
    if kind == "Actions" and board.current_player.actions == 2 and saved > 0:
        value *= 1.2
    return value / (proof.paid + marker_cost)


def productive_move3_plan(game, legal_indices, q, legal_for_board, *, only_terminal_win=False):
    """Return a complete live-mask-verified marker/claim sequence or no plan.

    The ordinary alternative is searched first over bounded, realistic routes.
    A marker-funded claim must beat it after charging one paid-action equivalent
    for losing the marker's future flexibility. Ties conserve the marker.
    The terminal-only mode arbitrates between simultaneously held markers:
    only a certified sole public win may preempt another marker plan.
    """
    if (
        game.game_end
        or only_terminal_win
        and game.use_mission_cards
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
        or game.current_player.actions_remaining < 2
        or MOVE3 not in legal_indices
        or q is not None
        and not all(isfinite(q[index]) for index in legal_indices)
    ):
        return None
    actor = game.active_player
    player = game.current_player
    targets, alternatives = [], []
    deployed = sum(
        post.owner is player for route in game.selected_map.routes for post in route.posts
    )
    # Avoid the graph/score estimates entirely when the held marker cannot
    # clear an occupied route within the remaining paid-action lower bound.
    eligible = []
    for ri, route in enumerate(game.selected_map.routes):
        if route.permanent_bonus_marker:
            continue
        own = sum(post.owner is player for post in route.posts)
        blocked = sum(post.owner not in (None, player) for post in route.posts)
        holes = len(route.posts) - own
        lower = _paid_route_lower_bound(player, holes, deployed - own)
        if lower > player.actions_remaining or blocked and (not own or blocked > 3):
            continue
        eligible.append((ri, own, blocked, holes, lower))
    if not any(blocked for _, _, blocked, _, _ in eligible):
        return None
    network = game.calculate_largest_network(player)
    context = network, _public_payback_horizon(game), _office_estimates(game, player, network)
    for ri, own, blocked, holes, lower in eligible:
        estimates = _estimates(game, ri, lower, context=context)
        if not estimates:
            continue
        promise = max((gain + saved for gain, saved, _ in estimates.values()), default=0)
        if own and 0 < blocked <= 3 and promise > 0:
            targets.append((-promise / lower, blocked, ri))
        elif not blocked:
            # Do not miss a ready legal claim when bounding alternatives.
            alternatives.append((int(holes != 0), -promise / lower, ri))
    if not targets or sum(not pending for pending, _, _ in alternatives) > MAX_ALTERNATIVES:
        return None
    knowledge = _observer_knowledge(game, actor)
    if knowledge is None:
        return None

    base = _observer_clone(game, actor, knowledge)
    # Compare ready claims directly even when their marker workflow prevents
    # the ordinary route proof from certifying the complete aftermath.
    # Never override a ready public win or an ending whose mandatory/private
    # resolution makes its winner uncertain.
    direct = [index for index in legal_indices if isinstance(CODEC.decode(index), RouteInteraction)]
    if len(direct) > MAX_DIRECT_CLAIMS:
        return None
    direct_values = []
    initial = _outcome(base, actor)
    for index in direct:
        branch = deepcopy(base)
        mask = branch.ai_action_mask()
        if not mask[index] or index not in legal_for_board(branch):
            continue
        branch._apply_prevalidated_ai_action(index, mask)
        validate_game(branch)
        after = _outcome(branch, actor)
        if (
            after.won
            or branch.game_end_pending_immediate_resolution
            or after.terminal
            and branch.use_mission_cards
        ):
            return None
        if after.terminal or after.margin < initial.margin:
            continue
        route_slot = CODEC.decode(index).route_slot
        gain, saved, kind = _estimates(game, route_slot, 1, context=context).get(index, (0, 0, ""))
        direct_values.append((max(after.margin - initial.margin, gain), saved, kind))

    # Use actual proved no-marker claims to price the opportunity cost of
    # consuming a scarce bonus marker and of passing over the ordinary goal.
    ordinary = []
    for _, _, ri in sorted(alternatives)[:MAX_ALTERNATIVES]:
        ordinary.extend(_proofs(game, ri, q, legal_for_board))
    if any(proof.sole_public_win for proof in ordinary):
        return None
    # A lucrative one-off network bridge does not mean every future action
    # is equally lucrative. Keep the marginal paid-action conversion bounded.
    rate = min(2.0, max(1.0, max((p.margin_delta / p.paid for p in ordinary), default=0.0)))
    baseline = max(
        max((_value(game, p, rate) for p in ordinary), default=0.0),
        max(
            (
                (gain + rate * saved)
                * (1.2 if kind == "Actions" and player.actions == 2 and saved > 0 else 1.0)
                for gain, saved, kind in direct_values
            ),
            default=0.0,
        ),
    )
    results = []
    for _, _, ri in sorted(targets)[:MAX_TARGETS]:
        cleared = _clear_route(base, actor, ri, legal_for_board)
        if cleared is None:
            continue
        board, prefix = cleared
        for proof in _proofs(board, ri, q, legal_for_board, conservative=True):
            if proof.method not in ("move", "place", "claim") or (
                only_terminal_win and not proof.sole_public_win
            ):
                continue
            value = _value(board, proof, rate, MARKER_OPPORTUNITY_COST)
            if not proof.sole_public_win and value <= max(0.75, baseline):
                continue
            results.append(
                (
                    (
                        int(proof.sole_public_win),
                        value,
                        proof.margin_delta,
                        -len(prefix),
                        -ri,
                    ),
                    (*prefix, *proof.bindings),
                )
            )
    return max(results, key=lambda item: item[0])[1] if results else None
