"""Bounded same-turn two-claim proof for held +3/+4 Actions markers.

Only near-ready, unblocked routes are considered. Claims that would require a
hidden draw, a different player's response, or a new turn are not chained.
This is an optional action-selection helper; it has no reward or rule effects.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.adaptive_goals import _public_payback_horizon
from game.adaptive_route_candidates import CandidateBudget, generate_route_candidates
from game.invariants import validate_game
from game.route_planning import RoutePlanStep, _observer_clone, _observer_knowledge, _outcome, _step
from game.strategic_coach import grant_plan, strategic_goal_candidates
from game.structured_actions import BonusMarkerInteraction, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from map_data.constants import ACTIONS_MAX_VALUES

# Independent of hardware timing. A first branch evaluates at most six claims,
# then at most three surviving first branches each consider three second claims.
FIRST_LIMIT = 6
SECOND_LIMIT = 3
FIRST_BRANCH_LIMIT = 3
DIRECT_WIN_LIMIT = 12


@dataclass(frozen=True)
class ActionGrantProof:
    steps: tuple[int, ...]
    bindings: tuple[RoutePlanStep, ...]
    claims: tuple[int, ...]
    paid: int
    score_delta: int
    margin_delta: int


def _short_route(route, player):
    own = sum(post.owner is player for post in route.posts)
    return (
        not route.permanent_bonus_marker
        and not route.bonus_marker
        and own >= len(route.posts) - 1
        and own > 0
        and all(post.owner in (None, player) for post in route.posts)
    )


def possible_grant_combo(game):
    """Cheap public prefilter used before attempting any clone or policy ranking."""
    player = game.current_player
    return (
        not game.game_end
        and game.turn_phase is TurnPhase.ACTIONS
        and game.active_player == game.current_player_index
        and not game.has_pending_immediate_workflow
        and not game.replace_bonus_marker
        and 0 <= player.actions_remaining < 4
        and any(marker.type in ("3Actions", "4Actions") for marker in player.bonus_markers)
        and sum(_short_route(route, player) for route in game.selected_map.routes) >= 2
    )


def _same_turn(board, actor, turn):
    return (
        not board.game_end
        and board.active_player == actor
        and board.current_player_index == actor
        and board.turn_number == turn
        and board.turn_phase is TurnPhase.ACTIONS
        and not board.has_pending_immediate_workflow
        and not board.pending_bonus_markers
        and board.pending_exchange_marker is None
        and not board.replace_bonus_marker
    )


def _perform(board, actor, turn, index, legal_for_board):
    if not _same_turn(board, actor, turn):
        return None
    mask = board.ai_action_mask()
    if not mask[index] or index not in legal_for_board(board):
        return None
    binding = _step(board, index)
    board._apply_prevalidated_ai_action(index, mask)
    validate_game(board)
    return binding


def _real_progress(before, after):
    return (
        after.score > before.score
        or any(a > b for a, b in zip(after.upgrades, before.upgrades, strict=True))
        or after.offices > before.offices
    )


def _value(original, outcome, horizon):
    # Real public end score/margin is authoritative. An actual capacity
    # advance has a small future benefit only when there is time to use it.
    # Keys (network points) and completed abilities are already in score.
    if outcome.terminal and not outcome.won:
        return float("-inf")
    if outcome.won:
        return float("inf")
    future = 0.0
    if horizon > 1:
        future += min(3, horizon - 1) * (
            ACTIONS_MAX_VALUES[outcome.upgrades[0]] - ACTIONS_MAX_VALUES[original.upgrades[0]]
        )
        future += 0.5 * sum(
            after > before
            for after, before in zip(outcome.upgrades[1:4], original.upgrades[1:4], strict=True)
        )
    return outcome.margin - original.margin + future


def _short_options(board, legal_for_board, q, limit, exclude=None):
    player = board.current_player
    legal = tuple(legal_for_board(board))
    options = []
    routes = {}
    for goal in strategic_goal_candidates(board, legal, q):
        route_index = goal.route
        if (
            route_index is None
            or route_index == exclude
            or goal.claim_index is None
            or not _short_route(board.selected_map.routes[route_index], player)
            or goal.paid_cost > min(2, player.actions_remaining)
            or routes.get(route_index, 0) >= 2
        ):
            continue
        if goal.ready:
            if goal.action_index != goal.claim_index:
                continue
            steps = (goal.claim_index,)
        else:
            action = CODEC.decode(goal.action_index)
            if not isinstance(action, PostInteraction):
                continue
            route, post = board.post_context(action.post_slot)
            if route is not board.selected_map.routes[route_index] or post.owner is not None:
                continue
            steps = (goal.action_index, goal.claim_index)
        routes[route_index] = routes.get(route_index, 0) + 1
        options.append((route_index, steps))
        if len(options) == limit:
            break
    return options


def _prove(board, actor, turn, route, steps, legal_for_board, prefix=()):
    """Apply every step to the actual engine; reject workflows past the claim."""
    copy = deepcopy(board)
    before = _outcome(copy, actor)
    bindings = list(prefix)
    for index in steps:
        binding = _perform(copy, actor, turn, index, legal_for_board)
        if binding is None:
            return None
        bindings.append(binding)
    if (
        copy.has_pending_immediate_workflow
        or copy.pending_bonus_markers
        or copy.pending_exchange_marker is not None
        or copy.replace_bonus_marker
    ):
        return None
    after = _outcome(copy, actor)
    if (after.terminal and not after.won) or not _real_progress(before, after):
        return None
    return copy, route, tuple(bindings), after


def _search(board, actor, turn, legal_for_board, q, original, horizon, initial_paid):
    """Bounded legal first and second claim choices; rerank after the first claim."""
    first = [
        receipt
        for route, steps in _short_options(board, legal_for_board, q, FIRST_LIMIT)
        if (receipt := _prove(board, actor, turn, route, steps, legal_for_board)) is not None
    ]
    first.sort(
        key=lambda item: (
            -_value(original, item[3], horizon),
            -item[3].score,
            item[1],
            tuple(step.action_index for step in item[2]),
        )
    )
    best_single = first[0] if first else None
    second = []
    for middle, used, prefix, _ in first[:FIRST_BRANCH_LIMIT]:
        if not _same_turn(middle, actor, turn) or middle.current_player.actions_remaining < 1:
            continue
        for route, steps in _short_options(middle, legal_for_board, q, SECOND_LIMIT, exclude=used):
            receipt = _prove(middle, actor, turn, route, steps, legal_for_board, prefix)
            if receipt is None:
                continue
            end, _, bindings, outcome = receipt
            paid = end.players[actor].paid_actions_spent_this_turn - initial_paid
            claims = tuple(
                step.action_index
                for step in bindings
                if isinstance(CODEC.decode(step.action_index), RouteInteraction)
            )
            if len(claims) != 2:
                continue
            second.append((outcome, paid, bindings, claims))
    return best_single, second


def _direct_win_or_uncertain(board, actor, turn, legal_for_board):
    """Never override an immediately legal public winning claim with a marker."""
    claims = [
        index
        for index in legal_for_board(board)
        if isinstance(CODEC.decode(index), RouteInteraction)
    ]
    if len(claims) > DIRECT_WIN_LIMIT:
        # Unusually many direct choices: conserve the marker rather than claim
        # we checked all possible winning outcomes.
        return True
    for index in claims:
        branch = deepcopy(board)
        if _perform(branch, actor, turn, index, legal_for_board) is not None:
            if _outcome(branch, actor).won:
                return True
    return False


def _other_single_value(board, actor, legal_for_board, q, original, horizon):
    """Compare a few ranked non-short alternatives (ordinary Move/claim etc.)."""
    legal = tuple(legal_for_board(board))
    available = board.current_player.actions_remaining
    ranked = [
        goal
        for goal in strategic_goal_candidates(board, legal, q)
        if goal.route is not None
        and goal.claim_index is not None
        and not _short_route(board.selected_map.routes[goal.route], board.current_player)
    ]
    best = None
    best_value = 0.0
    for goal in ranked[:2]:
        candidates = generate_route_candidates(
            board,
            requested_routes=(goal.route,),
            requested_claim=goal.claim_index,
            preferred_action=goal.action_index,
            legal_for_board=legal_for_board,
            q_scores=q,
            budget=CandidateBudget(max_clones=8, max_steps=25, max_nodes=128),
            max_routes=1,
        )
        for candidate in candidates:
            if (
                candidate.status != "certified"
                or candidate.paid > available
                or (candidate.terminal and not candidate.sole_public_win)
            ):
                continue
            # Use actual witness deltas, rather than the setup estimate.
            value = _receipt_value(candidate, original, horizon)
            if value > best_value:
                best, best_value = candidate, value
    return best


def _receipt_value(candidate, original, horizon):
    if candidate.sole_public_win:
        return float("inf")
    future = 0.0
    if horizon > 1:
        future += min(3, horizon - 1) * (
            ACTIONS_MAX_VALUES[original.upgrades[0] + candidate.upgrades_delta[0]]
            - ACTIONS_MAX_VALUES[original.upgrades[0]]
        )
        future += 0.5 * sum(delta > 0 for delta in candidate.upgrades_delta[1:4])
    return candidate.margin_delta + future


def _grant_combo_plan(game, legal, q, legal_for_board, *, only_terminal_win=False):
    """Return (activation, proof) only for a worthwhile incremental two-claim chain.

    Compare against conserving the marker, verified one-claim goals, and the
    existing single-goal grant helper. This is not exhaustive turn search.
    """
    if not possible_grant_combo(game) or (
        q is not None and not all(isfinite(q[index]) for index in legal)
    ):
        return None
    actor = game.active_player
    turn = game.turn_number
    player = game.current_player
    before = player.actions_remaining
    initial_paid = player.paid_actions_spent_this_turn
    knowledge = _observer_knowledge(game, actor)
    if knowledge is None:
        return None
    original = _outcome(game, actor)
    horizon = _public_payback_horizon(game)
    base = _observer_clone(game, actor, knowledge)
    if _direct_win_or_uncertain(base, actor, turn, legal_for_board):
        return None
    hold_single, hold_pairs = _search(
        base, actor, turn, legal_for_board, q, original, horizon, initial_paid
    )
    ordinary = _other_single_value(base, actor, legal_for_board, q, original, horizon)
    hold_value = max(
        0.0,
        _value(original, hold_single[3], horizon) if hold_single else 0.0,
        _receipt_value(ordinary, original, horizon) if ordinary else 0.0,
        max((_value(original, outcome, horizon) for outcome, *_ in hold_pairs), default=0.0),
    )
    if hold_value == float("inf"):
        return None
    old = grant_plan(game, legal, q, legal_for_board)
    choices = []
    pair_available = False

    def add_choice(index, grant, proof, value, *, pair=False, won=False):
        nonlocal pair_available
        # Spend capacity we did not already have, for a material additional
        # benefit over holding. Future marker flexibility is worth more while
        # time remains. A proved public win outranks every nonterminal gain.
        marker_cost = grant - int(horizon == 1)
        if (
            (only_terminal_win and not won)
            or proof.paid <= before
            or (not won and (proof.score_delta < 0 or proof.margin_delta < 0))
            or value < hold_value + marker_cost
        ):
            return
        pair_available |= pair
        # Prefer a single claim when it achieves equal public utility: less
        # commitment and more freedom to spend the remaining turn.
        choices.append((value, -grant, -len(proof.claims), -proof.paid, -index, index, proof))

    def from_candidate(candidate):
        return ActionGrantProof(
            candidate.steps,
            candidate.bindings,
            (candidate.steps[-1],),
            candidate.paid,
            candidate.score_delta,
            candidate.margin_delta,
        )

    for grant in (3, 4):
        index = CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[f"{grant}Actions"]))
        if index not in legal:
            continue
        branch = deepcopy(base)
        if _perform(branch, actor, turn, index, legal_for_board) is None:
            continue
        if not _same_turn(branch, actor, turn):
            continue
        single, pairs = _search(
            branch, actor, turn, legal_for_board, q, original, horizon, initial_paid
        )
        for outcome, paid, bindings, claims in pairs:
            proof = ActionGrantProof(
                tuple(step.action_index for step in bindings),
                bindings,
                claims,
                paid,
                outcome.score - original.score,
                outcome.margin - original.margin,
            )
            add_choice(
                index, grant, proof, _value(original, outcome, horizon), pair=True, won=outcome.won
            )

        # Check the best single-goal use too. Do not force a shorter pair
        # when those same extra actions buy a more valuable single goal.
        if single:
            end, _, bindings, outcome = single
            paid = end.players[actor].paid_actions_spent_this_turn - initial_paid
            proof = ActionGrantProof(
                tuple(step.action_index for step in bindings),
                bindings,
                (bindings[-1].action_index,),
                paid,
                outcome.score - original.score,
                outcome.margin - original.margin,
            )
            add_choice(index, grant, proof, _value(original, outcome, horizon), won=outcome.won)
        other = _other_single_value(branch, actor, legal_for_board, q, original, horizon)
        if other:
            add_choice(
                index,
                grant,
                from_candidate(other),
                _receipt_value(other, original, horizon),
                won=other.sole_public_win,
            )
    if old:
        index, candidate = old
        grant = (
            3
            if index == CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["3Actions"]))
            else 4
        )
        add_choice(
            index,
            grant,
            from_candidate(candidate),
            _receipt_value(candidate, original, horizon),
            won=candidate.sole_public_win,
        )
    if not choices or (not pair_available and not any(item[0] == float("inf") for item in choices)):
        # Preserve the old single-goal helper's early window unless we found a
        # useful new two-claim alternative (or a publicly certain win).
        return None
    item = max(choices, key=lambda candidate: candidate[:5])
    return item[-2:]


def possible_single_grant_win(game):
    """Cheap public gate for a single route that can reach 20 printed VP."""
    player = game.current_player
    return (
        not game.game_end
        and not game.use_mission_cards
        and game.turn_phase is TurnPhase.ACTIONS
        and game.active_player == game.current_player_index
        and not game.has_pending_immediate_workflow
        and not game.replace_bonus_marker
        and 18 <= player.score < 20
        and any(marker.type in ("3Actions", "4Actions") for marker in player.bonus_markers)
        and any(
            not route.permanent_bonus_marker
            and all(post.owner in (None, player) for post in route.posts)
            and player.score + sum(city.determine_controller() is player for city in route.cities)
            >= 20
            and 1 + sum(post.owner is None for post in route.posts) <= player.actions_remaining + 4
            for route in game.selected_map.routes
        )
    )


def _single_grant_win(game, legal, q, legal_for_board):
    """Exact public single-route win; no heuristic gain or extra-paid floor."""
    if not possible_single_grant_win(game) or (
        q is not None and not all(isfinite(q[index]) for index in legal)
    ):
        return None
    actor = game.active_player
    turn = game.turn_number
    knowledge = _observer_knowledge(game, actor)
    if knowledge is None:
        return None
    base = _observer_clone(game, actor, knowledge)
    player = base.current_player
    before = player.actions_remaining
    routes = [
        ri
        for ri, route in enumerate(base.selected_map.routes)
        if not route.permanent_bonus_marker
        and all(post.owner in (None, player) for post in route.posts)
        and player.score + sum(city.determine_controller() is player for city in route.cities) >= 20
        and 1 + sum(post.owner is None for post in route.posts) <= before + 4
    ]
    if len(routes) > DIRECT_WIN_LIMIT:
        return None

    def wins(board):
        return [
            proof
            for ri in routes
            for proof in generate_route_candidates(
                board,
                requested_routes=(ri,),
                q_scores=q,
                legal_for_board=legal_for_board,
                budget=CandidateBudget(max_clones=8, max_steps=25, max_nodes=128),
                max_routes=1,
            )
            if proof.status == "certified"
            and proof.sole_public_win
            and proof.terminal
            and not proof.pending_claim
        ]

    # Do not spend a held marker when an ordinary exact single-route win exists.
    if _direct_win_or_uncertain(base, actor, turn, legal_for_board) or wins(base):
        return None
    choices = []
    for grant in (3, 4):
        index = CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[f"{grant}Actions"]))
        if index not in legal:
            continue
        branch = deepcopy(base)
        if _perform(branch, actor, turn, index, legal_for_board) is None:
            continue
        for candidate in wins(branch):
            if candidate.paid <= before:
                continue
            proof = ActionGrantProof(
                candidate.steps,
                candidate.bindings,
                (candidate.steps[-1],),
                candidate.paid,
                candidate.score_delta,
                candidate.margin_delta,
            )
            choices.append(
                (proof.margin_delta, proof.score_delta, -grant, -proof.paid, -index, index, proof)
            )
    return max(choices, default=None, key=lambda item: item[:5])[-2:] if choices else None


def grant_combo_plan(game, legal, q, legal_for_board, *, only_terminal_win=False):
    existing = _grant_combo_plan(
        game, legal, q, legal_for_board, only_terminal_win=only_terminal_win
    )
    if not only_terminal_win:
        return existing
    single = _single_grant_win(game, legal, q, legal_for_board)
    if existing is None:
        return single
    if single is None:
        return existing

    def priority(result):
        index, proof = result
        grant = (
            3
            if index == CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["3Actions"]))
            else 4
        )
        return proof.margin_delta, proof.score_delta, -grant, -proof.paid

    return max((existing, single), key=priority)
