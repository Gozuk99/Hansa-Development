"""Bounded public route-goal witnesses for the optional adaptive teacher.

A witness certifies only actions actually executed in a disposable engine state.
A handoff or an opponent response ends the witness; the live teacher must
reconsider the goal on the next ordinary decision. No policy/reward is defined
here, and no opponent model or private outcome is evaluated.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_groups import post_contexts_by_slot
from game.action_schema import PRESTIGE_VALUES, ROUTE_OUTCOME_SLOT_START, special_prestige_endpoint
from game.invariants import validate_game
from game.route_planning import (
    RoutePlanStep,
    _observer_clone,
    _observer_knowledge,
    _outcome,
    _potential,
    _shape_index,
    _step,
)
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from map_data.constants import (
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    PRIVILEGE_COLORS,
    UPGRADE_MAX_VALUES,
)

MAX_ROUTES = 8
MAX_CLONES = 32
MAX_STEPS = 100
MAX_ASSIGNMENT_NODES = 512


def _track_index(player, ability):
    if ability == "Actions":
        return player.actions_index
    if ability == "Keys":
        return player.keys_index
    if ability == "Bank":
        return BANK_MAX_VALUES.index(player.bank)
    if ability == "Book":
        return BOOK_OF_KNOWLEDGE_MAX_VALUES.index(player.book)
    return PRIVILEGE_COLORS.index(player.privilege)


@dataclass(frozen=True)
class RouteGoal:
    route: int
    claim: int
    kind: str
    target_track_index: int | None = None
    target_office_count: int | None = None


@dataclass(frozen=True)
class AdaptiveRouteCandidate:
    goal: RouteGoal
    steps: tuple[int, ...]
    status: str
    paid: int
    remaining: int  # Unfilled posts, not a count of remaining paid actions.
    own_change: int
    score_delta: int
    upgrades_delta: tuple[int, ...]
    personal_delta: tuple[int, int]
    total_stock_delta: tuple[int, int]
    first_q: float
    method: str
    pending_paid: int
    bindings: tuple[RoutePlanStep, ...]
    response_risk_routes: tuple[int, ...]
    terminal: bool
    sole_public_win: bool
    margin_delta: int
    opponent_vp_delta: tuple[int, ...]
    offices_delta: int
    markers_delta: int

    @property
    def action(self):
        return self.steps[0]

    @property
    def paid_cost(self):
        """Include the paid displacement still awaiting its mandatory response."""
        return self.paid + self.pending_paid

    @property
    def pending_claim(self):
        return int(self.steps[-1] != self.goal.claim)


class CandidateBudget:
    """Deterministic operation bounds; no hardware-dependent search cutoff."""

    def __init__(self, max_clones=MAX_CLONES, max_steps=MAX_STEPS, max_nodes=MAX_ASSIGNMENT_NODES):
        if any(type(value) is not int or value < 0 for value in (max_clones, max_steps, max_nodes)):
            raise ValueError("Candidate limits must be nonnegative integers")
        self.max_clones = min(max_clones, MAX_CLONES)
        self.max_steps = min(max_steps, MAX_STEPS)
        self.max_nodes = min(max_nodes, MAX_ASSIGNMENT_NODES)
        self.count = Counter()

    def clone(self, game):
        if self.count["clones"] >= self.max_clones:
            return None
        self.count["clones"] += 1
        return deepcopy(game)

    def node(self):
        if self.count["nodes"] >= self.max_nodes:
            return False
        self.count["nodes"] += 1
        return True

    def apply(self, game, index, legal):
        if self.count["steps"] >= self.max_steps or index not in legal(game):
            return False
        mask = game.ai_action_mask()
        if not mask[index]:
            return False
        self.count["steps"] += 1
        game._apply_prevalidated_ai_action(index, mask)
        validate_game(game)
        return True


def _legal(game, legal_for_board):
    raw = tuple(index for index, allowed in enumerate(game.ai_action_mask()) if allowed)
    if legal_for_board is None:
        return raw
    permitted = set(map(int, legal_for_board(game)))
    return tuple(index for index in raw if index in permitted)


def _goals(game, route_slot, requested_ability):
    route = game.selected_map.routes[route_slot]
    player = game.current_player
    goals = []
    if requested_ability is None and special_prestige_endpoint(route) is not None:
        prestige = game.selected_map.specialprestigepoints
        for slot, value in enumerate(PRESTIGE_VALUES):
            if prestige.can_claim_prestige(player, value):
                goals.append(
                    RouteGoal(
                        route_slot,
                        CODEC.encode(RouteInteraction(route_slot, ROUTE_OUTCOME_SLOT_START + slot)),
                        "Prestige",
                    )
                )
    for endpoint, city in enumerate(route.cities):
        for choice, ability in enumerate(city.upgrade_city_type):
            if (
                ability.lower() in UPGRADE_MAX_VALUES
                and getattr(player, ability.lower()) != UPGRADE_MAX_VALUES[ability.lower()]
                and (requested_ability is None or requested_ability == ability)
            ):
                goals.append(
                    RouteGoal(
                        route_slot,
                        CODEC.encode(RouteInteraction(route_slot, 3 + 2 * endpoint + choice)),
                        ability,
                        target_track_index=_track_index(player, ability) + 1,
                    )
                )
        if (
            requested_ability is None
            and city.has_empty_office()
            and player.player_can_claim_office(city.get_next_open_office_color())
        ):
            goals.append(
                RouteGoal(
                    route_slot,
                    CODEC.encode(RouteInteraction(route_slot, 1 + endpoint)),
                    "Office",
                    target_office_count=1
                    + sum(office.controller is player for office in city.offices),
                )
            )
    if requested_ability is None and (
        route.bonus_marker or any(city.determine_controller() is player for city in route.cities)
    ):
        goals.append(RouteGoal(route_slot, CODEC.encode(RouteInteraction(route_slot, 0)), "VP/BM"))
    return goals


def _route_actions(game, route_slot, legal, q_scores=None):
    player = game.current_player
    route = game.selected_map.routes[route_slot]
    candidates = []
    for index in legal(game):
        action = CODEC.decode(index)
        if isinstance(action, PostInteraction):
            selected_route, post = game.post_context(action.post_slot)
            if selected_route is route and post.owner is not player:
                candidates.append(index)

    def order(index):
        action = CODEC.decode(index)
        post = game.post_context(action.post_slot)[1]
        return (
            post.owner is not None,
            action.shape is PieceShape.MERCHANT,
            -(q_scores[index] if q_scores is not None else 0),
            index,
        )

    return sorted(candidates, key=order)


def _move_prefix(game, route_slot, legal, q_scores, budget, *, allow_partial=False):
    """Assign full normal Move capacity to actual legal route holes."""
    player = game.current_player
    contexts = post_contexts_by_slot(game)
    permitted = set(legal(game))
    route = game.selected_map.routes[route_slot]
    if any(post.owner not in (None, player) for post in route.posts):
        return None
    holes = [
        (i, post)
        for i, (slot, _, post) in enumerate(contexts)
        if slot == route_slot and post.owner is None
    ]
    slots = {post: i for i, (_, _, post) in enumerate(contexts)}
    donors, movable = [], []
    for slot, (source_slot, source, post) in enumerate(contexts):
        if post.owner is not player or _shape_index(slot, post.owner_piece_shape) not in permitted:
            continue
        movable.append(slot)
        if source_slot == route_slot:
            continue
        owned = sum(item.owner is player for item in source.posts)
        if _potential(source, player) and owned == len(source.posts):
            continue
        if _potential(source, player) and owned == len(source.posts) - 1:
            hole = next((item for item in source.posts if item.owner is None), None)
            if hole is not None and any(
                _shape_index(slots[hole], shape) in permitted for shape in ("square", "circle")
            ):
                continue
        if any(
            sum(item.owner is other for item in source.posts) >= len(source.posts) - 1
            for other in game.players
            if other is not player
        ):
            continue
        donors.append((slot, post.owner_piece_shape, post.region))
    capacity = min(player.book, len(movable))
    if allow_partial:
        capacity = min(capacity, len(holes), len(donors))
        if capacity < 1:
            return None
    elif capacity < 2 or len(holes) < capacity or len(donors) < capacity:
        return None
    donors.sort(
        key=lambda donor: (
            -(q_scores[_shape_index(donor[0], donor[1])] if q_scores is not None else 0),
            donor[0],
        )
    )
    holes.sort(key=lambda item: (item[1].required_shape is None, item[0]))
    assignments = []

    def assign(start, used):
        if not budget.node():
            return False
        if len(assignments) == capacity:
            return True
        for i in range(start, len(holes)):
            destination, post = holes[i]
            for donor in donors:
                slot, shape, region = donor
                if (
                    slot in used
                    or post.required_shape not in (None, shape)
                    or not player.is_valid_region_transition(region, post.region)
                ):
                    continue
                assignments.append((destination, donor))
                used.add(slot)
                if assign(i + 1, used):
                    return True
                assignments.pop()
                used.remove(slot)
                if budget.count["nodes"] >= budget.max_nodes:
                    return False
        return False

    if not assign(0, set()):
        return None
    return tuple(_shape_index(donor[0], donor[1]) for _, donor in assignments) + tuple(
        _shape_index(destination, donor[1]) for destination, donor in assignments
    )


def _response_risk_routes(game, goal):
    """Public warning: another route may become ready or one-short in the response."""
    if game.turn_phase is not TurnPhase.DISPLACEMENT or goal.kind.lower() not in UPGRADE_MAX_VALUES:
        return ()
    opponent = game.displaced_player.player
    if getattr(opponent, goal.kind.lower()) == UPGRADE_MAX_VALUES[goal.kind.lower()]:
        return ()
    origin = game.original_route_of_displacement
    available = set(game.all_empty_posts)
    adjacent = {route for city in origin.cities for route in city.routes}
    count = game.displaced_player.total_pieces_to_place
    return tuple(
        index
        for index, route in enumerate(game.selected_map.routes)
        if route is not origin
        and any(goal.kind in city.upgrade_city_type for city in route.cities)
        and not route.is_controlled_by(opponent)
        and all(post.owner in (None, opponent) for post in route.posts)
        and sum(post.owner is None for post in route.posts) <= count + 1
        and (
            route in adjacent
            or any(post in available for post in route.posts)
            or game.DisplaceAnywhereOwner is opponent
        )
    )


def generate_route_candidates(
    game,
    *,
    requested_routes=None,
    requested_claim=None,
    requested_ability=None,
    q_scores=None,
    legal_for_board=None,
    preferred_action=None,
    budget=None,
    max_routes=MAX_ROUTES,
    split_move=False,
):
    """Return only legal prefixes, labeling complete engine receipts separately.

    The caller supplies its exact policy mask for each cloned board. A requested
    first action is preserved for ordinary setup; an optional full-capacity
    Move alternative may be considered separately. No candidate continues into
    an opponent response or another turn.
    """
    budget = budget if budget is not None else CandidateBudget()
    try:
        return _generate_candidates(
            game,
            requested_routes,
            requested_claim,
            requested_ability,
            q_scores,
            legal_for_board,
            preferred_action,
            budget,
            max_routes,
            split_move,
        )
    except (
        AssertionError,
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ):
        # Unsupported saved state, invalid candidate, or interrupted proof:
        # leave the actual policy choice alone rather than inventing a label.
        return ()


def _generate_candidates(
    game,
    requested_routes,
    requested_claim,
    requested_ability,
    q_scores,
    legal_for_board,
    preferred_first_action,
    budget,
    max_routes,
    split_move,
):
    if (
        game.game_end
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
        or budget.count["clones"] >= budget.max_clones
        or max_routes <= 0
    ):
        return ()
    actor, turn = game.active_player, game.turn_number
    player = game.players[actor]
    initial_paid = player.paid_actions_spent_this_turn
    legal = lambda board: _legal(board, legal_for_board)
    permitted = legal(game)
    if preferred_first_action is not None and preferred_first_action not in permitted:
        return ()
    if q_scores is not None and not all(isfinite(q_scores[index]) for index in permitted):
        return ()
    knowledge = _observer_knowledge(game, actor)
    if knowledge is None:
        return ()
    original = _outcome(game, actor)
    sanitized = _observer_clone(game, actor, knowledge)
    budget.count["clones"] += 1
    routes = []
    for slot, route in enumerate(game.selected_map.routes):
        if (
            requested_routes is not None
            and slot not in requested_routes
            or route.permanent_bonus_marker
        ):
            continue
        goals = _goals(game, slot, requested_ability)
        if requested_claim is not None:
            goals = [goal for goal in goals if goal.claim == requested_claim]
        if not goals:
            continue
        owned = sum(post.owner is player for post in route.posts)
        opponents = sum(post.owner not in (None, player) for post in route.posts)
        actions = _route_actions(game, slot, lambda _: permitted, q_scores)
        first_score = (
            max((q_scores[index] for index in actions), default=0) if q_scores is not None else 0
        )
        routes.append((len(route.posts) - owned + opponents, -first_score, slot, goals, actions))
    routes.sort(key=lambda item: item[:3])
    result = []

    def emit(board, goal, steps, method, status, bindings):
        current = board.players[actor]
        route = board.selected_map.routes[goal.route]
        owned = sum(post.owner is current for post in route.posts)
        original_owned = sum(
            post.owner is player for post in game.selected_map.routes[goal.route].posts
        )
        # A full route with the wrong piece shape cannot become this office
        # claim merely by waiting for another turn.
        if goal.kind == "Office" and steps[-1] != goal.claim and owned == len(route.posts):
            action = CODEC.decode(goal.claim)
            city = route.cities[action.interaction_slot - 1]
            if not city.has_empty_office() or not any(
                post.owner_piece_shape == city.get_next_open_office_shape() for post in route.posts
            ):
                return
        after = _outcome(board, actor)
        remaining = 0 if steps[-1] == goal.claim else len(route.posts) - owned
        result.append(
            AdaptiveRouteCandidate(
                goal=goal,
                steps=tuple(steps),
                status=status,
                paid=current.paid_actions_spent_this_turn - initial_paid,
                remaining=remaining,
                own_change=owned - original_owned,
                score_delta=after.score - original.score,
                upgrades_delta=tuple(
                    a - b for a, b in zip(after.upgrades, original.upgrades, strict=True)
                ),
                personal_delta=tuple(
                    a - b
                    for a, b in zip(after.personal_supply, original.personal_supply, strict=True)
                ),
                total_stock_delta=tuple(
                    a - b for a, b in zip(after.stock, original.stock, strict=True)
                ),
                first_q=float(q_scores[steps[0]]) if q_scores is not None else 0.0,
                method=method,
                pending_paid=int(
                    board.turn_phase is TurnPhase.DISPLACEMENT and steps[-1] != goal.claim
                ),
                bindings=tuple(bindings),
                response_risk_routes=_response_risk_routes(board, goal),
                terminal=after.terminal,
                sole_public_win=after.won and status == "certified",
                margin_delta=after.margin - original.margin,
                opponent_vp_delta=tuple(
                    a - b for a, b in zip(after.opponent_vp, original.opponent_vp, strict=True)
                ),
                offices_delta=after.offices - original.offices,
                markers_delta=after.marker_count - original.marker_count,
            )
        )

    def same_scope(board):
        return (
            board.active_player == actor
            and board.current_player_index == actor
            and board.turn_number == turn
        )

    for _, _, route_slot, goals, actions in routes[: min(MAX_ROUTES, max_routes)]:
        if budget.count["clones"] >= budget.max_clones or budget.count["steps"] >= budget.max_steps:
            break
        branches = []
        direct = any(
            goal.claim in permitted and preferred_first_action in (None, goal.claim)
            for goal in goals
        )
        if direct:
            branches.append(("claim", ()))
        elif actions and preferred_first_action in (None, *actions):
            selected = preferred_first_action if preferred_first_action is not None else actions[0]
            method = (
                "place"
                if game.post_context(CODEC.decode(selected).post_slot)[1].owner is None
                else "displace"
            )
            branches.append((method, (selected,)))
        move = _move_prefix(
            game, route_slot, lambda _: permitted, q_scores, budget, allow_partial=split_move
        )
        if split_move and move:
            from game.split_move_planning import extend_move_prefix

            move = extend_move_prefix(game, route_slot, permitted, move)
        if move:
            branches.append(("move", move))
        if (not actions and not move) or (
            preferred_first_action is not None
            and isinstance(CODEC.decode(preferred_first_action), IncomeInteraction)
        ):
            incomes = [
                index
                for index in permitted
                if isinstance(CODEC.decode(index), IncomeInteraction)
                and preferred_first_action in (None, index)
            ]
            incomes.sort(key=lambda index: -(q_scores[index] if q_scores is not None else 0))
            branches.extend(("income", (index,)) for index in incomes[:2])

        for method, prefix in branches:
            board = budget.clone(sanitized)
            if board is None:
                break
            steps, bindings = [], []

            def perform(index):
                binding = _step(board, index)
                if not same_scope(board) or not budget.apply(board, index, legal):
                    return False
                steps.append(index)
                bindings.append(binding)
                return True

            if not all(perform(index) for index in prefix):
                continue
            while (
                same_scope(board)
                and board.turn_phase is TurnPhase.ACTIONS
                and not (
                    board.selected_map.routes[route_slot].is_controlled_by(board.players[actor])
                )
            ):
                available = _route_actions(board, route_slot, legal)
                if not available or not perform(available[0]):
                    break

            if not same_scope(board) or board.turn_phase is not TurnPhase.ACTIONS:
                if not steps or board.game_end or board.turn_phase is TurnPhase.MOVE_PIECES:
                    continue
                if method == "income" and len(steps) == 1:
                    # Only report an Income-only partial when it really supplied
                    # a missing compatible piece; no implied next-turn claim.
                    current = board.players[actor]
                    if not any(
                        post.owner is None
                        and (
                            current.personal_supply_squares > player.personal_supply_squares
                            and post.required_shape in (None, "square")
                            or current.personal_supply_circles > player.personal_supply_circles
                            and post.required_shape in (None, "circle")
                        )
                        for post in board.selected_map.routes[route_slot].posts
                    ):
                        continue
                status = (
                    "contingent-response"
                    if board.turn_phase is TurnPhase.DISPLACEMENT
                    else "partial-handoff"
                )
                for goal in goals:
                    emit(board, goal, steps, method, status, bindings)
                continue

            claims = [
                goal
                for goal in goals
                if goal.claim in legal(board)
                and (steps or preferred_first_action in (None, goal.claim))
            ]
            if claims:
                for goal in claims:
                    branch = budget.clone(board)
                    if branch is None:
                        break
                    binding = _step(branch, goal.claim)
                    if not budget.apply(branch, goal.claim, legal):
                        continue
                    status = "certified"
                    if (
                        branch.has_pending_immediate_workflow
                        or branch.pending_bonus_markers
                        or branch.pending_exchange_marker is not None
                        or branch.replace_bonus_marker
                    ):
                        status = "contingent-response"
                    elif branch.game_end and branch.use_mission_cards:
                        status = "contingent-private-end"
                    elif branch.game_end and not _outcome(branch, actor).won:
                        status = "terminal-unproven-win"
                    emit(branch, goal, steps + [goal.claim], method, status, bindings + [binding])
                    candidate = result[-1]
                    if candidate.status == "certified" and not (
                        candidate.sole_public_win
                        or candidate.score_delta > 0
                        or any(value > 0 for value in candidate.upgrades_delta)
                        or candidate.offices_delta > 0
                        or candidate.markers_delta > 0
                    ):
                        result.pop()
            elif steps:
                owned = sum(
                    post.owner is board.players[actor]
                    for post in board.selected_map.routes[route_slot].posts
                )
                before = sum(
                    post.owner is player for post in game.selected_map.routes[route_slot].posts
                )
                if owned > before:
                    for goal in goals:
                        emit(board, goal, steps, method, "partial", bindings)
    return tuple(result)


def revalidate_route_goal(game, goal, actor, *, q_scores=None, legal_for_board=None, budget=None):
    """Reconsider a goal only on the original actor's next ordinary decision."""
    if game.game_end:
        return "ended", ()
    if (
        game.active_player != actor
        or game.current_player_index != actor
        or game.turn_phase is not TurnPhase.ACTIONS
    ):
        return "interrupted", ()
    player = game.players[actor]
    ability = goal.kind if goal.kind.lower() in UPGRADE_MAX_VALUES else None
    if ability is not None:
        if (
            goal.target_track_index is not None
            and _track_index(player, ability) >= goal.target_track_index
        ):
            return "completed", ()
        if getattr(player, ability.lower()) == UPGRADE_MAX_VALUES[ability.lower()]:
            return "maxed", ()
    elif goal.kind == "Office" and goal.target_office_count is not None:
        action = CODEC.decode(goal.claim)
        city = game.selected_map.routes[goal.route].cities[action.interaction_slot - 1]
        if sum(office.controller is player for office in city.offices) >= goal.target_office_count:
            return "completed", ()
    candidates = tuple(
        candidate
        for candidate in generate_route_candidates(
            game,
            requested_ability=ability,
            q_scores=q_scores,
            legal_for_board=legal_for_board,
            budget=budget,
        )
        if candidate.goal.kind == goal.kind
    )
    if not candidates:
        return "unavailable", ()
    return (
        "available"
        if any(candidate.goal.route == goal.route for candidate in candidates)
        else "alternate",
        candidates,
    )
