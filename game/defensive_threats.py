"""Narrow, public and engine-checked defensive route threats.

The next-turn projection keeps the current board, expires only the defender's
unused allowance on a disposable observer-safe copy, and uses the engine's
real handoff to refresh the next seat's actions and regional permissions. It
does not invent future opponent actions or label that projection a real turn.
"""

from copy import deepcopy
from math import isfinite

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.adaptive_route_candidates import CandidateBudget, generate_route_candidates
from game.east_west_planning import one_gap_cities, ready_east_west_plan
from game.invariants import validate_game
from game.route_planning import _observer_clone, _observer_knowledge
from game.structured_actions import PieceShape, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from map_data.map1 import Map1

MAX_THREAT_ROUTES = 8
MAX_DIRECT_CLAIMS = 12
MAX_MOVE2_DONORS = 16
MAX_DISPLACEMENT_PROOF_CLONES = 64


def _legal(board):
    return tuple(index for index, allowed in enumerate(board.ai_action_mask()) if allowed)


def _apply(board, index):
    mask = board.ai_action_mask()
    if index is None or not mask[index]:
        return False
    board._apply_prevalidated_ai_action(index, mask)
    validate_game(board)
    return True


def _next_turn(board, defender):
    rival = (defender + 1) % len(board.players)
    if board.game_end or board.has_pending_immediate_workflow or board.replace_bonus_marker:
        return False
    if board.current_player_index == defender:
        if board.active_player != defender:
            return False
        # This is a counterfactual next-seat probe, not a paid-action trace.
        board.current_player.forfeit_remaining_actions()
        board.current_player.ending_turn = True
        board.advance_turn()
        validate_game(board)
    return (
        board.active_player == rival
        and board.current_player_index == rival
        and board.turn_phase is TurnPhase.ACTIONS
        and board.current_player.actions_remaining == 2
    )


def _post_choices(board, route_slot, post_index, *, shape=None):
    route = board.selected_map.routes[route_slot]
    post = route.posts[post_index]
    for index in _legal(board):
        action = CODEC.decode(index)
        if (
            isinstance(action, PostInteraction)
            and (shape is None or action.shape is shape)
            and board.post_context(action.post_slot)[1] is post
        ):
            yield index


def _claim_choices(board, route_slot=None):
    return tuple(
        index
        for index in _legal(board)
        if isinstance((action := CODEC.decode(index)), RouteInteraction)
        and (route_slot is None or action.route_slot == route_slot)
    )


def _mission_points_for_card(board, player, card):
    if not card:
        return 0
    cities = [city for city in board.selected_map.cities if city.name in card]
    return sum(city.has_office_owned_by(player) for city in cities) + 5 * int(
        len(cities) == len(card) and all(city.determine_controller() is player for city in cities)
    )


def _confident_win(board, winner, observer):
    """Conservative sole winner, independent of any hidden rival mission deal."""
    if not board.game_end:
        return False
    if not board.use_mission_cards:
        return board.end_the_game() == [board.players[winner]]
    if board.map_num != 1:
        return False
    known = frozenset(board.players[observer].mission_card or ())
    cards = [tuple(card) for card in Map1.MISSION_CARDS if frozenset(card) != known]
    if not cards:
        return False
    bounds = []
    for index, player in enumerate(board.players):
        public = sum(board.projected_score_breakdown(player, include_missions=False).values())
        if index == observer:
            points = _mission_points_for_card(board, player, known)
            bounds.append((public + points, public + points))
            continue
        points = [_mission_points_for_card(board, player, card) for card in cards]
        bounds.append((public + min(points), public + max(points)))
    # Strict score separation certifies even the worst private distribution.
    return bounds[winner][0] > max(
        upper for index, (_, upper) in enumerate(bounds) if index != winner
    )


def _terminal_possible(board, route, player, gaps):
    scores = {}
    for city in route.cities:
        controller = city.determine_controller()
        if controller is not None:
            scores[controller] = scores.get(controller, controller.score) + 1
    if any(score >= 20 for score in scores.values()):
        return True
    full = sum(city.city_is_full() for city in board.selected_map.cities)
    if full >= board.selected_map.max_full_cities - 1:
        return True
    if route.bonus_marker and len(board.selected_map.bonus_marker_pool) <= 1:
        return True
    if any(city in gaps for city in route.cities):
        return True
    return any(
        city.has_empty_office()
        and player.player_can_claim_office(city.get_next_open_office_color())
        and scores.get(player, player.score)
        + int(next(office.awards_points for office in city.offices if office.controller is None))
        >= 20
        for city in route.cities
    )


def _claim_result(board, index, rival, defender):
    branch = deepcopy(board)
    if not _apply(branch, index):
        return False, True
    if branch.game_end:
        if _confident_win(branch, rival, defender):
            return True, False
        # A guaranteed defender win is not a threat. An uncertain private
        # outcome or another opponent's win is not a certified safe branch.
        return False, not _confident_win(branch, defender, defender)
    return False, (
        branch.game_end_pending_immediate_resolution
        or branch.has_pending_immediate_workflow
        or bool(branch.replace_bonus_marker)
    )


def _known_ending_threats(board, defender):
    """Exact legal direct and one-placement claims; uncertain workflows fail closed."""
    rival = board.current_player_index
    player = board.current_player
    direct = _claim_choices(board)
    if len(direct) > MAX_DIRECT_CLAIMS:
        return (), True
    for index in direct:
        win, uncertain = _claim_result(board, index, rival, defender)
        if win or uncertain:
            return (), True  # A direct threat can't be stopped by filling a vacant post.

    threats = set()
    tested = 0
    for ri, route in enumerate(board.selected_map.routes):
        holes = [i for i, post in enumerate(route.posts) if post.owner is None]
        if len(holes) != 1 or any(post.owner not in (None, player) for post in route.posts):
            continue
        candidates = tuple(_post_choices(board, ri, holes[0]))
        if not candidates:
            continue
        tested += 1
        if tested > MAX_THREAT_ROUTES:
            return (), True
        for index in candidates:
            branch = deepcopy(board)
            if not _apply(branch, index):
                continue
            if (
                branch.game_end
                or branch.turn_phase is not TurnPhase.ACTIONS
                or branch.current_player_index != rival
            ):
                return (), True
            for claim in _claim_choices(branch, ri):
                win, uncertain = _claim_result(branch, claim, rival, defender)
                if uncertain:
                    return (), True
                if win:
                    # Only an ordinary, visible route makes this proof narrow
                    # enough to call a single block a confirmed denial.
                    if route.permanent_bonus_marker or route.bonus_marker:
                        return (), True
                    threats.add((ri, holes[0]))
    return tuple(sorted(threats)), False


def _possible_alternative_finish(board):
    """Fail closed on a plausible one-paid-action Move/Displace alternative.

    Exact direct/placement winning branches were already checked. A possible
    different Move assignment or pending displacement response is not treated
    as safely blocked merely because one witness wasn't found.
    """
    rival = board.current_player
    gaps = one_gap_cities(board, rival)
    for ri, route in enumerate(board.selected_map.routes):
        missing = [i for i, post in enumerate(route.posts) if post.owner is not rival]
        if not missing or not _terminal_possible(board, route, rival, gaps):
            continue
        blockers = [i for i in missing if route.posts[i].owner is not None]
        if blockers:
            if len(missing) == 1 and next(_post_choices(board, ri, blockers[0]), None) is not None:
                return True
            continue
        if len(missing) > rival.book:
            continue
        outside = [
            post
            for other in board.selected_map.routes
            if other is not route
            for post in other.posts
            if post.owner is rival
        ]
        if len(outside) < len(missing):
            continue
        slots = [route.posts[i] for i in missing]

        assigned = {}

        def augment(slot, seen):
            post = slots[slot]
            for i, donor in enumerate(outside):
                if (
                    i in seen
                    or post.required_shape not in (None, donor.owner_piece_shape)
                    or not rival.is_valid_region_transition(donor.region, post.region)
                ):
                    continue
                seen.add(i)
                if i not in assigned or augment(assigned[i], seen):
                    assigned[i] = slot
                    return True
            return False

        if all(augment(i, set()) for i in range(len(slots))):
            return True
    return False


def _own_immediate_win(game, base, defender, legal):
    direct = [index for index in legal if isinstance(CODEC.decode(index), RouteInteraction)]
    if len(direct) > MAX_DIRECT_CLAIMS:
        return True
    for index in direct:
        branch = deepcopy(base)
        if _apply(branch, index) and _confident_win(branch, defender, defender):
            return True
    # Existing one-gap East–West proof may fetch a visible Place Adjacent.
    if one_gap_cities(game, game.current_player):
        steps = ready_east_west_plan(game, legal, _legal)
        if steps:
            branch = deepcopy(base)
            if all(_apply(branch, step.action_index) for step in steps) and _confident_win(
                branch, defender, defender
            ):
                return True
    if game.current_player.actions_remaining < 2:
        return False
    player = game.current_player
    gaps = one_gap_cities(game, player)
    eligible = [
        ri
        for ri, route in enumerate(game.selected_map.routes)
        if not route.permanent_bonus_marker
        and all(post.owner in (None, player) for post in route.posts)
        and _terminal_possible(game, route, player, gaps)
        and sum(post.owner is None for post in route.posts)
        <= max(player.book, player.actions_remaining - 1)
    ]
    if len(eligible) > MAX_THREAT_ROUTES:
        return True  # Too many potentially ending routes; don't force a block.
    for ri in eligible:
        if any(
            proof.sole_public_win
            for proof in generate_route_candidates(
                game,
                requested_routes=(ri,),
                legal_for_board=_legal,
                budget=CandidateBudget(max_clones=8, max_steps=25, max_nodes=128),
                max_routes=1,
            )
        ):
            return True
    return False


def terminal_denial_action(game, legal, q=None):
    """One legal vacancy block that defers a proved next-rival sole win."""
    if (
        game.game_end
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
        or game.current_player.actions_remaining < 1
        or game.current_player.bonus_markers
        or q is not None
        and not all(isfinite(q[index]) for index in legal)
    ):
        return None
    defender = game.current_player_index
    rival = game.players[(defender + 1) % len(game.players)]
    if (
        (rival.score != 19 and not (11 <= rival.score < 19 and one_gap_cities(game, rival)))
        or rival.actions != 2
        or game.OneActionOwner is rival
        or rival.bonus_markers
        or not (rival.personal_supply_squares or rival.personal_supply_circles)
    ):
        return None
    # Cheap prefilter before even sanitizing or scoring a next-turn copy.
    if not any(
        not route.bonus_marker
        and not route.permanent_bonus_marker
        and sum(post.owner is None for post in route.posts) == 1
        and all(post.owner in (None, rival) for post in route.posts)
        for route in game.selected_map.routes
    ):
        return None
    knowledge = _observer_knowledge(game, defender)
    if knowledge is None:
        return None
    base = _observer_clone(game, defender, knowledge)
    future = deepcopy(base)
    if not _next_turn(future, defender):
        return None
    threats, uncertain = _known_ending_threats(future, defender)
    if uncertain or len(threats) != 1 or _own_immediate_win(game, base, defender, legal):
        return None
    ri, hole = threats[0]
    live_legal = set(legal)
    choices = []
    for index in _post_choices(game, ri, hole):
        if index not in live_legal:
            continue
        branch = deepcopy(base)
        if not _apply(branch, index) or not _next_turn(branch, defender):
            continue
        threats_after, uncertain_after = _known_ending_threats(branch, defender)
        if threats_after or uncertain_after or _possible_alternative_finish(branch):
            continue
        shape = CODEC.decode(index).shape
        choices.append(
            (shape is PieceShape.TRADER, q[index] if q is not None else 0, -index, index)
        )
    return max(choices)[-1] if choices else None


def permanent_move2_bypass(game, block_index):
    """Prove the next rival can undo this specific proposed block for free."""
    if game.map_num not in (2, 3):
        return False
    defender = game.current_player_index
    rival = game.players[(defender + 1) % len(game.players)]
    ready = [
        ri
        for ri, route in enumerate(game.selected_map.routes)
        if route.has_permanent_bm_type == "MoveAny2" and route.is_controlled_by(rival)
    ]
    action = CODEC.decode(block_index)
    if not ready or not isinstance(action, PostInteraction):
        return False
    route, post = game.post_context(action.post_slot)
    target = game.selected_map.routes.index(route)
    hole = route.posts.index(post)
    knowledge = _observer_knowledge(game, defender)
    if knowledge is None:
        return False
    base = _observer_clone(game, defender, knowledge)
    if not _apply(base, block_index) or not _next_turn(base, defender):
        return False
    for ri in ready:
        branch = deepcopy(base)
        claim = CODEC.encode(RouteInteraction(ri, 0))
        if not _apply(branch, claim) or not branch.waiting_for_bm_move_any_2:
            continue
        pickup = next(_post_choices(branch, target, hole), None)
        if not _apply(branch, pickup):
            continue
        player = branch.current_player
        donors = []
        for index in _legal(branch):
            action = CODEC.decode(index)
            if not isinstance(action, PostInteraction):
                continue
            other, candidate = branch.post_context(action.post_slot)
            if (
                other is not branch.selected_map.routes[target]
                and candidate.owner is player
                and branch.selected_map.routes[target].posts[hole].required_shape
                in (None, candidate.owner_piece_shape)
                and player.is_valid_region_transition(
                    candidate.region, branch.selected_map.routes[target].posts[hole].region
                )
            ):
                donors.append(index)
        for donor in donors[:MAX_MOVE2_DONORS]:
            moved = deepcopy(branch)
            if not _apply(moved, donor):
                continue
            # The held blocking piece must go away from the target. Try a
            # legal compatible destination, never claim an imaginary bypass.
            destination = next(
                (
                    index
                    for index in _legal(moved)
                    if isinstance((choice := CODEC.decode(index)), PostInteraction)
                    and moved.post_context(choice.post_slot)[0]
                    is not moved.selected_map.routes[target]
                    and moved.post_context(choice.post_slot)[1].owner is None
                ),
                None,
            )
            if not _apply(moved, destination):
                continue
            placement = next(_post_choices(moved, target, hole), None)
            if not _apply(moved, placement) or moved.turn_phase is not TurnPhase.ACTIONS:
                continue
            for claim in _claim_choices(moved, target):
                outcome = deepcopy(moved)
                before_actions = outcome.current_player.actions
                before_markers = len(outcome.current_player.bonus_markers)
                actor = outcome.current_player
                if _apply(outcome, claim) and (
                    actor.actions > before_actions
                    or len(actor.bonus_markers) > before_markers
                    and route.bonus_marker is not None
                    and route.bonus_marker.type in ("4Actions", "UpgradeAbility")
                ):
                    return True
    return False


def winning_displacement_response(game, legal, q=None):
    """Narrow proof of a direct winning claim after the final-action response.

    Only short ordinary placements are searched. The actual engine must hand
    the next turn to the displaced player, with no intervening marker choice.
    Hidden missions, speculative draws and other-seat responses are excluded.
    """
    actor = game.active_player
    player = game.displaced_player.player
    if (
        game.turn_phase is not TurnPhase.DISPLACEMENT
        or player is None
        or actor != (game.current_player_index + 1) % len(game.players)
        or game.current_player.actions_remaining != 1
        or game.current_player.bonus_markers
        or game.use_mission_cards
        or game.replace_bonus_marker
        or game.pending_bonus_markers
        or not 1 <= game.displaced_player.total_pieces_to_place <= 2
        or player.holding_pieces
    ):
        return None
    gaps = one_gap_cities(game, player)
    target_slots = {
        ri
        for ri, route in enumerate(game.selected_map.routes)
        if not route.bonus_marker
        and not route.permanent_bonus_marker
        and all(post.owner in (None, player) for post in route.posts)
        and 0
        < sum(post.owner is None for post in route.posts)
        <= game.displaced_player.total_pieces_to_place
        and _terminal_possible(game, route, player, gaps)
    }
    if not target_slots:
        return None

    def placements(board, indices, *, targets_only=False):
        return tuple(
            index
            for index in indices
            if isinstance(action := CODEC.decode(index), PostInteraction)
            and (context := board.post_context(action.post_slot))[1].owner is None
            and (not targets_only or board.selected_map.routes.index(context[0]) in target_slots)
        )

    first = placements(game, legal, targets_only=True)
    if not first or len(first) > 8:
        return None
    knowledge = _observer_knowledge(game, actor, allow_displacement=True)
    if knowledge is None:
        return None
    base = _observer_clone(game, actor, knowledge)
    clones = 0

    def direct_margin(board):
        nonlocal clones
        if (
            board.current_player_index != actor
            or board.active_player != actor
            or board.turn_phase is not TurnPhase.ACTIONS
        ):
            return None
        claims = _claim_choices(board)
        if len(claims) > MAX_DIRECT_CLAIMS:
            return None
        margins = []
        current_gaps = one_gap_cities(board, board.current_player)
        for index in claims:
            route = board.selected_map.routes[CODEC.decode(index).route_slot]
            if (
                route.bonus_marker
                or route.permanent_bonus_marker
                or not _terminal_possible(board, route, board.current_player, current_gaps)
            ):
                continue
            if clones >= MAX_DISPLACEMENT_PROOF_CLONES:
                return None
            clones += 1
            outcome = deepcopy(board)
            if not _apply(outcome, index) or not _confident_win(outcome, actor, actor):
                continue
            scores = [
                sum(outcome.projected_score_breakdown(p, include_missions=False).values())
                for p in outcome.players
            ]
            margins.append(scores[actor] - max(v for i, v in enumerate(scores) if i != actor))
        return max(margins, default=None)

    ranked = []
    for index in first:
        if clones >= MAX_DISPLACEMENT_PROOF_CLONES:
            return None
        clones += 1
        branch = deepcopy(base)
        if not _apply(branch, index):
            continue
        outcomes = []
        if branch.turn_phase is TurnPhase.DISPLACEMENT:
            # Continue only ordinary legal placement, never pickup or a hidden
            # workflow. Test other terminal targets and one ordinary legal
            # destination (an extra piece may be irrelevant to the claim).
            second = placements(branch, _legal(branch), targets_only=True)
            any_second = placements(branch, _legal(branch))
            if any_second:
                second = (*second, any_second[0])
            if len(second) > 9:
                return None
            for next_index in dict.fromkeys(second):
                if clones >= MAX_DISPLACEMENT_PROOF_CLONES:
                    return None
                clones += 1
                after = deepcopy(branch)
                if _apply(after, next_index):
                    outcomes.append(direct_margin(after))
        else:
            outcomes.append(direct_margin(branch))
        margin = max((m for m in outcomes if m is not None), default=None)
        if margin is not None:
            ranked.append((margin, q[index] if q is not None else 0, -index, index))
    return max(ranked)[-1] if ranked and clones < MAX_DISPLACEMENT_PROOF_CLONES else None
