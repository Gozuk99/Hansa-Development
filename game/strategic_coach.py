"""Bounded strategic candidates built from public information and current legal actions.

These estimates choose plans; they do not change game rewards. Claims and
multi-interaction plans retain the engine's existing public proof boundary.
"""

from dataclasses import replace
from math import isfinite

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_TYPES, EXCHANGED_BONUS_MARKER_START
from game.adaptive_goals import (
    AdaptiveGoal,
    _office_estimates,
    _public_payback_horizon,
    _route_goals,
    adaptive_goal_candidates,
)
from game.adaptive_route_candidates import CandidateBudget, generate_route_candidates
from game.defensive_threats import (
    permanent_move2_bypass,
    terminal_denial_action,
    winning_displacement_response,
)
from game.structured_actions import (
    BonusMarkerInteraction,
    IncomeInteraction,
    PostInteraction,
    PieceShape,
    RouteInteraction,
)
from game.turn_state import TurnPhase
from map_data.constants import UPGRADE_MAX_VALUES


def stock(p):
    return p.personal_supply_squares + p.personal_supply_circles


def reserve(p):
    return p.general_stock_squares + p.general_stock_circles


def action_route(r):
    return any("Actions" in c.upgrade_city_type for c in r.cities)


def marker_types(p):
    return {m.type for m in p.bonus_markers}


def exchange_response(game, legal, q, legal_for_board=None):
    """Choose among the revealed used markers, never inspect an unselected rival."""
    if (
        not game.waiting_for_bm_exchange_bm
        or game.exchange_target_player is None
        or game.turn_phase is not TurnPhase.BONUS_MARKER_CHOICE
        or not all(isfinite(q[index]) for index in legal)
    ):
        return None
    options = {}
    opponents = [p for p in game.players if p is not game.current_player]
    target_offset = opponents.index(game.exchange_target_player) * len(BONUS_MARKER_TYPES)
    for index in legal:
        action = CODEC.decode(index)
        if isinstance(action, BonusMarkerInteraction):
            slot = action.marker_slot - EXCHANGED_BONUS_MARKER_START - target_offset
            if 0 <= slot < len(BONUS_MARKER_TYPES):
                options[BONUS_MARKER_TYPES[slot]] = index
    player = game.current_player
    can_upgrade = any(
        getattr(player, name) != maximum for name, maximum in UPGRADE_MAX_VALUES.items()
    )
    deployed = sum(
        post.owner is player for route in game.selected_map.routes for post in route.posts
    )
    has_pieces = stock(player) + reserve(player) + deployed >= 2
    horizon = _public_payback_horizon(game)
    # The first additional permanent action is unusually valuable early.
    if can_upgrade and player.actions < 3 and horizon > 1 and "UpgradeAbility" in options:
        return options["UpgradeAbility"]
    primary = []
    if can_upgrade and "UpgradeAbility" in options:
        primary.append(options["UpgradeAbility"])
    if has_pieces:
        # Four actions strictly supply at least as many options as three.
        for name in ("4Actions", "3Actions"):
            if name in options:
                primary.append(options[name])
                break
    if primary:
        ordinary = max(primary, key=lambda index: (q[index], -index))
        from game.exchange_terminal_planning import revealed_exchange_terminal_choice

        proof = revealed_exchange_terminal_choice(
            game,
            options,
            ordinary,
            legal_for_board
            or (
                lambda board: tuple(
                    i for i, allowed in enumerate(board.ai_action_mask()) if allowed
                )
            ),
        )
        return ordinary if proof is None else proof
    # Prefer a visible opportunity over a speculative special-marker use.
    secondary = []
    if "SwapOffice" in options and any(
        city.offices[left].controller is player
        for city in game.selected_map.cities
        for left, _ in city.eligible_swap_pairs(player, game)
    ):
        secondary.append(options["SwapOffice"])
    if "Move3" in options and any(
        (
            action_route(route)
            or route.bonus_marker
            or any(post.owner is player for post in route.posts)
        )
        and any(post.owner not in (None, player) for post in route.posts)
        for route in game.selected_map.routes
    ):
        secondary.append(options["Move3"])
    if secondary:
        return max(secondary, key=lambda index: (q[index], -index))
    # No clear preference: leave situational PlaceAdjacent/Tribute/Block and
    # other tradeoffs to the model, rather than inventing an unconditional bonus.
    return None


def _base_strategic_candidates(game, legal, q):
    ranked = list(adaptive_goal_candidates(game, legal, q))
    if (
        game.game_end
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
    ):
        return ranked
    me = game.current_player
    rival = game.players[(game.current_player_index + 1) % len(game.players)]
    horizon = _public_payback_horizon(game)
    next_stock = stock(rival)
    deployable = stock(me) + sum(p.owner is me for rr in game.selected_map.routes for p in rr.posts)
    # Visible marker value: extra usable actions or an ability now, not hypothetical replacement identity.
    for i, g in enumerate(ranked):
        if g.route is None:
            continue
        r = game.selected_map.routes[g.route]
        bm = r.bonus_marker.type if r.bonus_marker else None
        extra = {"4Actions": 4.0, "3Actions": 3.0, "UpgradeAbility": 3.5}.get(bm, 0.0)
        if bm in ("3Actions", "4Actions"):
            extra *= min(1, deployable / 4)
        if extra:
            ranked[i] = replace(
                g, priority=g.priority + extra / max(1, g.paid_cost + g.displacement_gift)
            )
        # Preserve the special importance of the first actual capacity increase.
        if g.kind == "Actions" and me.actions == 2 and horizon > 1:
            ranked[i] = replace(ranked[i], priority=ranked[i].priority * 1.2)
    own_ready_upgrade = any(g.ready and g.kind == "Actions" and me.actions == 2 for g in ranked)
    # Threat-aware merchant blocks: narrow provable resource denial on next player's two-action turn.
    # Do not assume a displaced player would choose our preferred relocation.
    threats = []
    for ri, r in enumerate(game.selected_map.routes):
        if len(r.block_marker_owners):
            continue
        missing = [p for p in r.posts if p.owner is not rival]
        if len(missing) != 1 or missing[0].owner is not None:
            continue
        hole = missing[0]
        bm = r.bonus_marker.type if r.bonus_marker else None
        if not (
            (action_route(r) and rival.actions == 2 and horizon > 1)
            or bm in ("4Actions", "UpgradeAbility")
        ):
            continue
        if (
            rival.actions != 2
            or not 0 < next_stock < 3
            or marker_types(rival) & {"Move3", "3Actions", "4Actions", "UpgradeAbility"}
        ):
            continue
        if hole.required_shape == "circle" and not rival.personal_supply_circles:
            continue
        if hole.required_shape == "square" and not rival.personal_supply_squares:
            continue
        # Britannia regional permission is more complex; avoid asserting an unproved threat there.
        if game.map_num == 3 and hole.region not in (None, "England"):
            continue
        threats.append((ri, r, hole, bm))
    if not own_ready_upgrade and len(threats) == 1:
        ri, r, hole, bm = threats[0]
        for a in legal:
            act = CODEC.decode(a)
            if not isinstance(act, PostInteraction):
                continue
            rr, post = game.post_context(act.post_slot)
            if post is not hole:
                continue
            cost = 3 if act.shape == PieceShape.MERCHANT else 2
            if next_stock >= cost:
                continue
            if act.shape == PieceShape.MERCHANT and me.personal_supply_circles <= 0:
                continue
            # Ordinary resource cost is not proof against a ready permanent
            # MoveAny2. Keep the legal placement but remove the special bonus.
            if permanent_move2_bypass(game, a):
                continue
            # A trader does the same job if rival has only one piece; conserve circles.
            pr = 2.8 if act.shape == PieceShape.TRADER else 2.6
            ranked.append(AdaptiveGoal(a, None, None, "Deny", "block", 1, 0.0, priority=pr))
    terminal_block = terminal_denial_action(game, legal, q)
    if terminal_block is not None:
        ranked.append(
            AdaptiveGoal(
                terminal_block, None, None, "TerminalDeny", "block", 1, 0.0, priority=100.0
            )
        )
    # Preserve near-complete first Actions setups; fund future legal displacement without claiming a fake future win.
    if me.actions == 2 and horizon > 1 and stock(me) < 3 and reserve(me) > 0:
        for r in game.selected_map.routes:
            if not action_route(r):
                continue
            blockers = [p for p in r.posts if p.owner not in (me, None)]
            if len(blockers) != 1 or sum(p.owner is me for p in r.posts) != len(r.posts) - 1:
                continue
            needed = 3 if blockers[0].owner_piece_shape == "circle" else 2
            if stock(me) >= needed or stock(me) + min(me.bank, reserve(me)) < needed:
                continue
            incomes = [a for a in legal if isinstance(CODEC.decode(a), IncomeInteraction)]
            if incomes:
                a = min(incomes, key=lambda a: (-q[a] if q is not None else 0, a))
                ranked.append(
                    AdaptiveGoal(a, None, None, "Reserve", "income", 1, 0.0, priority=2.3)
                )
                break
    ranked.sort(
        key=lambda g: (
            -g.priority,
            -int(g.ready),
            -q[g.action_index] if q is not None else 0,
            g.action_index,
        )
    )
    return tuple(ranked)


def strategic_goal_candidates(game, legal, q=None):
    """Rank legal first actions for strategic route, resource, and denial goals."""
    legal = tuple(legal)
    if q is not None and not all(isfinite(q[i]) for i in legal):
        return ()
    ranked = list(_base_strategic_candidates(game, legal, q))
    if (
        game.game_end
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
    ):
        return ranked
    me = game.current_player
    deployed = sum(p.owner is me for rr in game.selected_map.routes for p in rr.posts)
    legal_set = set(legal)
    for ri, r in enumerate(game.selected_map.routes):
        if not r.bonus_marker:
            continue
        bm = r.bonus_marker.type
        if bm not in ("3Actions", "4Actions", "UpgradeAbility"):
            continue
        claim = CODEC.encode(RouteInteraction(ri, 0))
        if any(g.claim_index == claim for g in ranked):
            continue
        own = sum(p.owner is me for p in r.posts)
        missing = len(r.posts) - own
        cost = 1 + missing
        useful = {"3Actions": 3.0, "4Actions": 4.0, "UpgradeAbility": 3.5}[bm]
        if bm != "UpgradeAbility":
            useful *= min(1.0, (stock(me) + deployed) / 4)
        own_vp = sum(c.determine_controller() is me for c in r.cities)
        other = max(
            (
                sum(c.determine_controller() is p for c in r.cities)
                for p in game.players
                if p is not me
            ),
            default=0,
        )
        delta = game.get_bonus_marker_points(
            len(me.bonus_markers) + len(me.used_bonus_markers) + 1
        ) - game.get_bonus_marker_points(len(me.bonus_markers) + len(me.used_bonus_markers))
        gain = useful + own_vp - other + delta
        if gain <= 0:
            continue
        if claim in legal_set:
            ranked.append(
                AdaptiveGoal(claim, ri, claim, "BM", "claim", 1, gain, ready=True, priority=gain)
            )
            continue
        if any(p.owner not in (None, me) for p in r.posts):
            continue
        # This candidate may be a multi-turn setup; only the current legal prefix will be proven.
        choices = []
        for index in legal:
            a = CODEC.decode(index)
            if not isinstance(a, PostInteraction):
                continue
            route, post = game.post_context(a.post_slot)
            if route is r and post.owner is None:
                choices.append(
                    (a.shape == PieceShape.TRADER, q[index] if q is not None else 0, -index, index)
                )
        if choices:
            a = max(choices)[-1]
            ranked.append(
                AdaptiveGoal(a, ri, claim, "BM", "setup", cost, gain, priority=gain / cost)
            )
    ranked.sort(
        key=lambda g: (
            -g.priority,
            -int(g.ready),
            -q[g.action_index] if q is not None else 0,
            g.action_index,
        )
    )
    return tuple(ranked)


def displacement_response(game, legal, q):
    """Rank only legal response destinations; never predict hidden outcomes."""
    if game.turn_phase is not TurnPhase.DISPLACEMENT or (
        q is not None and not all(isfinite(q[i]) for i in legal)
    ):
        return None
    d = game.displaced_player
    p = d.player
    if p is None or p.order - 1 != game.active_player:
        return None
    winning = winning_displacement_response(game, legal, q)
    if winning is not None:
        return winning
    displacer = game.current_player
    next_to_play = game.active_player == (game.current_player_index + 1) % len(game.players)
    best = []
    horizon = _public_payback_horizon(game)
    # Compare the payoff of competing destinations using the same public goal
    # estimates as paid setup decisions. Only boost routes that could plausibly
    # be completed by the remaining relocation pieces; the engine's live mask
    # remains authoritative, and the following turn must replan.
    destinations = {}
    for index in legal:
        action = CODEC.decode(index)
        if isinstance(action, PostInteraction):
            route, post = game.post_context(action.post_slot)
            if post.owner is None:
                destinations.setdefault(route, set()).add(post)
    completable = {}
    for route in destinations:
        empty_posts = [post for post in route.posts if post.owner is None]
        if (
            all(post.owner in (None, p) for post in route.posts)
            and len(empty_posts) <= d.total_pieces_to_place
            and sum(post.required_shape == "circle" for post in empty_posts)
            <= p.general_stock_circles
            + p.personal_supply_circles
            + int(not d.played_displaced_shape and d.displaced_shape == "circle")
        ):
            completable[route] = empty_posts
    payoffs = {}
    if len(completable) > 1:
        network = game.calculate_largest_network(p)
        offices = _office_estimates(game, p, network)
        for route in completable:
            own = [post for post in route.posts if post.owner is p]
            ri = game.selected_map.routes.index(route)
            goals = _route_goals(game, ri, route, p, own, network, horizon, 1, offices)
            payoffs[route] = max((gain + saved for _, gain, saved, _, _ in goals), default=0.0)
    for index in legal:
        a = CODEC.decode(index)
        if not isinstance(a, PostInteraction):
            continue
        r, post = game.post_context(a.post_slot)
        if post.owner is not None:
            continue
        own = sum(t.owner is p for t in r.posts)
        empty = sum(t.owner is None for t in r.posts)
        enemy = sum(t.owner not in (None, p) for t in r.posts)
        benefit = 0.0
        upgrade = action_route(r) and p.actions == 2 and horizon > 1
        useful = (
            upgrade
            or any(
                a.lower() in UPGRADE_MAX_VALUES
                and getattr(p, a.lower()) != UPGRADE_MAX_VALUES[a.lower()]
                for c in r.cities
                for a in c.upgrade_city_type
            )
            or r.bonus_marker is not None
        )
        useful = useful or any(
            c.has_empty_office() and p.player_can_claim_office(c.get_next_open_office_color())
            for c in r.cities
        )
        if not enemy and useful and empty <= d.total_pieces_to_place:
            benefit += 4.0 if next_to_play else 2.5
            benefit += 2.5 if upgrade else 0
            benefit += own * 0.3
            benefit += min(2.0, max(0.0, payoffs.get(r, 0.0)) / 3.0)
        elif not enemy and upgrade:
            benefit += 1.5
        # A legal placement prevents a replacement on an otherwise empty route.
        if (
            getattr(game, "replace_bonus_marker", 0) > 0
            and empty == len(r.posts)
            and not r.bonus_marker
            and not r.permanent_bonus_marker
        ):
            controls = sum(c.determine_controller() is displacer for c in r.cities)
            benefit += 2.0 if controls == 2 else (0.8 if len(r.posts) == 4 else 0)
        # Obstruct near-ready rival capacity gain; don't assume later relocation.
        if action_route(r):
            rivals = [o for o in game.players if o is not p and o.actions == 2]
            if any(sum(t.owner is o for t in r.posts) == len(r.posts) - 1 for o in rivals):
                benefit += 2.0
        if benefit > 0:
            best.append((benefit, q[index] if q is not None else 0, -index, index))
    return max(best)[-1] if best else None


def grant_plan(game, legal, q, legal_for_board):
    """Proof of a productive action-grant use: no naked Income/placement loop."""
    from game.route_planning import _observer_clone, _observer_knowledge
    from game.structured_actions import BonusMarkerInteraction
    from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
    from game.invariants import validate_game

    if game.turn_phase is not TurnPhase.ACTIONS or game.active_player != game.current_player_index:
        return None
    actor = game.active_player
    before = game.current_player.actions_remaining
    if before < 0 or q is not None and not all(isfinite(q[i]) for i in legal):
        return None
    eligible = [
        CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[m]))
        for m in ("3Actions", "4Actions")
    ]
    if not any(i in legal for i in eligible):
        return None
    knowledge = _observer_knowledge(game, actor)
    if knowledge is None:
        return None
    for marker in ("3Actions", "4Actions"):
        idx = CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[marker]))
        if idx not in legal:
            continue
        board = _observer_clone(game, actor, knowledge)
        board._apply_prevalidated_ai_action(idx, board.ai_action_mask())
        validate_game(board)
        if board.turn_phase is not TurnPhase.ACTIONS or board.current_player_index != actor:
            continue
        newlegal = tuple(legal_for_board(board))
        opts = [
            g
            for g in strategic_goal_candidates(board, newlegal, q)
            if g.route is not None
            and g.claim_index is not None
            and not g.ready
            and g.paid_cost > before
            and g.paid_cost <= board.current_player.actions_remaining
            and (g.kind in ("Actions", "BM") or g.estimated_gain >= 4)
        ]
        for g in opts[:2]:
            proofs = generate_route_candidates(
                board,
                requested_routes=(g.route,),
                requested_claim=g.claim_index,
                preferred_action=g.action_index,
                q_scores=q,
                legal_for_board=legal_for_board,
                budget=CandidateBudget(max_clones=8, max_steps=25, max_nodes=128),
                max_routes=1,
            )
            for proof in proofs:
                if (
                    proof.status == "certified"
                    and (not proof.terminal or proof.sole_public_win)
                    and proof.steps[-1] == g.claim_index
                    and proof.paid > before
                    and (
                        proof.paid >= before + 2
                        or (g.kind == "Actions" and game.current_player.actions == 2)
                    )
                ):
                    return idx, proof
    return None


def recovery_plan(game, legal_for_board, q=None):
    """Find a verified full-capacity Move–Claim when no pieces can be placed."""
    p = game.current_player
    if (
        game.game_end
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
        or stock(p) > 0
        or p.actions_remaining < 2
    ):
        return None
    if q is not None and not all(isfinite(q[i]) for i in legal_for_board(game)):
        return None
    options = []
    capacity = min(
        p.book, sum(post.owner is p for route in game.selected_map.routes for post in route.posts)
    )
    # Only unblocked routes; no assumptions about mandatory opponent reactions.
    routes = []
    for ri, r in enumerate(game.selected_map.routes):
        if r.permanent_bonus_marker or any(x.owner not in (None, p) for x in r.posts):
            continue
        holes = sum(x.owner is None for x in r.posts)
        if not 0 < holes <= p.book:
            continue
        routes.append((holes, ri))
    # Bounded public candidates. Enemy gains accounted through verified public margin.
    for _, ri in sorted(routes)[:24]:
        for proof in generate_route_candidates(
            game,
            requested_routes=(ri,),
            q_scores=q,
            legal_for_board=legal_for_board,
            budget=CandidateBudget(max_clones=8, max_steps=25, max_nodes=128),
            max_routes=1,
            split_move=True,
        ):
            if (
                proof.status != "certified"
                or proof.pending_claim
                or proof.method != "move"
                or proof.paid != 2
                or len(proof.steps) != 2 * capacity + 1
            ):
                continue
            if proof.terminal and not proof.sole_public_win:
                continue
            gain = proof.margin_delta + sum(proof.upgrades_delta) * 1.5
            if not proof.sole_public_win and (
                gain <= 0
                or not (
                    proof.offices_delta
                    or proof.markers_delta
                    or proof.score_delta > 0
                    or any(proof.upgrades_delta)
                )
            ):
                continue
            options.append(
                (
                    (
                        int(proof.sole_public_win),
                        gain / max(1, proof.paid),
                        proof.score_delta,
                        -proof.goal.route,
                    ),
                    proof,
                )
            )
    return max(options, key=lambda x: x[0])[1] if options else None


def first_actions_plan(game, legal, q, legal_for_board):
    """Complete an early first Actions upgrade only when the public coach agrees."""
    p = game.current_player
    if (
        game.game_end
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
        or p.actions_index != 0
        or p.actions_remaining < 2
        or max(other.score for other in game.players) > 10
        or _public_payback_horizon(game) <= 1
        or not all(isfinite(q[i]) for i in legal)
    ):
        return None
    routes = [
        i
        for i, route in enumerate(game.selected_map.routes)
        if action_route(route)
        and not route.permanent_bonus_marker
        and all(post.owner in (None, p) for post in route.posts)
        and 0 < sum(post.owner is None for post in route.posts) <= p.book
    ]
    if not routes:
        return None
    ranked = strategic_goal_candidates(game, legal, q)
    if ranked and ranked[0].kind not in ("Actions", "Income"):
        return None
    # Do not take apart a ready stronger goal or override a direct action upgrade.
    if any(item.ready and item.kind == "Actions" for item in ranked):
        return None
    if any(
        item.ready
        and item.kind not in ("Actions", "Income")
        and (not ranked or item.priority >= ranked[0].priority)
        for item in ranked
    ):
        return None
    candidates = generate_route_candidates(
        game,
        requested_routes=tuple(routes),
        requested_ability="Actions",
        q_scores=q,
        legal_for_board=legal_for_board,
        split_move=True,
        budget=CandidateBudget(max_clones=24, max_steps=84, max_nodes=384),
        max_routes=4,
    )
    valid = [
        proof
        for proof in candidates
        if proof.status == "certified"
        and proof.method in ("move", "place")
        and proof.paid_cost == 2
        and not proof.pending_claim
        and not proof.terminal
        and proof.upgrades_delta[0] == 1
        and not any(proof.opponent_vp_delta)
        and proof.margin_delta >= 0
    ]
    return max(
        valid,
        key=lambda proof: (
            proof.margin_delta,
            proof.score_delta,
            proof.first_q,
            -len(proof.steps),
            -proof.goal.route,
        ),
        default=None,
    )


def stocked_income_alternative(game, legal, q, legal_for_board, *, repeated=True):
    """Find a public constructive alternative to a redundant trader-only draw."""
    p = game.current_player
    if (
        game.game_end
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.current_player_index != game.active_player
        or not 1 <= p.actions_remaining <= 2
        or p.actions > 3
        or p.personal_supply_squares < 4
        or stock(p) < max(5, 2 * p.actions)
        or p.general_stock_circles
        or not p.general_stock_squares
        or marker_types(p) & {"3Actions", "4Actions"}
        or not all(isfinite(q[index]) for index in legal)
    ):
        return None
    if repeated:
        if p.actions_remaining != 1 or _public_payback_horizon(game) <= 1:
            return None
    elif p.personal_supply_squares < max(
        6, 2 * p.actions + p.actions_remaining
    ) or "ExchangeBonusMarker" in marker_types(p):
        # A first draw is only redundant when even the more conservative
        # trader reserve covers the remaining turn and another normal turn.
        # Keep any possible merchant draw or extra-action combo available.
        return None
    from game.adaptive_goals import select_teacher_goal

    ranked = strategic_goal_candidates(game, legal, q)
    if not ranked:
        return None
    # Do not invent a goal or spend a merchant just to avoid Income.
    goal = ranked[0]
    action = CODEC.decode(goal.action_index)
    if goal.route is None:
        return None
    route = game.selected_map.routes[goal.route]
    if isinstance(action, PostInteraction):
        chosen_route, post = game.post_context(action.post_slot)
        if (
            chosen_route is not route
            or action.shape is not PieceShape.TRADER
            or post.owner is not None
            or any(other.owner not in (None, p) for other in route.posts)
        ):
            return None
    elif not isinstance(action, RouteInteraction) or not goal.ready:
        return None
    item = select_teacher_goal(game, legal, q, legal_for_board=legal_for_board, candidates=(goal,))
    if item is None or item.verification is None:
        return None
    proof = item.verification
    if (
        proof.status not in ("certified", "partial-handoff")
        or not 1 <= proof.paid_cost <= p.actions_remaining
        or (repeated and proof.steps != (goal.action_index,))
        or not proof.steps
        or proof.steps[0] != goal.action_index
        or (proof.terminal and not proof.sole_public_win)
        or any(proof.opponent_vp_delta)
    ):
        return None
    return item.action_index
