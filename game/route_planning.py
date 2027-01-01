"""Bounded, observer-safe same-turn normal Move → Claim proof.

The planner is an optional selection helper, not a rules or reward system.
All chosen steps remain subject to the caller's current policy mask.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from random import Random
from time import monotonic

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_groups import (
    group_q_score,
    post_contexts_by_slot,
    representative_action,
    unmasked_action_groups,
)
from game.invariants import validate_game
from game.public_seat_facts import public_seat_facts
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from map_data.constants import PRIVILEGE_COLORS, STARTING_BONUS_MARKER_TYPES, UPGRADE_MAX_VALUES
from map_data.map1 import Map1
from map_data.map_attributes import BonusMarker

MAX_ROUTES = 4
MAX_ASSIGN_NODES = 512
MAX_CLONES = 32
MAX_PLAN_FORWARDS = 4
MAX_RIVAL_STEPS = 24
MAX_SECONDS = 0.5


@dataclass(frozen=True)
class RoutePlanStep:
    action_index: int
    actor: int
    turn_number: int
    turn_phase: TurnPhase
    paid_actions_spent_this_turn: int


@dataclass(frozen=True)
class RoutePlan:
    steps: tuple[RoutePlanStep, ...]
    target: int


@dataclass(frozen=True)
class _Outcome:
    score: int
    margin: int
    upgrades: tuple[int, ...]
    opponent_vp: tuple[int, ...]
    offices: int
    marker_count: int
    unused_markers: tuple[str, ...]
    tiles: tuple[str, ...]
    prestige: int
    reusable_merchants: int
    stock: tuple[int, int]
    personal_supply: tuple[int, int]
    actions_remaining: int
    terminal: bool
    won: bool


def _step(game, index):
    return RoutePlanStep(
        index,
        game.active_player,
        game.turn_number,
        game.turn_phase,
        game.current_player.paid_actions_spent_this_turn,
    )


def step_matches(game, step, legal_indices):
    """Check live step identity and permission; never execute an invalid queue."""
    return (
        not game.game_end
        and game.active_player == step.actor
        and game.current_player_index == step.actor
        and game.turn_number == step.turn_number
        and game.turn_phase is step.turn_phase
        and game.current_player.paid_actions_spent_this_turn == step.paid_actions_spent_this_turn
        and step.action_index in legal_indices
    )


def _shape_index(slot, shape):
    return CODEC.encode(
        PostInteraction(slot, PieceShape.TRADER if shape == "square" else PieceShape.MERCHANT)
    )


def _known_standard_supply(game):
    marker = getattr(game, "route_planning_standard_supply", None)
    if marker is False:
        return False
    configuration = getattr(game, "configuration", None)
    if configuration is not None:
        # Randomized starting locations retain the same public starter
        # multiset. Only an alternate supply undermines this proof.
        return not configuration.use_promo_markers
    return marker is True


def _observer_knowledge(game, actor, *, allow_displacement=False):
    """Reconstruct only the public-consistent marker multiset, not its actual order."""
    standard = _known_standard_supply(game)
    configuration = getattr(game, "configuration", None)
    alternate = getattr(game, "route_planning_standard_supply", None) is False or bool(
        getattr(configuration, "use_promo_markers", False)
    )
    if (
        not (standard or alternate)
        or game.pending_bonus_markers
        or game.replace_bonus_marker
        or game.pending_exchange_marker is not None
        or game.waiting_for_bm_exchange_bm
        or (
            game.has_pending_immediate_workflow
            and not (
                allow_displacement and game.immediate_pending_workflows == (TurnPhase.DISPLACEMENT,)
            )
        )
    ):
        return None
    board = game.selected_map
    manual = bool(
        not standard
        and getattr(configuration, "use_promo_markers", False)
        and getattr(configuration, "promo_marker_mode", None) == "manual"
    )
    if manual:
        # The selected supply is public; discard its ordering completely.
        available = Counter(configuration.promo_markers)
    else:
        available = Counter(board.STANDARD_BONUS_MARKER_SUPPLY)
        if not standard:
            # For unknown custom/random mixes, only public upper bounds.
            available.update(board.PROMO_BONUS_MARKERS)
    available.update(STARTING_BONUS_MARKER_TYPES)
    available.subtract(marker.type for player in game.players for marker in player.bonus_markers)
    available.subtract(marker.type for marker in game.players[actor].used_bonus_markers)
    available.subtract(route.bonus_marker.type for route in board.routes if route.bonus_marker)
    unknown = tuple(
        (seat, len(player.used_bonus_markers))
        for seat, player in enumerate(game.players)
        if seat != actor
    )
    pool = tuple(sorted(available.elements()))
    hidden_count = len(board.bonus_marker_pool) + sum(count for _, count in unknown)
    if any(count < 0 for count in available.values()):
        return None
    if standard or manual:
        if len(pool) != hidden_count:
            return None
    else:
        # A deterministic feasible hidden multiset, not a prediction of the draw.
        # The existing proof stops before any hidden replacement or response.
        if len(pool) < hidden_count or len(pool) - hidden_count != sum(
            board.PROMO_BONUS_MARKERS.values()
        ):
            return None
        pool = pool[:hidden_count]
    if game.use_mission_cards:
        # Only the actor's own mission card is known. Unknown historical
        # missions are unsupported rather than guessed from another seat.
        known = frozenset(game.players[actor].mission_card or ())
        if game.map_num != 1 or known not in {frozenset(card) for card in Map1.MISSION_CARDS}:
            return None
    return pool, unknown


def _observer_clone(game, actor, knowledge):
    # Do not copy a potentially large attached desktop NN; it is not needed
    # to execute hypothetical engine actions or encode the observer.
    memo = {id(game.ai_model): None} if game.ai_model is not None else {}
    board = deepcopy(game, memo)
    pool, unknown = knowledge
    pool = list(pool)
    for seat, count in unknown:
        types, pool = pool[:count], pool[count:]
        board.players[seat].used_bonus_markers[:] = [
            BonusMarker(marker, board.players[seat]) for marker in types
        ]
    board.selected_map.bonus_marker_pool[:] = pool
    if board.use_mission_cards:
        known = frozenset(board.players[actor].mission_card)
        cards = sorted(tuple(card) for card in Map1.MISSION_CARDS if frozenset(card) != known)
        for seat, player in enumerate(board.players):
            if seat != actor:
                player.mission_card = list(cards.pop(0))
        board.selected_map.mission_cards[:] = [list(card) for card in cards]
    board.rng = Random(0)
    board.selected_map.rng = board.rng
    board.set_interactive_errors(False)
    return board


def _outcome(board, actor):
    player = board.players[actor]
    scores = [facts[-1] for facts in public_seat_facts(board)]
    if board.use_mission_cards:
        scores[actor] += board.get_mission_card_points(player)
    won = bool(board.game_end and not board.use_mission_cards and board.end_the_game() == [player])
    return _Outcome(
        scores[actor],
        scores[actor] - max(score for seat, score in enumerate(scores) if seat != actor),
        (
            player.actions_index,
            player.bank,
            player.book,
            PRIVILEGE_COLORS.index(player.privilege),
            player.keys_index,
        ),
        tuple(other.score for seat, other in enumerate(board.players) if seat != actor),
        sum(
            office.controller is player
            for city in board.selected_map.cities
            for office in city.offices
        ),
        len(player.bonus_markers) + len(player.used_bonus_markers),
        tuple(sorted(marker.type for marker in player.bonus_markers)),
        tuple(sorted(player.tiles)),
        (
            board.selected_map.specialprestigepoints.get_special_prestige_points_for_player(player)
            if board.selected_map.specialprestigepoints is not None
            else 0
        ),
        player.personal_supply_circles
        + player.general_stock_circles
        + sum(
            post.owner is player and post.owner_piece_shape == "circle"
            for route in board.selected_map.routes
            for post in route.posts
        ),
        (
            player.personal_supply_squares + player.general_stock_squares,
            player.personal_supply_circles + player.general_stock_circles,
        ),
        (player.personal_supply_squares, player.personal_supply_circles),
        player.actions_remaining,
        board.game_end,
        won,
    )


def _dominates(better, baseline):
    """Strict realized improvement; do not decide incomparable tradeoffs."""
    if baseline.won:
        return False
    if better.terminal:
        return better.won
    if baseline.terminal:
        return False
    return (
        better.score >= baseline.score
        and better.margin >= baseline.margin
        and (
            better.score > baseline.score
            and better.margin > baseline.margin
            or better.upgrades != baseline.upgrades
        )
        and all(a >= b for a, b in zip(better.upgrades, baseline.upgrades, strict=True))
        and all(a <= b for a, b in zip(better.opponent_vp, baseline.opponent_vp, strict=True))
        and better.offices >= baseline.offices
        and better.marker_count >= baseline.marker_count
        and Counter(better.unused_markers) >= Counter(baseline.unused_markers)
        and Counter(better.tiles) >= Counter(baseline.tiles)
        and better.prestige >= baseline.prestige
        and better.reusable_merchants >= baseline.reusable_merchants
        and all(a >= b for a, b in zip(better.stock, baseline.stock, strict=True))
        and all(
            a >= b for a, b in zip(better.personal_supply, baseline.personal_supply, strict=True)
        )
        and better.actions_remaining >= baseline.actions_remaining
    )


def _benefit(better, old):
    return better.won or (
        not better.terminal
        and better.score >= old.score
        and better.margin >= old.margin
        and (
            better.score > old.score
            or better.upgrades != old.upgrades
            or better.offices > old.offices
            or better.marker_count > old.marker_count
            or better.prestige > old.prestige
        )
    )


def _useful_upgrade(game, index):
    action = CODEC.decode(index)
    if not isinstance(action, RouteInteraction) or not 3 <= action.interaction_slot <= 6:
        return False
    route = game.selected_map.routes[action.route_slot]
    endpoint, choice = divmod(action.interaction_slot - 3, 2)
    upgrades = route.cities[endpoint].upgrade_city_type
    if choice >= len(upgrades):
        return False
    ability = upgrades[choice].lower()
    return ability in UPGRADE_MAX_VALUES and (
        getattr(game.current_player, ability) != UPGRADE_MAX_VALUES[ability]
    )


def _potential(route, player):
    if route.bonus_marker or route.permanent_bonus_marker:
        return True
    return any(
        city.determine_controller() is player
        or (
            city.has_empty_office()
            and player.player_can_claim_office(city.get_next_open_office_color())
        )
        or any(
            ability.lower() in UPGRADE_MAX_VALUES
            and getattr(player, ability.lower()) != UPGRADE_MAX_VALUES[ability.lower()]
            for ability in city.upgrade_city_type
        )
        for city in route.cities
    )


def _same_scope(board, actor, turn):
    return (
        board.active_player == actor
        and board.current_player_index == actor
        and board.turn_number == turn
    )


def _settled(board, actor, turn, pool_count, *, allow_handoff=False):
    # A normal second paid action can automatically advance the turn. Certify
    # that exact public handoff, without looking at or scoring its next actor.
    # A changed draw supply, pending replacement, or response cannot be proved
    # from a canonical hidden-marker ordering.
    if (
        board.has_pending_immediate_workflow
        or board.pending_bonus_markers
        or board.pending_exchange_marker is not None
        or board.waiting_for_bm_exchange_bm
        or board.replace_bonus_marker
        or len(board.selected_map.bonus_marker_pool) != pool_count
    ):
        return False
    if board.game_end:
        return (
            _same_scope(board, actor, turn)
            and not board.use_mission_cards
            and board.turn_phase is TurnPhase.GAME_OVER
        )
    if _same_scope(board, actor, turn):
        return board.turn_phase in (TurnPhase.ACTIONS, TurnPhase.TURN_COMPLETE)
    successor = (actor + 1) % len(board.players)
    return (
        allow_handoff
        and board.turn_number == turn + 1
        and board.active_player == successor
        and board.current_player_index == successor
        and board.current_player.paid_actions_spent_this_turn == 0
        and board.turn_phase is TurnPhase.ACTIONS
    )


def _permitted(board, legal_for_board):
    raw = board.ai_action_mask()
    legal = tuple(index for index, allowed in enumerate(raw) if allowed)
    if legal_for_board is not None:
        allowed = set(legal_for_board(board))
        legal = tuple(index for index in legal if index in allowed)
    return raw, legal


def _apply(board, index, legal_for_board):
    raw, legal = _permitted(board, legal_for_board)
    if index not in legal:
        return None
    step = _step(board, index)
    board._apply_prevalidated_ai_action(index, raw)
    return step


def _rival(game, actor, first, knowledge, score_board, legal_for_board, deadline):
    board = _observer_clone(game, actor, knowledge)
    initial = board.current_player.paid_actions_spent_this_turn
    turn = board.turn_number
    pool_count = len(board.selected_map.bonus_marker_pool)
    index = first
    for attempt in range(MAX_RIVAL_STEPS):
        if monotonic() > deadline:
            return None
        spent = board.players[actor].paid_actions_spent_this_turn - initial
        if board.game_end or spent == 2:
            return (
                _outcome(board, actor)
                if _settled(board, actor, turn, pool_count, allow_handoff=spent == 2)
                else None
            )
        if not _same_scope(board, actor, turn):
            return None
        if spent > 2 or board.turn_phase not in (TurnPhase.ACTIONS, TurnPhase.MOVE_PIECES):
            return None
        # An ordinary Move does not reveal hidden cards or bonus markers.
        # Do not evaluate a hypothetical exchange, marker effect, or reveal.
        if board.pending_bonus_markers or board.pending_exchange_marker is not None:
            return None
        if attempt:
            _, legal = _permitted(board, legal_for_board)
            groups = unmasked_action_groups(board, legal)
            if not groups:
                return None
            values = score_board(board)
            if monotonic() > deadline or not all(isfinite(values[index]) for index in legal):
                return None
            group = max(groups, key=lambda group: group_q_score(values, group))
            index = representative_action(group, values)
        if not isinstance(
            CODEC.decode(index), (PostInteraction, IncomeInteraction, RouteInteraction)
        ):
            return None
        if _apply(board, index, legal_for_board) is None:
            return None
    return None


def _assign_targets(game, legal, groups, q_scores, preferred, deadline):
    actor = game.current_player
    contexts = post_contexts_by_slot(game)
    group_for = {index: group for group in groups for index in group}
    legal = set(legal)
    slots = {post: slot for slot, (_, _, post) in enumerate(contexts)}
    donors = []
    movable = set()
    for slot, (route_slot, route, post) in enumerate(contexts):
        if post.owner is not actor:
            continue
        index = _shape_index(slot, post.owner_piece_shape)
        if index not in legal:
            continue
        movable.add(slot)
        count = sum(p.owner is actor for p in route.posts)
        if count == len(route.posts) and _potential(route, actor):
            continue
        if count == len(route.posts) - 1 and _potential(route, actor):
            hole = next((p for p in route.posts if p.owner is None), None)
            if hole is not None and any(
                _shape_index(slots[hole], shape) in legal for shape in ("square", "circle")
            ):
                continue
        if any(
            sum(p.owner is opponent for p in route.posts) >= len(route.posts) - 1
            for opponent in game.players
            if opponent is not actor
        ):
            continue
        group = group_for.get(index, (index,))
        donors.append(
            (
                slot,
                post.owner_piece_shape,
                route_slot,
                post.region,
                group_q_score(q_scores, group),
                group,
            )
        )
    capacity = min(actor.book, len(movable))
    if capacity < 2 or len(donors) < capacity:
        return []
    donors.sort(key=lambda donor: -donor[4])
    targets = []
    nodes = 0
    preferred_group = group_for.get(preferred, (preferred,))
    selected = CODEC.decode(preferred)
    own = (
        isinstance(selected, PostInteraction)
        and game.post_context(selected.post_slot)[1].owner is actor
    )
    for route_slot, route in enumerate(game.selected_map.routes):
        if monotonic() > deadline or nodes >= MAX_ASSIGN_NODES:
            break
        if (
            route.permanent_bonus_marker
            or not _potential(route, actor)
            or any(post.owner not in (None, actor) for post in route.posts)
        ):
            continue
        holes = [(slots[post], post) for post in route.posts if post.owner is None]
        if len(holes) != capacity:
            continue
        options = {
            slot: [
                donor
                for donor in donors
                if donor[2] != route_slot
                and post.required_shape in (None, donor[1])
                and actor.is_valid_region_transition(donor[3], post.region)
            ]
            for slot, post in holes
        }
        if any(not choices for choices in options.values()):
            continue
        order = sorted(options, key=lambda slot: len(options[slot]))
        pairs = []

        def assign(depth, used):
            nonlocal nodes
            if nodes >= MAX_ASSIGN_NODES or monotonic() > deadline:
                return False
            nodes += 1
            if depth == len(order):
                return not own or any(donor[5] == preferred_group for _, donor in pairs)
            for donor in options[order[depth]]:
                if donor[0] in used:
                    continue
                pairs.append((order[depth], donor))
                used.add(donor[0])
                if assign(depth + 1, used):
                    return True
                used.remove(donor[0])
                pairs.pop()
                if nodes >= MAX_ASSIGN_NODES or monotonic() > deadline:
                    break
            return False

        if not assign(0, set()):
            continue
        pairs.sort(
            key=lambda pair: (pair[1][5] == preferred_group if own else False, pair[1][4]),
            reverse=True,
        )
        steps = tuple(_shape_index(donor[0], donor[1]) for _, donor in pairs)
        steps += tuple(_shape_index(slot, donor[1]) for slot, donor in pairs)
        targets.append((pairs[0][1][4], route_slot, steps))
    targets.sort(
        key=lambda item: (-item[0], (item[1] + game.turn_number) % len(game.selected_map.routes))
    )
    return targets[:MAX_ROUTES]


def select_route_plan(
    game, action_index, legal_indices, groups, q_scores, score_board, *, legal_for_board=None
):
    """Find a fully legal, strictly better same-turn Move/Claim or return None.

    Selection and execution stay separate. An actual model-selected action
    is compared with its deterministic two-paid-action continuation, not a
    hand-picked weak alternative or synthetic reward.
    """
    try:
        if (
            game.game_end
            or game.turn_phase is not TurnPhase.ACTIONS
            or game.active_player != game.current_player_index
            or game.current_player.actions_remaining < 2
            or action_index not in legal_indices
            or not all(isfinite(q_scores[index]) for index in legal_indices)
        ):
            return None
        action = CODEC.decode(action_index)
        if not (
            isinstance(action, IncomeInteraction)
            or isinstance(action, PostInteraction)
            and game.post_context(action.post_slot)[1].owner in (None, game.current_player)
        ):
            return None
        # Already available useful upgrades are not delayed by a speculative
        # two-action sequence, even if the NN selected another action.
        if any(_useful_upgrade(game, index) for index in legal_indices):
            return None
        actor, turn = game.active_player, game.turn_number
        knowledge = _observer_knowledge(game, actor)
        if knowledge is None:
            return None
        deadline = monotonic() + MAX_SECONDS
        targets = _assign_targets(game, legal_indices, groups, q_scores, action_index, deadline)
        if not targets:
            return None
        original = _outcome(game, actor)
        rival = _rival(game, actor, action_index, knowledge, score_board, legal_for_board, deadline)
        if rival is None:
            return None
        clones = 1
        forwards = 0
        initial_paid = game.current_player.paid_actions_spent_this_turn
        pool_count = len(game.selected_map.bonus_marker_pool)
        for _, target, indices in targets:
            if monotonic() > deadline or clones >= MAX_CLONES or forwards >= MAX_PLAN_FORWARDS:
                break
            board = _observer_clone(game, actor, knowledge)
            clones += 1
            steps = []
            for index in indices:
                if monotonic() > deadline or not _same_scope(board, actor, turn):
                    break
                step = _apply(board, index, legal_for_board)
                if step is None:
                    break
                steps.append(step)
            if (
                len(steps) != len(indices)
                or not _settled(board, actor, turn, pool_count)
                or board.turn_phase is not TurnPhase.ACTIONS
                or board.current_player.paid_actions_spent_this_turn != initial_paid + 1
                or not board.selected_map.routes[target].is_controlled_by(board.current_player)
            ):
                continue
            _, legal = _permitted(board, legal_for_board)
            choices = [
                index
                for index in legal
                if isinstance(CODEC.decode(index), RouteInteraction)
                and CODEC.decode(index).route_slot == target
            ]
            if not choices:
                continue
            values = score_board(board)
            forwards += 1
            if monotonic() > deadline or not all(isfinite(values[index]) for index in choices):
                return None
            for index in sorted(choices, key=lambda index: -values[index]):
                if monotonic() > deadline or clones >= MAX_CLONES:
                    return None
                branch = deepcopy(board)
                clones += 1
                step = _apply(branch, index, legal_for_board)
                if (
                    step is None
                    or not _settled(branch, actor, turn, pool_count, allow_handoff=True)
                    or branch.players[actor].paid_actions_spent_this_turn != initial_paid + 2
                ):
                    continue
                result = _outcome(branch, actor)
                if _benefit(result, original) and _dominates(result, rival):
                    validate_game(branch)
                    if monotonic() <= deadline:
                        return RoutePlan(tuple(steps + [step]), target)
                    return None
    except (
        AssertionError,
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ):
        # Legacy or unsupported board/workflow, invalid masks, and interrupted
        # proof all fall back to the actual model-selected legal action.
        return None
    return None
