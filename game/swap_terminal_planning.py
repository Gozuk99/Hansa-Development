"""Bounded public proof of a winning free Swap Office followed by a ready claim."""

from copy import deepcopy
from dataclasses import dataclass

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE, city_pair_catalogue
from game.invariants import validate_game
from game.route_planning import RoutePlanStep, _observer_clone, _observer_knowledge, _outcome, _step
from game.structured_actions import BonusMarkerInteraction, CityInteraction, RouteInteraction
from game.turn_state import TurnPhase

SWAP_OFFICE = CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"]))
MAX_DIRECT_CLAIMS = 12
MAX_SWAPS = 6
MAX_PROOFS = 48


@dataclass(frozen=True)
class SwapWinProof:
    bindings: tuple[RoutePlanStep, ...]
    final_scores: tuple[int, ...]


def possible_swap_win(game, legal):
    """Cheap gate: one ready claim, held Swap and a visible ending trigger."""
    return (
        not game.game_end
        and not game.use_mission_cards
        and game.turn_phase is TurnPhase.ACTIONS
        and game.current_player_index == game.active_player
        and game.current_player.actions_remaining >= 1
        and SWAP_OFFICE in legal
        and (
            max(p.score for p in game.players) >= 18
            or game.selected_map.max_full_cities
            - sum(city.city_is_full() for city in game.selected_map.cities)
            <= 1
            or not game.selected_map.bonus_marker_pool
        )
        and any(isinstance(CODEC.decode(index), RouteInteraction) for index in legal)
    )


def winning_swap_plan(
    game, legal, legal_for_board, *, stopped=None, can_expand=None, check_direct=True
):
    """Return only an actual same-turn strictly higher-score sole public win.

    Compare direct claims first. No mission hands, hidden replacement draw, or
    opponent choice can establish this receipt. Both selection and claim are
    checked against the live engine and the caller's policy mask.
    """
    legal = tuple(legal)
    if not possible_swap_win(game, legal):
        return None
    actor = game.active_player
    turn = game.turn_number
    knowledge = _observer_knowledge(game, actor)
    if knowledge is None:
        return None
    base = _observer_clone(game, actor, knowledge)
    claims = [i for i in legal if isinstance(CODEC.decode(i), RouteInteraction)]
    if len(claims) > MAX_DIRECT_CLAIMS:
        return None
    expansions = 0

    def expand():
        nonlocal expansions
        if (
            expansions >= MAX_PROOFS
            or (stopped is not None and stopped())
            or (can_expand is not None and not can_expand())
        ):
            return False
        expansions += 1
        return True

    def apply(board, index, expected_phase):
        if (
            board.game_end
            or board.active_player != actor
            or board.current_player_index != actor
            or board.turn_number != turn
            or board.turn_phase is not expected_phase
            or index not in legal_for_board(board)
        ):
            return None
        mask = board.ai_action_mask()
        if not mask[index]:
            return None
        step = _step(board, index)
        rng = board.rng.getstate()
        board._apply_prevalidated_ai_action(index, mask)
        validate_game(board)
        return step if board.rng.getstate() == rng else None

    # Do not consume a marker to achieve a win that a direct claim already
    # provides. A direct claim with an unknown terminal result is not evidence.
    if check_direct:
        for claim in claims:
            if not expand():
                return None
            branch = deepcopy(base)
            direct = apply(branch, claim, TurnPhase.ACTIONS)
            if branch.game_end and (direct is None or _outcome(branch, actor).won):
                return None

    if not expand():
        return None
    activated = deepcopy(base)
    first = apply(activated, SWAP_OFFICE, TurnPhase.ACTIONS)
    if first is None or not activated.waiting_for_bm_swap_office:
        return None
    catalogue = city_pair_catalogue(activated.selected_map.cities)
    choices = []
    for index in legal_for_board(activated):
        action = CODEC.decode(index)
        if not isinstance(action, CityInteraction):
            continue
        slot = action.city_interaction_slot
        if not 0 <= slot < len(catalogue):
            continue
        city, (left, right) = catalogue[slot]
        # This is a narrow rightward control-transfer proof, not arbitrary
        # swaps or a reason to discard a useful marker during ordinary play.
        if (
            city.offices[left].controller is activated.current_player
            and city.offices[right].controller is not activated.current_player
        ):
            choices.append(index)
    candidates = []
    for swap in sorted(choices)[:MAX_SWAPS]:
        if not expand():
            break
        middle = deepcopy(activated)
        selection = apply(middle, swap, TurnPhase.BONUS_MARKER_CHOICE)
        if selection is None or middle.turn_phase is not TurnPhase.ACTIONS:
            continue
        for claim in claims:
            route = middle.selected_map.routes[CODEC.decode(claim).route_slot]
            if route.bonus_marker or route.permanent_bonus_marker:
                continue
            if not expand():
                break
            end = deepcopy(middle)
            final = apply(end, claim, TurnPhase.ACTIONS)
            if final is None or not end.game_end:
                continue
            if end.has_pending_immediate_workflow or end.pending_bonus_markers:
                continue
            outcome = _outcome(end, actor)
            if not outcome.won or outcome.margin <= 0:
                # Do not promote even an engine-resolved score tie as a
                # strictly higher-score guaranteed win.
                continue
            scores = tuple(player.final_score for player in end.players)
            proof = SwapWinProof((first, selection, final), scores)
            candidates.append((outcome.margin, outcome.score, -swap, -claim, proof))
    return max(candidates, key=lambda item: item[:4])[-1] if candidates else None
