"""Expose bounded public marker-exhaustion proofs to the playing coach."""

from game.route_planning import _observer_clone, _observer_knowledge, _step
from game.tactical_finish import find_tactical_finish
from game.turn_state import TurnPhase


def possible_marker_finish(game):
    """Cheap conservative gate for two- or three-marker finishing lines."""
    remaining = len(game.selected_map.bonus_marker_pool)
    if (
        game.game_end
        or game.use_mission_cards
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
        or game.has_pending_immediate_workflow
        or game.replace_bonus_marker
        or not 1 <= remaining <= 2
    ):
        return False
    actor = game.current_player
    routes = [
        r
        for r in game.selected_map.routes
        if r.bonus_marker
        and not r.has_permanent_bm_type
        and all(p.owner in (None, actor) for p in r.posts)
    ]
    needed = remaining + 1
    if len(routes) < needed:
        return False
    optimistic_cost = sum(
        sorted(1 + any(p.owner is None for p in r.posts) for r in routes)[:needed]
    )
    grants = [*actor.bonus_markers, *(r.bonus_marker for r in routes)]
    available = actor.actions_remaining + sum(
        int(m.type[0]) for m in grants if m.type in ("3Actions", "4Actions")
    )
    return available >= optimistic_cost


def marker_finish_plan(game, legal, legal_for_board, *, max_seconds=0.4):
    """Return only engine-proved, policy-mask-legal same-turn winning steps."""
    if not possible_marker_finish(game):
        return ()
    actor = game.current_player_index
    knowledge = _observer_knowledge(game, actor)
    if knowledge is None:
        return ()
    board = _observer_clone(game, actor, knowledge)
    proof = find_tactical_finish(board, max_seconds=max_seconds)
    if proof is None or proof.action_indices[0] not in legal:
        return ()
    rng = board.rng.getstate()
    turn = board.turn_number
    bindings = []
    for index in proof.action_indices:
        if (
            board.game_end
            or board.active_player != actor
            or board.current_player_index != actor
            or board.turn_number != turn
            or index not in legal_for_board(board)
        ):
            return ()
        mask = board.ai_action_mask()
        if not mask[index]:
            return ()
        bindings.append(_step(board, index))
        board._apply_prevalidated_ai_action(index, mask)
        if board.rng.getstate() != rng:
            return ()
    if not board.game_end or board.end_the_game() != [board.players[actor]]:
        return ()
    if tuple(p.final_score for p in board.players) != proof.final_scores:
        return ()
    return tuple(bindings)
