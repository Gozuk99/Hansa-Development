"""Bounded same-turn winning action-grant choice after a real marker reveal."""

from copy import deepcopy

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.adaptive_route_candidates import CandidateBudget, generate_route_candidates
from game.route_planning import _observer_clone, _observer_knowledge, _outcome
from game.structured_actions import AbilityInteraction, BonusMarkerInteraction
from game.turn_state import TurnPhase


def _revealed_clone(game):
    """Retain only the target inventory explicitly revealed by the workflow.

    Borrow the existing public supply reconstructor by temporarily treating
    the revealed target markers and pending own token as known inventory.
    No unselected rival marker type or actual draw order is inspected.
    """
    actor = game.active_player
    memo = {id(game.ai_model): None} if game.ai_model is not None else {}
    scratch = deepcopy(game, memo)
    player = scratch.players[actor]
    target = scratch.exchange_target_player
    pending = scratch.pending_exchange_marker
    if target is None or pending is None:
        return None
    revealed = list(target.used_bonus_markers)
    own_used = list(player.used_bonus_markers)
    player.used_bonus_markers.extend(revealed)
    player.used_bonus_markers.append(pending)
    target.used_bonus_markers.clear()
    scratch.pending_exchange_marker = None
    scratch.exchange_target_player = None
    scratch.waiting_for_bm_exchange_bm = False
    knowledge = _observer_knowledge(scratch, actor)
    if knowledge is None:
        return None
    # Restore only the known revealed and own facts before sanitizing.
    player.used_bonus_markers[:] = own_used
    target.used_bonus_markers[:] = revealed
    scratch.pending_exchange_marker = pending
    scratch.exchange_target_player = target
    scratch.waiting_for_bm_exchange_bm = True
    pool, unknown = knowledge
    target_index = scratch.players.index(target)
    return _observer_clone(
        scratch, actor, (pool, tuple(x for x in unknown if x[0] != target_index))
    )


def _same_turn(board, actor, turn):
    return (
        not board.game_end
        and board.active_player == actor
        and board.current_player_index == actor
        and board.turn_number == turn
    )


def _apply(board, index, legal_for_board):
    mask = board.ai_action_mask()
    if not mask[index] or index not in legal_for_board(board):
        return False
    board._apply_prevalidated_ai_action(index, mask)
    return True


def _wins(board, actor, turn, legal_for_board):
    if not _same_turn(board, actor, turn) or board.turn_phase is not TurnPhase.ACTIONS:
        return ()
    player = board.players[actor]
    routes = [
        ri
        for ri, route in enumerate(board.selected_map.routes)
        if not route.permanent_bonus_marker
        and all(post.owner in (None, player) for post in route.posts)
        and player.score + sum(city.determine_controller() is player for city in route.cities) >= 20
        and 1 + sum(post.owner is None for post in route.posts) <= player.actions_remaining
    ]
    if len(routes) > 12:
        return ()
    return tuple(
        proof
        for ri in routes
        for proof in generate_route_candidates(
            board,
            requested_routes=(ri,),
            legal_for_board=legal_for_board,
            budget=CandidateBudget(max_clones=8, max_steps=25, max_nodes=128),
            max_routes=1,
        )
        if proof.status == "certified"
        and proof.terminal
        and proof.sole_public_win
        and not proof.pending_claim
    )


def revealed_exchange_terminal_choice(game, options, ordinary, legal_for_board):
    """Override only an ordinary nonwinning grant/upgrade choice with a proof.

    No prediction of an unresolved response; no private-terminal result; no
    speculative nonterminal preference. The original policy remains fallback.
    """
    if (
        game.use_mission_cards
        or game.game_end
        or not game.waiting_for_bm_exchange_bm
        or game.exchange_target_player is None
        or game.turn_phase is not TurnPhase.BONUS_MARKER_CHOICE
        or not 18 <= game.current_player.score < 20
        or not any(name in options for name in ("3Actions", "4Actions"))
        or ordinary
        not in (options.get("UpgradeAbility"), options.get("3Actions"), options.get("4Actions"))
    ):
        return None
    # Only a public route that can reach the printed-score trigger is in scope.
    player = game.current_player
    if not any(
        not route.permanent_bonus_marker
        and all(post.owner in (None, player) for post in route.posts)
        and player.score + sum(city.determine_controller() is player for city in route.cities) >= 20
        and 1 + sum(post.owner is None for post in route.posts) <= player.actions_remaining + 4
        for route in game.selected_map.routes
    ):
        return None
    actor, turn = game.active_player, game.turn_number
    base = _revealed_clone(game)
    if base is None:
        return None
    results = []
    for name in ("UpgradeAbility", "3Actions", "4Actions"):
        index = options.get(name)
        if index is None:
            continue
        branch = deepcopy(base)
        if not _apply(branch, index, legal_for_board) or not _same_turn(branch, actor, turn):
            continue

        # Existing paid capacity or held markers might already suffice. Compare
        # those on the ordinary branch rather than spending the new token blindly.
        def outcomes(board):
            before = _outcome(board, actor)
            return [
                (before.margin + proof.margin_delta, before.score + proof.score_delta)
                for proof in _wins(board, actor, turn, legal_for_board)
            ]

        proofs = outcomes(branch)
        for activation in ("UpgradeAbility", "3Actions", "4Actions"):
            marker = CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[activation]))
            trial = deepcopy(branch)
            if not _apply(trial, marker, legal_for_board) or not _same_turn(trial, actor, turn):
                continue
            if activation == "UpgradeAbility":
                choices = [
                    i
                    for i in legal_for_board(trial)
                    if isinstance(CODEC.decode(i), AbilityInteraction)
                ]
                for choice in choices:
                    upgraded = deepcopy(trial)
                    if _apply(upgraded, choice, legal_for_board):
                        proofs.extend(outcomes(upgraded))
            else:
                proofs.extend(outcomes(trial))
        for margin, score in proofs:
            # Compare absolute public terminal margin, not reward or Q.
            # Equivalent wins preserve the ordinary revealed choice.
            size = int(name[0]) if name in ("3Actions", "4Actions") else 0
            results.append((margin, score, index == ordinary, -size, index))
    if not results:
        return None
    selected = max(results)[-1]
    # This narrow correction only substitutes a proved action-grant choice.
    return selected if selected in (options.get("3Actions"), options.get("4Actions")) else ordinary
