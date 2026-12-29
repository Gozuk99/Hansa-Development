"""Opt-in training-only final-Move search lessons harvested from actual play."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
import math
import random

import torch

from ai.observation_encoder import ObservationEncoder
from experiments.save_search import _HansaBatchAdapter, _validate_snapshot
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import post_contexts_by_slot
from game.invariants import validate_game
from game.structured_actions import PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from training.self_play import valuable_completed_route_slots


@dataclass(frozen=True)
class MovePlacementWitness:
    game: object
    restored_action: int
    key: tuple


def _completion_groups(game, groups, contexts):
    """Return only legal semantic groups that would fill a genuine new route."""
    player = game.current_player
    result = []
    for group in groups:
        routes = set()
        for index in group:
            action = DEFAULT_ACTION_CODEC.decode(index)
            if not isinstance(action, PostInteraction) or action.post_slot >= len(contexts):
                break
            route_slot, route, post = contexts[action.post_slot]
            if post.owner is not None or not all(
                other is post or other.owner is player for other in route.posts
            ):
                break
            routes.add(route_slot)
        else:
            if len(routes) == 1:
                result.append((group, routes.pop()))
    return tuple(result)


class FinalPlacementPool:
    """Bounded per-batch training-only reservoir; no model/RNG changes."""

    def __init__(self, capacity=40):
        if not 1 <= capacity <= 40:
            raise ValueError("Final-placement capacity must be 1–40")
        self.capacity = capacity
        self.per_cell = math.ceil(capacity / 9)
        self._cells = defaultdict(list)
        self._keys = set()
        self.capture_errors = 0

    @staticmethod
    def _cell(game):
        return game.map_num, len(game.players)

    def capture(self, game, action, groups, contexts, pending):
        """Called only at a predicted exact, final normal-Move restoration."""
        cell = self._cell(game)
        if (
            len(pending) >= 2
            or len(self._keys) >= self.capacity
            or len(self._cells[cell]) + len(pending) >= self.per_cell
            or game.normal_move_pre_board_snapshot is None
        ):
            return None
        completions = _completion_groups(game, groups, contexts)
        if not completions:
            return None
        decoded = DEFAULT_ACTION_CODEC.decode(action)
        # Suppress repeating one tactical error every turn. Distinct cell,
        # restored route, shape, and proposed completed route are retained.
        key = (
            *cell,
            contexts[decoded.post_slot][0],
            decoded.shape,
            tuple(sorted({route for _, route in completions})),
        )
        if key in self._keys or any(witness.key == key for witness in pending):
            return None
        model = getattr(game, "ai_model", None)
        snapshot = deepcopy(game, {id(model): None} if model is not None else None)
        return MovePlacementWitness(snapshot, action, key)

    def add_completed_game(self, pending):
        """No unsuccessful/capped trajectory or evaluation data reaches pool."""
        for witness in pending:
            cell = self._cell(witness.game)
            if (
                witness.key not in self._keys
                and len(self._keys) < self.capacity
                and len(self._cells[cell]) < self.per_cell
            ):
                self._cells[cell].append(witness)
                self._keys.add(witness.key)

    def drain(self):
        # Interleave map/player cells so first-in order cannot monopolize time.
        batches = tuple(self._cells[key] for key in sorted(self._cells))
        result = tuple(
            batch[index]
            for index in range(self.per_cell)
            for batch in batches
            if index < len(batch)
        )
        self._cells.clear()
        self._keys.clear()
        return result


def find_final_placement_preference(
    witness, model, *, seed, max_seconds, full_income_square_green_city=False
):
    # Local import avoids a cycle with the shared teacher/optimizer.
    from experiments.search_teacher import (
        LessonResult,
        Preference,
        _clear_improvement,
        _first_action,
        _policy_state,
        _ranked_groups,
        _rollouts,
    )

    if model.training:
        raise ValueError("Final placement search requires the model in eval mode")
    if max_seconds <= 0:
        raise ValueError("Invalid final placement search bounds")
    deadline = perf_counter() + max_seconds
    game = witness.game
    root = game.active_player
    if (
        game.game_end
        or game.turn_phase is not TurnPhase.MOVE_PIECES
        or root != game.current_player_index
        or len(game.current_player.holding_pieces) != 1
        or game.normal_move_pre_board_snapshot is None
        or game.waiting_for_bm_move_any_2
    ):
        return LessonResult("placement_unsupported")
    try:
        knowledge = _validate_snapshot(game)
    except ValueError:
        return LessonResult("placement_hidden_information")
    encoder = ObservationEncoder()
    adapter = _HansaBatchAdapter(torch, model, encoder, DEFAULT_ACTION_CODEC, TurnPhase.ACTIONS, 4)
    state = _policy_state(game, adapter.decision(game), full_income_square_green_city)
    if state is None or witness.restored_action not in state.legal:
        return LessonResult("placement_no_choice")
    contexts = post_contexts_by_slot(game)
    if any(
        isinstance(action, PostInteraction)
        and contexts[action.post_slot][2].owner is game.current_player
        for action in (DEFAULT_ACTION_CODEC.decode(index) for index in state.legal)
    ):
        return LessonResult("placement_not_final")
    values = adapter.evaluate([(game, state)])[0]
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Nonfinite final-placement policy estimate")
    ranked = _ranked_groups(game, state, values)
    if not ranked or witness.restored_action not in ranked[0]:
        return LessonResult("placement_q1_changed")
    baseline = _first_action(ranked[0], values)
    if baseline != witness.restored_action:
        # Do not assume an arbitrary alias restores the same board.
        baseline = witness.restored_action
    # Re-prove exact full occupancy restoration through the real engine. The
    # genuine prior snapshot is copied with player references by deepcopy.
    trial = deepcopy(game)
    prior = trial.normal_move_pre_board_snapshot
    adapter.apply(trial, baseline, state)
    if (
        trial.turn_phase is TurnPhase.MOVE_PIECES
        or tuple(
            tuple((post.owner, post.owner_piece_shape) for post in route.posts)
            for route in trial.selected_map.routes
        )
        != prior
    ):
        return LessonResult("placement_not_restoration")
    validate_game(trial)

    candidates = []
    for group, route_slot in _completion_groups(game, ranked[1:], contexts):
        if perf_counter() >= deadline:
            return LessonResult("placement_budget")
        action = _first_action(group, values)
        trial = deepcopy(game)
        adapter.apply(trial, action, state)
        player = trial.players[root]
        if (
            trial.game_end
            or trial.turn_phase is not TurnPhase.ACTIONS
            or trial.active_player != root
            or not trial.selected_map.routes[route_slot].is_controlled_by(player)
        ):
            continue
        validate_game(trial)
        valuable = route_slot in valuable_completed_route_slots(trial, player)
        if not any(
            isinstance(legal, RouteInteraction)
            and legal.route_slot == route_slot
            and (valuable or legal.interaction_slot in (1, 2))
            for legal in trial.get_legal_actions()
        ):
            continue
        candidates.append((group, action, route_slot))
        if len(candidates) == 3:
            break
    if not candidates:
        return LessonResult("placement_no_useful_claim")

    rng = random.Random(seed)
    actions = [baseline] + [candidate[1] for candidate in candidates]
    receipts = [set() for _ in actions]
    outcomes, interactions = _rollouts(
        game,
        adapter,
        knowledge,
        actions,
        rng.getrandbits(64),
        deadline,
        100,
        full_income_square_green_city=full_income_square_green_city,
        claimed_routes=receipts,
    )
    if outcomes[0] is None:
        return LessonResult("placement_incomplete", interactions=interactions)
    improved = [
        i
        for i, outcome in enumerate(outcomes[1:], 1)
        if outcome is not None
        and candidates[i - 1][2] in receipts[i]
        and _clear_improvement(outcome, outcomes[0])
    ]
    if not improved:
        return LessonResult("placement_no_improvement", interactions=interactions)
    best = max(improved, key=lambda i: (outcomes[i].won, outcomes[i].margin, outcomes[i].score))
    comparisons = 0
    for confirmation in range(3):
        receipts = [set(), set()]
        outcomes, used = _rollouts(
            game,
            adapter,
            knowledge,
            (baseline, actions[best]),
            rng.getrandbits(64),
            deadline,
            100,
            greedy=confirmation == 0,
            full_income_square_green_city=full_income_square_green_city,
            claimed_routes=receipts,
        )
        interactions += used
        if any(outcome is None for outcome in outcomes):
            return LessonResult(
                "placement_incomplete", interactions=interactions, comparisons=comparisons
            )
        comparisons += 1
        if candidates[best - 1][2] not in receipts[1] or not _clear_improvement(
            outcomes[1], outcomes[0]
        ):
            return LessonResult(
                "placement_unconfirmed", interactions=interactions, comparisons=comparisons
            )
    return LessonResult(
        "accepted",
        Preference(
            encoder.get_game_state(game, root).detach().cpu(), candidates[best - 1][0], ranked[0]
        ),
        interactions,
        comparisons,
        "final_placement",
    )
