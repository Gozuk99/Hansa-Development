"""Verified first-setup preferences, independent of the demonstration's Q rewards.

A witness supplies a legal intended *first action* from a completed recorded
training demonstration. The witness does not supply its later actions.
Only fresh paired rollouts of the current model may certify a preference.
"""

from collections import Counter, defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass
import math
import random
from time import perf_counter

import torch

from ai.observation_encoder import ObservationEncoder
from experiments import search_teacher as search
from experiments.save_search import _HansaBatchAdapter, _validate_snapshot
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import (
    ai_exchange_loop_indices,
    ai_swap_office_indices,
    unmasked_action_groups,
)
from game.structured_actions import IncomeInteraction, PostInteraction
from game.turn_state import TurnPhase
from map_data.constants import (
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    CITY_KEYS_MAX_VALUES,
    PRIVILEGE_COLORS,
)
from training.upgrade_demonstrations import track_index


@dataclass(frozen=True)
class SetupWitness:
    game: object
    intended_action: int
    ability: str
    target_track_index: int
    restrict_fresh_opening: bool = False
    key: tuple = ()


class SetupWitnessPool:
    """Bounded, training-only pending witness collector.

    The caller commits only after proving the intended goal on this actor turn
    and completing the training game normally. Incomplete games never publish.
    """

    def __init__(self, capacity=20):
        if type(capacity) is not int or not 0 <= capacity <= 20:
            raise ValueError("Invalid setup witness capacity")
        self.capacity = capacity
        self.capture_errors = 0
        self._items = []
        self._keys = set()
        self._cells = Counter()
        self._abilities = Counter()

    def capture(
        self,
        game,
        intended_action,
        ability,
        target_track_index,
        pending=None,
        *,
        restrict_fresh_opening=False,
    ):
        if pending is not None and pending.game.turn_number == game.turn_number:
            return pending
        if len(self._items) >= self.capacity or not self.capacity:
            return None
        try:
            if (
                game.game_end
                or game.turn_phase is not TurnPhase.ACTIONS
                or game.active_player != game.current_player_index
                or ability not in _TRACK_SLOT
                or type(target_track_index) is not int
                or not 0 <= target_track_index < _TRACK_LIMITS[ability]
                or target_track_index != track_index(game.current_player, ability) + 1
            ):
                return None
            cell = (game.map_num, len(game.players))
            if self._cells[cell] >= math.ceil(self.capacity / 9) or self._abilities[
                ability
            ] >= math.ceil(self.capacity / 5):
                return None
            decoded = DEFAULT_ACTION_CODEC.decode(intended_action)
            if not isinstance(decoded, (IncomeInteraction, PostInteraction)):
                return None
            legal = ai_exchange_loop_indices(
                game,
                ai_swap_office_indices(
                    game, tuple(i for i, allowed in enumerate(game.ai_action_mask()) if allowed)
                ),
            )
            if intended_action not in legal:
                return None
            group = next(
                group for group in unmasked_action_groups(game, legal) if intended_action in group
            )
            key = (*cell, ability, tuple(group))
            if key in self._keys:
                return None
            model = getattr(game, "ai_model", None)
            snapshot = deepcopy(game, {id(model): None} if model is not None else None)
            if hasattr(snapshot, "set_interactive_errors"):
                snapshot.set_interactive_errors(False)
            return SetupWitness(
                snapshot,
                intended_action,
                ability,
                target_track_index,
                restrict_fresh_opening,
                key,
            )
        except Exception:
            self.capture_errors += 1
            return None

    def add_completed_game(self, pending):
        if pending is None or len(self._items) >= self.capacity:
            return
        cell = (pending.game.map_num, len(pending.game.players))
        if (
            pending.key in self._keys
            or self._cells[cell] >= math.ceil(self.capacity / 9)
            or self._abilities[pending.ability] >= math.ceil(self.capacity / 5)
        ):
            return
        self._items.append(pending)
        self._keys.add(pending.key)
        self._cells[cell] += 1
        self._abilities[pending.ability] += 1

    def drain(self):
        # Interleave map/player cells; within each cell rotate its ability
        # examples in collection order. No extra generation or board analysis.
        cells = defaultdict(deque)
        for witness in self._items:
            cells[(witness.game.map_num, len(witness.game.players))].append(witness)
        result = []
        while cells:
            for cell in tuple(cells):
                result.append(cells[cell].popleft())
                if not cells[cell]:
                    del cells[cell]
        self._items.clear()
        self._keys.clear()
        self._cells.clear()
        self._abilities.clear()
        return tuple(result)


# TurnOutcome uses duplicate-safe indexes for Actions/Keys, but the actual
# ability values for Bank/Book. Do not compare these as interchangeable units.
_TRACK_SLOT = {"Actions": 0, "Bank": 1, "Book": 2, "Privilege": 3, "Keys": 4}
_TRACK_LIMITS = {
    "Actions": len(ACTIONS_MAX_VALUES),
    "Bank": len(BANK_MAX_VALUES),
    "Book": len(BOOK_OF_KNOWLEDGE_MAX_VALUES),
    "Privilege": len(PRIVILEGE_COLORS),
    "Keys": len(CITY_KEYS_MAX_VALUES),
}


def _target_level(ability, index):
    if ability == "Bank":
        return BANK_MAX_VALUES[index]
    if ability == "Book":
        return BOOK_OF_KNOWLEDGE_MAX_VALUES[index]
    return index


def _confirmed_setup(first_better, first_baseline, better, baseline, ability, target):
    """Certify one pair without discarding a viable rival or an investment cost."""
    slot = _TRACK_SLOT[ability]
    value = _target_level(ability, target)
    if (
        better.upgrades[slot] < value
        or baseline.upgrades[slot] >= value
        or not search._clear_improvement(better, baseline)
    ):
        return False

    # An achieved sole victory is better than any nonwinning prediction. The
    # caller still requires the target upgrade to have been actually obtained.
    if better.won:
        return not baseline.won
    if first_better.terminal or first_baseline.terminal:
        return False
    if not search._preserves_resources(first_better, first_baseline):
        return False
    if first_better.score < first_baseline.score or first_better.margin < first_baseline.margin:
        # Use exactly SAVE's already-established investment exception, not a
        # new subjective score or a reward assigned to the intended setup.
        return search._strategic_tradeoff(
            first_better, first_baseline
        ) and search._tradeoff_paid_off(better, baseline)
    return True


def find_setup_preference(
    witness,
    model,
    *,
    seed,
    max_seconds=5.0,
    max_interactions=100,
    confirmation_pairs=3,
    full_income_square_green_city=False,
):
    """Teach only a repeatedly verified legal first setup vs the actual Q rival."""
    if model.training:
        raise ValueError("Setup search requires the model in eval mode")
    if max_seconds <= 0 or max_interactions < 1 or confirmation_pairs < 1:
        raise ValueError("Invalid setup search bounds")
    deadline = perf_counter() + max_seconds
    game = witness.game
    if (
        game.game_end
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
        or witness.ability not in _TRACK_SLOT
        or type(witness.target_track_index) is not int
        or not 0 <= witness.target_track_index < _TRACK_LIMITS[witness.ability]
        or witness.target_track_index != track_index(game.current_player, witness.ability) + 1
    ):
        return search.LessonResult("setup_unsupported")
    try:
        decoded = DEFAULT_ACTION_CODEC.decode(witness.intended_action)
        marker_knowledge = _validate_snapshot(game)
    except (TypeError, ValueError):
        return search.LessonResult("setup_unsupported")
    if not isinstance(decoded, (IncomeInteraction, PostInteraction)):
        return search.LessonResult("setup_unsupported")
    encoder = ObservationEncoder()
    adapter = _HansaBatchAdapter(torch, model, encoder, DEFAULT_ACTION_CODEC, TurnPhase.ACTIONS, 2)
    opening = {"restrict_fresh_opening": True} if witness.restrict_fresh_opening else {}
    state = search._policy_state(
        game, adapter.decision(game), full_income_square_green_city, **opening
    )
    if state is None or witness.intended_action not in state.legal:
        return search.LessonResult("setup_unsupported")
    if perf_counter() >= deadline:
        return search.LessonResult("setup_incomplete")
    observation = encoder.get_game_state(game, game.active_player).detach().cpu()
    values = adapter.evaluate([(game, state)])[0]
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Nonfinite setup policy estimate")
    ranked = search._ranked_groups(game, state, values)
    intended = next((group for group in ranked if witness.intended_action in group), None)
    if intended is None:
        return search.LessonResult("setup_unsupported")
    if len(ranked) < 2 or intended == ranked[0]:
        return search.LessonResult("setup_already_best")
    rival = ranked[0]
    actions = [search._first_action(rival, values), search._first_action(intended, values)]
    rng = random.Random(seed)
    interactions = comparisons = 0
    for confirmation in range(confirmation_pairs):
        if perf_counter() >= deadline:
            return search.LessonResult(
                "setup_incomplete", interactions=interactions, comparisons=comparisons
            )
        first = [None, None]
        outcomes, used = search._rollouts(
            game,
            adapter,
            marker_knowledge,
            actions,
            rng.getrandbits(64),
            deadline,
            max_interactions,
            greedy=confirmation == 0,
            full_income_square_green_city=full_income_square_green_city,
            next_turn=True,
            first_turn_outcomes=first,
            **opening,
        )
        interactions += used
        if any(o is None for o in (*outcomes, *first)):
            return search.LessonResult(
                "setup_incomplete", interactions=interactions, comparisons=comparisons
            )
        comparisons += 1
        if not _confirmed_setup(
            first[1],
            first[0],
            outcomes[1],
            outcomes[0],
            witness.ability,
            witness.target_track_index,
        ):
            return search.LessonResult(
                "setup_unconfirmed", interactions=interactions, comparisons=comparisons
            )
    return search.LessonResult(
        "accepted",
        search.Preference(observation, intended, rival),
        interactions,
        comparisons,
        "verified_setup",
    )
