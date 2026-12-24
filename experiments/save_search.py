"""Opt-in, read-only SAVE-inspired root search (not original SAVE training).

Pass a board and callbacks; no model loading, training or policy changes.
The evaluator receives (board, active seat, all legal indices), returning one
finite Q estimate per legal index. The terminal, leaf and immediate reward
callbacks must use the same return units as Q estimates. No implicit scoring
or interpretation of NN outputs as win probabilities is performed.

Example:
    result = search(board, evaluate, terminal_value=terminal_value,
                    leaf_value=leaf_value, simulations=16, max_seconds=2)
    # result.candidates retains estimates and real visit counts for every root action.

Root actions receive one configurable virtual prior visit. Search anchors with
the highest prior, then samples broadly without replacement until each candidate
has a real visit, if the budget permits, and uses UCB thereafter.
Subsequent decisions are sampled from all legal actions using actor-specific Q
ranks. This is a limited root-only planner, not multiplayer MCTS or a SAVE
learner. It does not save search labels or update weights. The default horizon
includes the rest of the current turn, intervening turns, and the next own turn.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
import math
import random
import time


@dataclass(frozen=True)
class ActionEstimate:
    action: int
    prior: float
    estimate: float
    visits: int
    attempts: int = 0


@dataclass(frozen=True)
class SearchResult:
    root_player: int
    candidates: tuple[ActionEstimate, ...]
    completed_simulations: int
    nodes: int
    stop_reason: str
    failed_simulations: int = 0
    incomplete_simulations: int = 0

    @property
    def recommendation(self):
        """Best blended estimate, including untested priors; not proof of superiority."""
        return max(self.candidates, key=lambda candidate: candidate.estimate).action

    @property
    def recommendation_is_explored(self):
        return self.recommendation in self.explored

    @property
    def explored(self):
        return tuple(candidate.action for candidate in self.candidates if candidate.visits)

    @property
    def unexplored(self):
        return tuple(candidate.action for candidate in self.candidates if not candidate.visits)


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("SAVE requires finite evaluator values and rewards")
    return value


def _phase(game):
    phase = getattr(game, "turn_phase", None)
    return getattr(phase, "value", phase)


def _legal(game, *, allow_replacement_deadlock=False):
    legal = tuple(index for index, enabled in enumerate(game.ai_action_mask()) if enabled)
    if not legal and not (allow_replacement_deadlock and _phase(game) == "replace_bonus_markers"):
        raise ValueError("Nonterminal board has no legal actions")
    return legal


def _scores(game, evaluate, legal):
    estimates = evaluate(game, game.active_player, legal)
    if set(estimates) != set(legal):
        raise ValueError("Evaluator must provide exactly every legal action")
    return {action: _finite(estimates[action]) for action in legal}


def _validate_snapshot(game):
    configuration = getattr(game, "configuration", None)
    if (
        getattr(game, "use_mission_cards", False)
        or getattr(configuration, "use_promo_markers", False)
        or getattr(configuration, "randomize_starting_bonus_marker_locations", False)
    ):
        raise ValueError("SAVE prototype does not support private missions or nonstandard markers")
    board = getattr(game, "selected_map", None)
    if not hasattr(board, "STANDARD_BONUS_MARKER_SUPPLY"):
        return None
    # The actual draw order and opponent's face-down used markers are private.
    # Only support positions where the remaining marker multiset follows from
    # public inventory plus the root's own known markers; otherwise fail closed.
    if getattr(game, "pending_bonus_markers", ()):
        raise ValueError("SAVE prototype does not support pending private marker draws")
    root = game.active_player
    if any(player.used_bonus_markers for i, player in enumerate(game.players) if i != root):
        raise ValueError("SAVE prototype cannot infer hidden opponent used-marker types")
    from map_data.constants import STARTING_BONUS_MARKER_TYPES

    remaining = Counter(board.STANDARD_BONUS_MARKER_SUPPLY)
    remaining.update(STARTING_BONUS_MARKER_TYPES)
    visible = [marker.type for player in game.players for marker in player.bonus_markers]
    visible.extend(marker.type for marker in game.players[root].used_bonus_markers)
    visible.extend(route.bonus_marker.type for route in board.routes if route.bonus_marker)
    remaining.subtract(visible)
    pool = list(remaining.elements())
    if (
        any(count < 0 for count in remaining.values())
        or len(pool) != len(board.bonus_marker_pool)
        # A raw Game can have a custom supply without configuration metadata.
        # Reject contradictions, but never return or sample these private counts.
        or Counter(pool) != Counter(board.bonus_marker_pool)
    ):
        raise ValueError("SAVE prototype could not reconstruct standard public marker inventory")
    return tuple(sorted(pool))


def _clone(game, rng, public_pool):
    # Exclude the shared model, and never seed branches from the real RNG state.
    model = getattr(game, "ai_model", None)
    branch = deepcopy(game, {id(model): None} if model is not None else None)
    if hasattr(branch, "set_interactive_errors"):
        branch.set_interactive_errors(False)
    if hasattr(branch, "seed"):
        branch.seed = None
    if getattr(branch, "configuration", None) is not None:
        branch.configuration = replace(branch.configuration, seed=None)
    board = getattr(branch, "selected_map", None)
    if hasattr(branch, "rng"):
        branch.rng = random.Random(rng.getrandbits(64))
        if hasattr(board, "rng"):
            board.rng = branch.rng
    if public_pool is not None:
        pool = list(public_pool)
        rng.shuffle(pool)
        board.bonus_marker_pool[:] = pool
    return branch


def _sample_action(scores, rng, groups=None):
    groups = tuple((action,) for action in scores) if groups is None else tuple(groups)
    if sorted(action for group in groups for action in group) != sorted(scores) or any(
        not group for group in groups
    ):
        raise ValueError("Semantic groups must partition all legal actions")
    ordered = sorted(
        groups,
        key=lambda group: sum(scores[action] for action in group) / len(group),
        reverse=True,
    )
    # Include all alternatives, independent of scale and sign of raw Q.
    group = rng.choices(ordered, weights=[1 / math.sqrt(i + 1) for i in range(len(ordered))])[0]
    return rng.choice(group)


def search(
    game,
    evaluate,
    *,
    terminal_value,
    leaf_value=None,
    transition_reward=None,
    action_groups=None,
    simulations=16,
    max_nodes=1024,
    max_seconds=1.0,
    max_turns=None,
    seed=0,
    exploration=1.0,
    prior_weight=1.0,
    gamma=1.0,
):
    """Run bounded search without modifying the input board or any NN.

    Callbacks must be pure and inspect only information visible to the relevant
    player; a callback may use a frozen NN externally. A nonterminal boundary
    not belonging to the root requires an explicit leaf evaluator. An exhausted
    budget discards the unfinished simulation, not its earlier valid siblings.
    Time is checked between calls; arbitrary user callbacks cannot be preempted.
    Nodes counts executed interactions, including incomplete simulations. Known
    nonterminal replacement-marker deadlocks are discarded and counted, never
    represented as rewards. Other exceptions propagate.
    """
    if game.game_end:
        raise ValueError("Cannot search a finished game")
    public_pool = _validate_snapshot(game)
    if (
        type(simulations) is not int
        or simulations < 1
        or type(max_nodes) is not int
        or max_nodes < 1
        or not math.isfinite(max_seconds)
        or max_seconds <= 0
        or not math.isfinite(exploration)
        or exploration < 0
        or not math.isfinite(prior_weight)
        or prior_weight <= 0
        or not math.isfinite(gamma)
        or not 0 < gamma <= 1
    ):
        raise ValueError("Invalid search budget or parameter")
    if max_turns is None:
        max_turns = len(game.players) + 1
    if type(max_turns) is not int or max_turns < 1:
        raise ValueError("max_turns must be a positive integer")
    rng = random.Random(seed)
    deadline = time.monotonic() + max_seconds
    root = game.active_player
    if root != game.current_player_index or _phase(game) not in (None, "actions"):
        raise ValueError("Start search on the root player's own turn")
    start_turn = game.turn_number
    initial = _clone(game, rng, public_pool)
    legal = _legal(initial)
    priors = _scores(initial, evaluate, legal)
    root_groups = (
        tuple(action_groups(initial, legal))
        if action_groups is not None
        else tuple((candidate,) for candidate in legal)
    )
    if any(not group for group in root_groups) or sorted(
        candidate for group in root_groups for candidate in group
    ) != sorted(legal):
        raise ValueError("Semantic groups must partition all legal actions")
    visits = dict.fromkeys(legal, 0)
    attempts = dict.fromkeys(legal, 0)
    totals = dict.fromkeys(legal, 0.0)
    nodes = completed = failed = incomplete = 0
    stop_reason = "simulations"

    def estimate(action):
        # Compute convex combination without overflowing a weighted prior.
        weight = prior_weight + visits[action]
        return priors[action] * (prior_weight / weight) + totals[action] / weight

    def interrupted():
        if nodes >= max_nodes:
            return "nodes"
        if time.monotonic() >= deadline:
            return "time"
        return None

    for _ in range(simulations):
        reason = interrupted()
        if reason:
            stop_reason = reason
            break
        new = [action for action in legal if not attempts[action]]
        if new:
            # Anchor with the best prior, then sample broadly without replacement.
            # Even low-ranked candidates have a nonzero chance at any budget.
            if not sum(attempts.values()):
                action = max(new, key=priors.get)
            else:
                untouched_groups = [
                    group
                    for group in root_groups
                    if all(not attempts[candidate] for candidate in group)
                ]
                # Cover distinct semantic choices before revisiting equivalents.
                eligible = untouched_groups or [
                    tuple(candidate for candidate in group if not attempts[candidate])
                    for group in root_groups
                ]
                eligible = tuple(group for group in eligible if group)
                action = _sample_action(
                    {candidate: priors[candidate] for group in eligible for candidate in group},
                    rng,
                    eligible,
                )
        else:
            # Normalize the exploration bonus to current estimate range.
            values = {candidate: estimate(candidate) for candidate in legal}
            scale = max(1.0, max(values.values()) - min(values.values()))
            action = max(
                legal,
                key=lambda candidate: values[candidate]
                + exploration
                * scale
                * math.sqrt(
                    math.log(sum(attempts.values()) + 1) / (attempts[candidate] + prior_weight)
                ),
            )
        attempts[action] += 1
        branch = _clone(game, rng, public_pool)
        deadlock = False
        reward = 0.0
        next_action = action
        while True:
            reason = interrupted()
            if reason:
                stop_reason = reason
                break
            before = deepcopy(branch) if transition_reward is not None else None
            reward_elapsed = max(0, (branch.turn_number - start_turn) // len(game.players))
            branch.apply_ai_action(next_action)
            nodes += 1
            elapsed = max(0, (branch.turn_number - start_turn) // len(game.players))
            if transition_reward is not None:
                reward += gamma**reward_elapsed * _finite(transition_reward(before, branch, root))

            if branch.game_end:
                value = _finite(terminal_value(branch, root))
                break
            if branch.turn_number >= start_turn + max_turns:
                if leaf_value is not None:
                    value = _finite(leaf_value(branch, root))
                elif branch.active_player == root:
                    value = max(_scores(branch, evaluate, _legal(branch)).values())
                else:
                    raise ValueError("Non-root horizon requires a root-perspective leaf_value")
                break
            reason = interrupted()
            if reason:
                stop_reason = reason
                break
            branch_legal = _legal(branch, allow_replacement_deadlock=True)
            if not branch_legal:
                deadlock = True
                break
            groups = action_groups(branch, branch_legal) if action_groups is not None else None
            next_action = _sample_action(_scores(branch, evaluate, branch_legal), rng, groups)
        if reason:
            incomplete += 1
            break
        if deadlock:
            failed += 1
            continue
        sample = _finite(reward + gamma**elapsed * value)
        totals[action] = _finite(totals[action] + sample)
        visits[action] += 1
        completed += 1

    return SearchResult(
        root,
        tuple(
            ActionEstimate(
                action, priors[action], estimate(action), visits[action], attempts[action]
            )
            for action in legal
        ),
        completed,
        nodes,
        stop_reason,
        failed,
        incomplete,
    )


def search_hansa(
    game, model, *, terminal_value, leaf_value=None, transition_reward=None, **search_options
):
    """Use a caller-owned frozen HansaNN and the actual headless engine.

    Requires an already-eval-mode model. Does not load weights, change model
    mode, call backward(), save labels or write anything. To use the default
    horizon, provide a root-perspective leaf callback in the same units as the
    model's Q values; the search won't substitute projected score or win odds.
    Standard marker inventory is supported only when publicly reconstructible;
    opponent hidden used markers, pending draws, missions and promos fail closed.
    """
    import torch
    from ai.observation_encoder import ObservationEncoder
    from game.action_groups import unmasked_action_groups

    if model.training:
        raise ValueError("Provide a frozen model already in evaluation mode")
    encoder = ObservationEncoder()

    def evaluate(board, actor, legal):
        features = encoder.get_game_state(board, observer_index=actor).float()
        with torch.inference_mode():
            values = model.forward_q(features.unsqueeze(0)).squeeze(0).detach().cpu()
        return {index: float(values[index]) for index in legal}

    return search(
        game,
        evaluate,
        terminal_value=terminal_value,
        leaf_value=leaf_value,
        transition_reward=transition_reward,
        action_groups=unmasked_action_groups,
        **search_options,
    )
