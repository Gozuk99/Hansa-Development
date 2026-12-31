"""Opt-in, read-only SAVE-inspired root search (not original SAVE training).

Pass a board and callbacks; no model loading, training or policy changes.
The evaluator receives (board, active seat, all legal indices), returning one
finite Q estimate per legal index. The terminal, leaf and immediate reward
callbacks must use the same return units as Q estimates. No implicit scoring
or interpretation of NN outputs as win probabilities is performed.

Example:
    result = search(board, evaluate, terminal_value=terminal_value,
                    leaf_value=leaf_value, simulations=16, max_seconds=2)
    # result.candidates retains estimates and real visit counts for every root choice (exact duplicate pickup clicks share one representative).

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

from game.action_groups import (
    ExactPickupAliases,
    ai_exchange_loop_indices,
    ai_income_favour_indices,
    ai_replacement_reservation_indices,
    group_q_score,
    representative_action,
)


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


def _checked_scores(estimates, legal):
    if set(estimates) != set(legal):
        raise ValueError("Evaluator must provide exactly every legal action")
    return {action: _finite(estimates[action]) for action in legal}


@dataclass(frozen=True)
class _Decision:
    legal: tuple[int, ...]
    mask: object = None
    structured: object = None


@dataclass(frozen=True)
class _MarkerKnowledge:
    """Known used-marker sequences and the remaining unallocated multiset."""

    unallocated: tuple[str, ...]
    known_opponents: tuple[tuple[int, tuple[str, ...]], ...]
    unknown_opponents: tuple[tuple[int, int], ...]


def _validate_snapshot(game, observed_used_markers=None):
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
    # The actual draw order is private. Used-marker types observed during play
    # may be provided as complete, chronological sequences by zero-based seat.
    # Without such a history, sample the unknown used slots together with the
    # unseen draw pile instead of reading opponent types from the saved board.
    if getattr(game, "pending_bonus_markers", ()):
        raise ValueError("SAVE prototype does not support pending private marker draws")
    from map_data.constants import STARTING_BONUS_MARKER_TYPES

    root = game.active_player
    history = {} if observed_used_markers is None else dict(observed_used_markers)
    if any(type(seat) is not int or not 0 <= seat < len(game.players) for seat in history):
        raise ValueError("Observed used-marker history contains an invalid seat")
    root_used = tuple(marker.type for marker in game.players[root].used_bonus_markers)
    if root in history and tuple(history[root]) != root_used:
        raise ValueError("Observed root used-marker history is inconsistent")

    remaining = Counter(board.STANDARD_BONUS_MARKER_SUPPLY)
    remaining.update(STARTING_BONUS_MARKER_TYPES)
    visible = [marker.type for player in game.players for marker in player.bonus_markers]
    visible.extend(root_used)
    visible.extend(route.bonus_marker.type for route in board.routes if route.bonus_marker)

    known, unknown = [], []
    for seat, player in enumerate(game.players):
        if seat == root:
            continue
        count = len(player.used_bonus_markers)
        if seat in history:
            types = tuple(history[seat])
            if len(types) != count:
                raise ValueError("Observed opponent used-marker history has the wrong count")
            known.append((seat, types))
            visible.extend(types)
        elif count:
            unknown.append((seat, count))

    remaining.subtract(visible)
    unallocated = tuple(sorted(remaining.elements()))
    unknown_count = sum(count for _, count in unknown)
    if (
        any(count < 0 for count in remaining.values())
        or len(unallocated) != len(board.bonus_marker_pool) + unknown_count
        # When all used types are known, retain the existing consistency check
        # for raw games with a custom supply. Never derive values from it.
        or (not unknown and Counter(unallocated) != Counter(board.bonus_marker_pool))
    ):
        raise ValueError("SAVE prototype could not reconstruct standard public marker inventory")
    return _MarkerKnowledge(unallocated, tuple(known), tuple(unknown))


def _clone(game, rng, marker_knowledge):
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
    if marker_knowledge is not None:
        from map_data.map_attributes import BonusMarker

        pool = list(marker_knowledge.unallocated)
        rng.shuffle(pool)
        # Rewrite all opponent used markers whose types were supplied or
        # sampled. The original hidden types never reach the evaluator.
        for seat, types in marker_knowledge.known_opponents:
            player = branch.players[seat]
            player.used_bonus_markers[:] = [BonusMarker(kind, player) for kind in types]
        for seat, count in marker_knowledge.unknown_opponents:
            player = branch.players[seat]
            types = pool[-count:]
            del pool[-count:]
            player.used_bonus_markers[:] = [BonusMarker(kind, player) for kind in types]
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
        key=lambda group: group_q_score(scores, group),
        reverse=True,
    )
    # Include all alternatives, independent of scale and sign of raw Q.
    group = rng.choices(ordered, weights=[1 / math.sqrt(i + 1) for i in range(len(ordered))])[0]
    return (
        representative_action(group, scores)
        if isinstance(group, ExactPickupAliases)
        else rng.choice(group)
    )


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
    observed_used_markers=None,
    _adapter=None,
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
    observed_used_markers optionally gives complete chronological public used-
    marker sequences by zero-based player seat. Omitted opponent histories
    are sampled jointly with the unknown draw pile; no saved private types
    are used to make rollout choices.
    """
    if game.game_end:
        raise ValueError("Cannot search a finished game")
    marker_knowledge = _validate_snapshot(game, observed_used_markers)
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

    def decision(board, *, allow_replacement_deadlock=False):
        if _adapter is None:
            return _Decision(_legal(board, allow_replacement_deadlock=allow_replacement_deadlock))
        result = _adapter.decision(board)
        if not result.legal and not (
            allow_replacement_deadlock and _phase(board) == "replace_bonus_markers"
        ):
            raise ValueError("Nonterminal board has no legal actions")
        return result

    def evaluate_requests(requests):
        if _adapter is None:
            return [
                _checked_scores(evaluate(board, board.active_player, state.legal), state.legal)
                for board, state in requests
            ]
        rows = _adapter.evaluate(requests)
        return [
            _checked_scores(row, state.legal)
            for row, (_, state) in zip(rows, requests, strict=True)
        ]

    initial = _clone(game, rng, marker_knowledge)
    initial_state = decision(initial)
    legal = initial_state.legal
    priors = evaluate_requests([(initial, initial_state)])[0]
    root_groups = (
        tuple(action_groups(initial, legal))
        if action_groups is not None
        else tuple((candidate,) for candidate in legal)
    )
    if any(not group for group in root_groups) or sorted(
        candidate for group in root_groups for candidate in group
    ) != sorted(legal):
        raise ValueError("Semantic groups must partition all legal actions")
    # Exact duplicate click labels must not receive independent rollout visits
    # or UCB tickets. Preserve all other native groups and the engine mask.
    root_groups = tuple(
        (representative_action(group, priors),) if isinstance(group, ExactPickupAliases) else group
        for group in root_groups
    )
    representatives = {action for group in root_groups for action in group}
    legal = tuple(action for action in legal if action in representatives)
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

    def select_root_action():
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
        return action

    def rollout(action, branch, rollout_rng):
        """Advance one independent clone until it needs another NN evaluation."""
        nonlocal nodes
        reward = 0.0
        next_action = action
        state = None
        while True:
            reason = interrupted()
            if reason:
                return reason, None
            # Preserve the callback's complete pre-action board contract; this
            # optional reward path still pays for a full copy per interaction.
            before = deepcopy(branch) if transition_reward is not None else None
            reward_elapsed = max(0, (branch.turn_number - start_turn) // len(game.players))
            if _adapter is None:
                branch.apply_ai_action(next_action)
            else:
                # The first action must be validated on this particular clone;
                # later actions reuse the authoritative, still-current mask.
                _adapter.apply(branch, next_action, state or decision(branch))
            nodes += 1
            elapsed = max(0, (branch.turn_number - start_turn) // len(game.players))
            if transition_reward is not None:
                reward += gamma**reward_elapsed * _finite(transition_reward(before, branch, root))

            if branch.game_end:
                value = _finite(terminal_value(branch, root))
                return "complete", _finite(reward + gamma**elapsed * value)
            if branch.turn_number >= start_turn + max_turns:
                if leaf_value is not None:
                    value = _finite(leaf_value(branch, root))
                elif branch.active_player == root:
                    # This final value may complete a rollout exactly at its
                    # interaction limit; it does not execute another action.
                    scores = yield branch, decision(branch), True
                    value = max(scores.values())
                else:
                    raise ValueError("Non-root horizon requires a root-perspective leaf_value")
                return "complete", _finite(reward + gamma**elapsed * value)
            reason = interrupted()
            if reason:
                return reason, None
            state = decision(branch, allow_replacement_deadlock=True)
            if not state.legal:
                return "deadlock", None
            groups = action_groups(branch, state.legal) if action_groups is not None else None
            scores = yield branch, state, False
            next_action = _sample_action(scores, rollout_rng, groups)

    launched = 0
    batch_size = _adapter.batch_size if _adapter is not None else 1
    while launched < simulations:
        reason = interrupted()
        if reason:
            stop_reason = reason
            break
        wave = []
        for _ in range(min(batch_size, simulations - launched, max_nodes - nodes)):
            if interrupted():
                break
            # Parallel exploration only when root alternatives have not yet
            # been attempted. Once covered, UCB remains sequential so that
            # each choice can use every completed predecessor's estimate.
            if wave and all(attempts.values()):
                break
            action = select_root_action()
            attempts[action] += 1
            launched += 1
            # Generic callbacks retain the original sequential RNG stream.
            # In the Hansa adapter, give every rollout its own stream so that
            # identical seeded decisions need not depend on batch width.
            rollout_rng = random.Random(rng.getrandbits(64)) if _adapter is not None else rng
            branch = _clone(game, rollout_rng, marker_knowledge)
            wave.append((action, rollout(action, branch, rollout_rng), None))
        while wave:
            waiting = []
            for action, steps, values in wave:
                try:
                    board, state, final = steps.send(values)
                except StopIteration as done:
                    status, sample = done.value
                    if status == "complete":
                        totals[action] = _finite(totals[action] + sample)
                        visits[action] += 1
                        completed += 1
                    elif status == "deadlock":
                        failed += 1
                    else:
                        incomplete += 1
                        stop_reason = status
                else:
                    waiting.append((action, steps, board, state, final))
            if not waiting:
                break
            wave = []
            requests = []
            for action, steps, board, state, final in waiting:
                reason = interrupted()
                if reason and not final:
                    # Started but unfinished clones count as incomplete, even
                    # if another clone exhausted the shared budget.
                    steps.close()
                    incomplete += 1
                    stop_reason = reason
                else:
                    wave.append((action, steps))
                    requests.append((board, state))
            if requests:
                wave = [
                    (action, steps, values)
                    for (action, steps), values in zip(
                        wave, evaluate_requests(requests), strict=True
                    )
                ]
            if stop_reason != "simulations" and not wave:
                break
        if stop_reason != "simulations":
            break

    return SearchResult(
        root,
        tuple(
            ActionEstimate(
                action,
                priors[action],
                estimate(action),
                visits[action],
                attempts[action],
            )
            for action in legal
        ),
        completed,
        nodes,
        stop_reason,
        failed,
        incomplete,
    )


class _HansaBatchAdapter:
    def __init__(self, torch, model, encoder, codec, actions_phase, batch_size):
        self.torch = torch
        self.model = model
        self.encoder = encoder
        self.codec = codec
        self.actions_phase = actions_phase
        self.batch_size = batch_size

    def decision(self, board):
        structured = board.get_legal_actions()
        mask = self.codec.create_mask(structured)
        legal = tuple(index for index, enabled in enumerate(mask) if enabled)
        # Only candidate choices are filtered. Encoding and prevalidated
        # replay retain the real engine legality and structured observations.
        legal = ai_income_favour_indices(board, legal)
        legal = ai_replacement_reservation_indices(board, ai_exchange_loop_indices(board, legal))
        return _Decision(legal, mask, structured)

    @staticmethod
    def apply(board, action, state):
        board._apply_prevalidated_ai_action(action, state.mask)

    def evaluate(self, requests):
        torch = self.torch
        features = []
        for board, state in requests:
            actor = board.active_player
            # Match get_game_state's observer/phase semantics exactly without
            # running the same move-generation rules a second time.
            self.encoder._validate_observer(board, actor)
            structured = state.structured if board.turn_phase is self.actions_phase else ()
            features.append(self.encoder._encode(board, actor, structured).float())
        with torch.inference_mode():
            batch = features[0].unsqueeze(0) if len(features) == 1 else torch.stack(features)
            values = self.model.forward_q(batch).detach().cpu().tolist()
        return [
            {index: row[index] for index in state.legal}
            for row, (_, state) in zip(values, requests, strict=True)
        ]


def search_hansa(
    game,
    model,
    *,
    terminal_value,
    leaf_value=None,
    transition_reward=None,
    batch_size=16,
    **search_options,
):
    """Use a caller-owned frozen HansaNN and the actual headless engine.

    Batches evaluations across independent clones (not across interacting
    players of one clone), retaining every distinct candidate and the full turn
    horizon. Set batch_size=1 for serial inference with the same per-rollout
    RNG scheme. The generic search() keeps its original sequential behavior.
    Floating-point kernels and finite wall-clock budgets can change results
    between batch sizes. UCB revisits remain serial after initial coverage.

    Requires an already-eval-mode model. Does not load weights, change model
    mode, call backward(), save labels or write anything. To use the default
    horizon, provide a root-perspective leaf callback in the same units as the
    model's Q values; the search won't substitute projected score or win odds.
    For standard markers, observed_used_markers may supply publicly observed
    histories; unknown used types and the draw pile are sampled jointly.
    Pending draws, private missions and promos still fail closed.
    An optional transition_reward callback still receives full before/after
    boards and incurs a full deep copy per interaction (not optimized here).
    """
    import torch
    from ai.observation_encoder import ObservationEncoder
    from game.action_codec import DEFAULT_ACTION_CODEC
    from game.action_groups import unmasked_action_groups
    from game.turn_state import TurnPhase

    if model.training:
        raise ValueError("Provide a frozen model already in evaluation mode")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    adapter = _HansaBatchAdapter(
        torch,
        model,
        ObservationEncoder(),
        DEFAULT_ACTION_CODEC,
        TurnPhase.ACTIONS,
        batch_size,
    )
    return search(
        game,
        None,
        terminal_value=terminal_value,
        leaf_value=leaf_value,
        transition_reward=transition_reward,
        action_groups=unmasked_action_groups,
        _adapter=adapter,
        **search_options,
    )
