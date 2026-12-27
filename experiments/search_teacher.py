"""Opt-in, bounded SAVE-inspired same-turn lessons for the existing Q head.

Not full AlphaZero/SAVE training. No rules or reward changes. Search outcomes
are conservative preferences, never fabricated Q-return targets.
"""

from dataclasses import dataclass
import math
import random
from time import perf_counter

import torch

from ai.observation_encoder import ObservationEncoder
from experiments.save_search import _clone, _HansaBatchAdapter, _validate_snapshot
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import ai_swap_office_indices, unmasked_action_groups
from game.structured_actions import RouteInteraction
from game.turn_state import TurnPhase
from map_data.constants import PRIVILEGE_COLORS
from training.balanced_curriculum import MATURITY_PROFILES
from training.balanced_state_generator import (
    BalancedGenerationRequest,
    EndingCondition,
    generate_balanced_state,
)
from training.targeted_state_generator import StateGenerationError


@dataclass(frozen=True)
class TurnOutcome:
    score: int
    margin: int
    upgrades: tuple[int, ...]
    terminal: bool
    won: bool


@dataclass(frozen=True)
class Preference:
    observation: torch.Tensor
    better: tuple[int, ...]
    baseline: tuple[int, ...]


@dataclass(frozen=True)
class LessonResult:
    status: str
    preference: Preference | None = None
    interactions: int = 0
    comparisons: int = 0


def _outcome(board, root):
    scores = (
        tuple(player.final_score for player in board.players)
        if board.game_end
        else board.projected_scores()
    )
    p = board.players[root]
    return TurnOutcome(
        scores[root],
        scores[root] - max(score for seat, score in enumerate(scores) if seat != root),
        (p.actions_index, p.bank, p.book, PRIVILEGE_COLORS.index(p.privilege), p.keys_index),
        board.game_end,
        board.game_end and p in board.end_the_game(),
    )


def _clear_improvement(better, baseline):
    # A certified win is preferred to a non-win. Never teach a loss or prefer
    # a projected lead to an already-achieved victory.
    if baseline.won:
        return False
    if better.terminal:
        return better.won
    if baseline.terminal:
        return False
    # Deliberately NOT a general position evaluator. Accept a clear
    # scoring gain or a realized permanent upgrade with no regression in
    # projected score, margin or other upgrade tracks.
    no_worse_upgrade = all(a >= b for a, b in zip(better.upgrades, baseline.upgrades, strict=True))
    no_worse_score = better.score >= baseline.score and better.margin >= baseline.margin
    strict_score = better.score > baseline.score and better.margin > baseline.margin
    strict_upgrade = better.upgrades != baseline.upgrades
    return no_worse_upgrade and no_worse_score and (strict_score or strict_upgrade)


def _ranked_groups(board, decision, values):
    groups = unmasked_action_groups(board, ai_swap_office_indices(board, decision.legal))
    return sorted(groups, key=lambda g: -sum(values[a] for a in g) / len(g))


def _first_action(group):
    # Same semantic group treatment in both paired alternatives.
    return group[0]


def _rollouts(game, adapter, marker_knowledge, actions, seed, deadline, max_interactions):
    """Paired independent worlds, batching simultaneous inference requests.

    Every branch begins with the same public-consistent sampled marker world.
    Later action choices use the policy of the actual active player, including
    displaced player and favour/tribute responses. No root-control shortcut.
    """
    root = game.active_player
    starting_turn = game.turn_number
    jobs = [
        [_clone(game, random.Random(seed), marker_knowledge), random.Random(seed), a, 0]
        for a in actions
    ]
    outcomes = [None] * len(jobs)
    interactions = 0
    pending = list(range(len(jobs)))
    while pending:
        requests, next_pending = [], []
        for index in pending:
            board, rng, action, count = jobs[index]
            if perf_counter() >= deadline or count >= max_interactions:
                continue
            state = adapter.decision(board)
            if not state.legal or action not in state.legal:
                continue
            adapter.apply(board, action, state)
            jobs[index][3] += 1
            interactions += 1
            if board.game_end or board.turn_number > starting_turn:
                outcomes[index] = _outcome(board, root)
                continue
            state = adapter.decision(board)
            if not state.legal:
                continue
            next_pending.append(index)
            requests.append((board, state))
        if not requests or perf_counter() >= deadline:
            break
        estimates = adapter.evaluate(requests)
        for index, (board, state), values in zip(next_pending, requests, estimates, strict=True):
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError("Nonfinite policy estimate")
            # Equal continuation policy for each branch. Root and responders
            # independently choose among their top two semantic groups.
            ranked = _ranked_groups(board, state, values)[:2]
            rng = jobs[index][1]
            group = rng.choices(ranked, weights=(1.0, 1.0 / math.sqrt(2))[: len(ranked)])[0]
            jobs[index][2] = _first_action(group)
        pending = next_pending
    return outcomes, interactions


def find_preference(
    game, model, *, seed, candidates=4, confirmation_pairs=3, max_seconds=5.0, max_interactions=100
):
    """Return a preference only when all fresh paired confirmations agree."""
    if model.training:
        raise ValueError("Search requires the model in eval mode")
    if candidates < 2 or confirmation_pairs < 1 or max_seconds <= 0 or max_interactions < 1:
        raise ValueError("Invalid search bounds")
    if (
        game.game_end
        or game.turn_phase != TurnPhase.ACTIONS
        or game.active_player != game.current_player_index
    ):
        return LessonResult("unsupported_phase")
    try:
        marker_knowledge = _validate_snapshot(game)
    except ValueError:
        return LessonResult("unsupported_hidden_information")
    deadline = perf_counter() + max_seconds
    encoder = ObservationEncoder()
    adapter = _HansaBatchAdapter(
        torch, model, encoder, DEFAULT_ACTION_CODEC, TurnPhase.ACTIONS, candidates
    )
    state = adapter.decision(game)
    if not state.legal:
        return LessonResult("no_choice")
    observation = encoder.get_game_state(game, game.active_player).detach().cpu()
    values = adapter.evaluate([(game, state)])[0]
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite policy estimate")
    ranked = _ranked_groups(game, state, values)
    if len(ranked) < 2:
        return LessonResult("no_choice")
    rng = random.Random(seed)
    # Include strongest current choice; sample remaining semantic choices
    # without replacement, with *every* choice eligible.
    selected = [ranked[0]]
    remaining = list(enumerate(ranked[1:], start=2))
    # One direct claim alternative deserves a comparison when available.
    # Other slots still explore all remaining choices, rather than masking
    # strategically distinct routes or action families.
    claim = next(
        (
            entry
            for entry in remaining
            if isinstance(DEFAULT_ACTION_CODEC.decode(entry[1][0]), RouteInteraction)
        ),
        None,
    )
    if claim is not None:
        selected.append(claim[1])
        remaining.remove(claim)
    while remaining and len(selected) < candidates:
        choice = rng.choices(remaining, weights=[1 / math.sqrt(i) for i, _ in remaining])[0]
        selected.append(choice[1])
        remaining.remove(choice)
    actions = [_first_action(group) for group in selected]
    results, interactions = _rollouts(
        game, adapter, marker_knowledge, actions, rng.getrandbits(64), deadline, max_interactions
    )
    baseline = results[0]
    if baseline is None:
        return LessonResult("incomplete_discovery", interactions=interactions)
    improved = [
        i
        for i, outcome in enumerate(results[1:], 1)
        if outcome is not None and _clear_improvement(outcome, baseline)
    ]
    if not improved:
        status = "incomplete_discovery" if any(r is None for r in results) else "no_improvement"
        return LessonResult(status, interactions=interactions)
    best = max(improved, key=lambda i: (results[i].won, results[i].margin, results[i].score))
    comparisons = 0
    for _ in range(confirmation_pairs):
        results, used = _rollouts(
            game,
            adapter,
            marker_knowledge,
            [actions[0], actions[best]],
            rng.getrandbits(64),
            deadline,
            max_interactions,
        )
        interactions += used
        if any(r is None for r in results):
            return LessonResult(
                "incomplete_confirmation", interactions=interactions, comparisons=comparisons
            )
        comparisons += 1
        if not _clear_improvement(results[1], results[0]):
            return LessonResult("unconfirmed", interactions=interactions, comparisons=comparisons)
    return LessonResult(
        "accepted", Preference(observation, selected[best], selected[0]), interactions, comparisons
    )


def optimize_preferences(trainer, preferences, *, margin=1.0):
    """One Q-only update; group averages prevent post alias inflation."""
    preferences = tuple(preferences)
    if not preferences:
        return 0.0
    previous_mode = trainer.model.training
    trainer.model.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    total = 0.0
    try:
        for start in range(0, len(preferences), trainer.config.decision_batch_size):
            chunk = preferences[start : start + trainer.config.decision_batch_size]
            observations = torch.stack([p.observation for p in chunk]).float()
            values = trainer.model.forward_q(observations)
            losses = []
            for row, preference in zip(values, chunk, strict=True):
                difference = (
                    row[list(preference.baseline)].mean() - row[list(preference.better)].mean()
                )
                # Preference loss, not a made-up return equal to VP or reward.
                losses.append(torch.relu(difference + margin))
            contribution = torch.stack(losses).sum() / len(preferences)
            if not bool(torch.isfinite(contribution).item()):
                raise ValueError("Nonfinite search preference loss")
            contribution.backward()
            total += float(contribution.detach().item())
        if total > 0:
            trainer._clip_q_gradients()
            trainer.optimizer.step()
        return total
    finally:
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.model.train(previous_mode)


def preference_margins(model, preferences):
    """Measure whether learned comparisons actually rose in Q rank margin."""
    margins = []
    with torch.inference_mode():
        for start in range(0, len(preferences), 16):
            chunk = preferences[start : start + 16]
            values = model.forward_q(torch.stack([p.observation for p in chunk]).float())
            margins.extend(
                float((row[list(p.better)].mean() - row[list(p.baseline)].mean()).item())
                for row, p in zip(values, chunk, strict=True)
            )
    return margins


def generated_position(index, seed):
    """Independent standard-marker game states across all nine map/player cells."""
    cell = index % 9
    profile = MATURITY_PROFILES[1 + (index // 9) % 4]
    return generate_balanced_state(
        BalancedGenerationRequest(
            seed=seed,
            map_num=1 + cell // 3,
            player_count=3 + cell % 3,
            ending_condition=EndingCondition.NEAR_SCORE,
            score_range=profile.score_range,
            development_range=profile.development_range,
            bonus_markers_remaining=profile.bonus_markers_remaining,
            completed_cities_below_limit=profile.completed_cities_below_limit,
            starting_position=profile.starting_position,
            round_range=profile.round_range,
            prepare_ending_condition=profile.name == "end",
        ),
        max_attempts=50,
    ).game


def teach_batch(runner, positions):
    """Gather a bounded independent lesson set, then apply a single update."""
    from collections import Counter

    started = perf_counter()
    statuses = Counter()
    preferences = []
    interactions = comparisons = 0
    model = runner.trainer.model
    mode = model.training
    model.eval()
    try:
        for index in range(positions):
            # Independent from training/game/holdout seed schedules and policy RNG.
            seed = (runner.config.seed + 1) * 1_000_000_007 + runner.batch_number * 100_003 + index
            try:
                board = generated_position(index, seed)
            except StateGenerationError:
                statuses["generation_failed"] += 1
                continue
            result = find_preference(board, model, seed=seed)
            statuses[result.status] += 1
            interactions += result.interactions
            comparisons += result.comparisons
            if result.preference is not None:
                preferences.append(result.preference)
        before_margins = preference_margins(model, preferences)
        loss = optimize_preferences(runner.trainer, preferences)
        after_margins = preference_margins(model, preferences)
        lifted = sum(a > b for a, b in zip(after_margins, before_margins, strict=True))
    finally:
        model.train(mode)
    elapsed = perf_counter() - started
    runner._report(
        f"Experimental same-turn search: {len(preferences)}/{positions} accepted; "
        f"{dict(sorted(statuses.items()))}; {interactions} interactions; "
        f"{comparisons} completed confirmation pairs; preference loss {loss:.3f}; "
        f"Q comparison margin improved {lifted}/{len(preferences)}; "
        f"{elapsed:.1f}s"
    )
    return {
        "batch_number": runner.batch_number,
        "positions": positions,
        "statuses": dict(sorted(statuses.items())),
        "accepted": len(preferences),
        "interactions": interactions,
        "confirmation_pairs": comparisons,
        "preference_loss": loss,
        "q_margin_improved": lifted,
        "seconds": elapsed,
    }
