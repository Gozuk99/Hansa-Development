"""Opt-in, bounded SAVE-inspired strategic lessons for the existing Q head.

Not full AlphaZero/SAVE training. No rules or reward changes. Search outcomes
are conservative preferences, never fabricated Q-return targets.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
import math
import random
from time import perf_counter

import torch

from ai.observation_encoder import ObservationEncoder
from experiments.save_search import _clone, _HansaBatchAdapter, _validate_snapshot
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import (
    ai_swap_office_indices,
    group_q_score,
    representative_action,
    move_workflow_exploration_categories,
    post_contexts_by_slot,
    unmasked_action_groups,
)
from game.invariants import validate_game
from game.structured_actions import PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from map_data.constants import PRIVILEGE_COLORS
from training.balanced_curriculum import MATURITY_PROFILES
from training.balanced_state_generator import (
    BalancedGenerationRequest,
    EndingCondition,
    generate_balanced_state,
)
from training.targeted_state_generator import StateGenerationError
from training.self_play import (
    apply_full_income_square_green_city_policy,
    legal_normal_move_pickup_post_slots,
    semantic_group_q_value,
    training_move_scaffold_action_families,
    training_action_mask,
)

BATCH_SECONDS = 180.0
LEARNING_RESERVE_SECONDS = 10.0
POSITION_SECONDS = 5.0
TRADEOFF_FRACTION = 0.1


@dataclass(frozen=True)
class TurnOutcome:
    score: int
    margin: int
    upgrades: tuple[int, ...]
    terminal: bool
    won: bool
    reusable_merchants: int = 0
    unused_markers: tuple[str, ...] = ()
    owned_tiles: tuple[str, ...] = ()
    opponent_vp: tuple[int, ...] = ()
    offices: int = 0
    marker_count: int = 0
    prestige: int = 0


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
    kind: str | None = None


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
        board.game_end and board.end_the_game() == [p],
        p.personal_supply_circles
        + p.general_stock_circles
        + sum(
            post.owner is p and post.owner_piece_shape == "circle"
            for route in board.selected_map.routes
            for post in route.posts
        ),
        tuple(sorted(marker.type for marker in p.bonus_markers)),
        tuple(sorted(p.tiles)),
        tuple(player.score for seat, player in enumerate(board.players) if seat != root),
        sum(
            office.controller is p for city in board.selected_map.cities for office in city.offices
        ),
        len(p.bonus_markers) + len(p.used_bonus_markers),
        (
            board.selected_map.specialprestigepoints.get_special_prestige_points_for_player(p)
            if board.selected_map.specialprestigepoints is not None
            else 0
        ),
    )


def _preserves_resources(better, baseline):
    return (
        better.reusable_merchants >= baseline.reusable_merchants
        and Counter(better.unused_markers) >= Counter(baseline.unused_markers)
        and Counter(better.owned_tiles) >= Counter(baseline.owned_tiles)
        and all(a >= b for a, b in zip(better.upgrades, baseline.upgrades, strict=True))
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
    no_worse_score = better.score >= baseline.score and better.margin >= baseline.margin
    strict_score = better.score > baseline.score and better.margin > baseline.margin
    strict_upgrade = better.upgrades != baseline.upgrades
    # Do not teach a superficially higher score bought by consuming a scarce
    # reusable merchant or an unused BM. Tradeoffs are incomparable here.
    return (
        no_worse_score
        and _preserves_resources(better, baseline)
        and (strict_score or strict_upgrade)
    )


def _strategic_tradeoff(better, baseline):
    """Only investigate a real, realized investment that gave an opponent VP."""
    if better.terminal or baseline.terminal:
        return False
    investment = (
        better.upgrades != baseline.upgrades
        or better.offices > baseline.offices
        or better.marker_count > baseline.marker_count
        or better.prestige > baseline.prestige
    )
    opponent_gain = any(
        a > b for a, b in zip(better.opponent_vp, baseline.opponent_vp, strict=True)
    )
    return (
        investment
        and opponent_gain
        and (better.score < baseline.score or better.margin < baseline.margin)
        and _preserves_resources(better, baseline)
    )


def _tradeoff_paid_off(better, baseline):
    """Require actual projected gain and better margin at the longer horizon."""
    return _clear_improvement(better, baseline) and (
        better.won or (better.score > baseline.score and better.margin > baseline.margin)
    )


def _ranked_groups(board, decision, values):
    groups = unmasked_action_groups(board, ai_swap_office_indices(board, decision.legal))
    return sorted(groups, key=lambda g: -group_q_score(values, g))


def _first_action(group, values):
    # Keep original ordinary-post representative; exact aliases use highest Q.
    return representative_action(group, values)


def _normal_move_capacity(board, state, action_index):
    """Mirror ordinary trainer's effective pickup capacity at Move initiation."""
    if board.turn_phase is not TurnPhase.ACTIONS:
        return 0
    action = DEFAULT_ACTION_CODEC.decode(action_index)
    contexts = post_contexts_by_slot(board)
    if (
        not isinstance(action, PostInteraction)
        or contexts[action.post_slot][2].owner is not board.current_player
    ):
        return 0
    return min(
        board.current_player.book,
        len(legal_normal_move_pickup_post_slots(state.legal, contexts, board.current_player)),
    )


def _scaffold_state(board, state, capacity, placed):
    """Keep the same full-pickup scaffold used by ordinary training."""
    if board.turn_phase is not TurnPhase.MOVE_PIECES or not capacity:
        return state
    categories = move_workflow_exploration_categories(board, state.legal)
    pickups, placements = training_move_scaffold_action_families(
        1,
        len(board.current_player.holding_pieces),
        placed,
        capacity,
        categories,
        evaluation=False,
    )
    return (
        replace(state, legal=tuple(a for group in pickups for a in group))
        if pickups and placements
        else state
    )


def _policy_state(board, state, full_income_square_green_city, *, restrict_fresh_opening=False):
    """Filter only model choices; retain the engine mask and observation."""
    opening = (
        restrict_fresh_opening and board.round_number == 1 and board.turn_phase is TurnPhase.ACTIONS
    )
    if not full_income_square_green_city and not opening:
        return state
    mask = torch.tensor(state.mask, dtype=torch.bool)
    if opening:
        mask = training_action_mask(
            board, disable_move_action=False, base_mask=mask, restrict_fresh_opening=True
        )
    if full_income_square_green_city and apply_full_income_square_green_city_policy(board, mask):
        return None  # normal training declines a merchant-only green office
    return replace(state, legal=tuple(a for a in state.legal if bool(mask[a])))


def _rollouts(
    game,
    adapter,
    marker_knowledge,
    actions,
    seed,
    deadline,
    max_interactions,
    *,
    greedy=False,
    full_income_square_green_city=False,
    next_turn=False,
    first_turn_outcomes=None,
    claimed_routes=None,
    restrict_fresh_opening=False,
):
    """Paired independent worlds, batching simultaneous inference requests.

    Every branch begins with the same public-consistent sampled marker world.
    Later action choices use the policy of the actual active player, including
    displaced player and favour/tribute responses. No root-control shortcut.
    """
    root = game.active_player
    starting_turn = game.turn_number
    final_turn = starting_turn + (len(game.players) + 1 if next_turn else 1)
    jobs = [
        [_clone(game, random.Random(seed), marker_knowledge), random.Random(seed), a, 0, 0, False]
        for a in actions
    ]
    outcomes = [None] * len(jobs)
    interactions = 0
    pending = list(range(len(jobs)))

    def reached_boundary(index, board):
        if board.game_end or board.turn_number > starting_turn:
            if first_turn_outcomes is not None and first_turn_outcomes[index] is None:
                first_turn_outcomes[index] = _outcome(board, root)
        if board.game_end or board.turn_number >= final_turn:
            outcomes[index] = _outcome(board, root)
            return True
        return False

    while pending:
        requests, next_pending = [], []
        for index in pending:
            board, rng, action, count, capacity, placed = jobs[index]
            if perf_counter() >= deadline or count >= max_interactions:
                continue
            state = _policy_state(
                board,
                adapter.decision(board),
                full_income_square_green_city,
                restrict_fresh_opening=restrict_fresh_opening,
            )
            if state is None:
                continue  # no selected action may target a forced decline
            state = _scaffold_state(board, state, capacity, placed)
            if not state.legal or action not in state.legal:
                continue
            if board.turn_phase is TurnPhase.ACTIONS:
                capacity = _normal_move_capacity(board, state, action)
                placed = False
            elif board.turn_phase is TurnPhase.MOVE_PIECES and capacity:
                decoded = DEFAULT_ACTION_CODEC.decode(action)
                if isinstance(decoded, PostInteraction):
                    placed |= post_contexts_by_slot(board)[decoded.post_slot][2].owner is None
            jobs[index][4:] = capacity, placed
            paid_claim = None
            if (
                claimed_routes is not None
                and board.active_player == root
                and board.turn_phase is TurnPhase.ACTIONS
            ):
                decoded = DEFAULT_ACTION_CODEC.decode(action)
                if isinstance(decoded, RouteInteraction) and board.selected_map.routes[
                    decoded.route_slot
                ].is_controlled_by(board.players[root]):
                    paid_claim = decoded.route_slot
            adapter.apply(board, action, state)
            if paid_claim is not None and not board.selected_map.routes[
                paid_claim
            ].is_controlled_by(board.players[root]):
                claimed_routes[index].add(paid_claim)
            jobs[index][3] += 1
            interactions += 1
            if reached_boundary(index, board):
                continue
            state = _policy_state(
                board,
                adapter.decision(board),
                full_income_square_green_city,
                restrict_fresh_opening=restrict_fresh_opening,
            )
            while state is None:
                if perf_counter() >= deadline or jobs[index][3] >= max_interactions:
                    break
                board.decline_green_city_bonus()
                validate_game(board)
                jobs[index][3] += 1
                interactions += 1
                if reached_boundary(index, board):
                    break
                state = _policy_state(
                    board,
                    adapter.decision(board),
                    full_income_square_green_city,
                    restrict_fresh_opening=restrict_fresh_opening,
                )
            if (
                state is None
                or outcomes[index] is not None
                or jobs[index][3] >= max_interactions
                or perf_counter() >= deadline
            ):
                continue
            state = _scaffold_state(board, state, capacity, placed)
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
            if not ranked:
                continue
            group = (
                ranked[0]
                if greedy
                else rng.choices(ranked, weights=(1.0, 1.0 / math.sqrt(2))[: len(ranked)])[0]
            )
            jobs[index][2] = _first_action(group, values)
        pending = next_pending
    return outcomes, interactions


def find_preference(
    game,
    model,
    *,
    seed,
    candidates=4,
    confirmation_pairs=3,
    max_seconds=5.0,
    max_interactions=100,
    full_income_square_green_city=False,
    allow_tradeoff=False,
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
    state = _policy_state(game, adapter.decision(game), full_income_square_green_city)
    if state is None or not state.legal:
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
    actions = [_first_action(group, values) for group in selected]
    results, interactions = _rollouts(
        game,
        adapter,
        marker_knowledge,
        actions,
        rng.getrandbits(64),
        deadline,
        max_interactions,
        full_income_square_green_city=full_income_square_green_city,
    )
    baseline = results[0]
    if baseline is None:
        return LessonResult("incomplete_discovery", interactions=interactions)
    improved = [
        i
        for i, outcome in enumerate(results[1:], 1)
        if outcome is not None and _clear_improvement(outcome, baseline)
    ]
    tradeoff = False
    if not improved:
        eligible = [
            i
            for i, outcome in enumerate(results[1:], 1)
            if allow_tradeoff and outcome is not None and _strategic_tradeoff(outcome, baseline)
        ]
        if not eligible:
            status = "incomplete_discovery" if any(r is None for r in results) else "no_improvement"
            return LessonResult(status, interactions=interactions)
        # Try only one costly candidate. No change to ordinary lesson selection.
        best = max(eligible, key=lambda i: (results[i].margin, results[i].score))
        tradeoff = True
    else:
        best = max(improved, key=lambda i: (results[i].won, results[i].margin, results[i].score))
    comparisons = 0
    for confirmation in range(confirmation_pairs):
        first_turn = [None, None] if tradeoff else None
        results, used = _rollouts(
            game,
            adapter,
            marker_knowledge,
            [actions[0], actions[best]],
            rng.getrandbits(64),
            deadline,
            max_interactions,
            greedy=confirmation == 0,
            full_income_square_green_city=full_income_square_green_city,
            next_turn=tradeoff,
            first_turn_outcomes=first_turn,
        )
        interactions += used
        if any(r is None for r in results):
            return LessonResult(
                "tradeoff_incomplete" if tradeoff else "incomplete_confirmation",
                interactions=interactions,
                comparisons=comparisons,
            )
        comparisons += 1
        if tradeoff:
            confirmed = (
                all(r is not None for r in first_turn)
                and _strategic_tradeoff(first_turn[1], first_turn[0])
                and _tradeoff_paid_off(results[1], results[0])
            )
        else:
            confirmed = _clear_improvement(results[1], results[0])
        if not confirmed:
            return LessonResult(
                "tradeoff_unconfirmed" if tradeoff else "unconfirmed",
                interactions=interactions,
                comparisons=comparisons,
            )
    return LessonResult(
        "accepted",
        Preference(observation, selected[best], selected[0]),
        interactions,
        comparisons,
        "tradeoff" if tradeoff else "same_turn",
    )


def optimize_preferences(trainer, preferences, *, margin=1.0):
    """One Q-only update; each semantic group contributes one shared lesson."""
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
                difference = semantic_group_q_value(
                    row, preference.baseline
                ) - semantic_group_q_value(row, preference.better)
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
                float(
                    (
                        semantic_group_q_value(row, p.better)
                        - semantic_group_q_value(row, p.baseline)
                    ).item()
                )
                for row, p in zip(values, chunk, strict=True)
            )
    return margins


def generated_position(index, seed, *, deadline=None, reserved_origins=()):
    """Independent standard-marker game states across all nine map/player cells."""
    cell = index % 9
    profile = MATURITY_PROFILES[1 + (index // 9) % 4]
    request = BalancedGenerationRequest(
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
    )
    # Single-attempt requests prevent a slow 50-attempt generation from
    # bypassing the batch deadline. Same deterministic attempt sequence.
    for attempt in range(50):
        if deadline is not None and perf_counter() >= deadline:
            break
        attempt_seed = seed + attempt * 1_000_003
        if (request.map_num, request.player_count, attempt_seed) in reserved_origins:
            continue
        try:
            generated = generate_balanced_state(
                replace(request, seed=attempt_seed),
                max_attempts=1,
            )
            if (request.map_num, request.player_count, generated.game.seed) not in reserved_origins:
                return generated.game
        except StateGenerationError:
            continue
    raise StateGenerationError("Search position generation exhausted or timed out")


def teach_batch(
    runner, positions, *, max_seconds=BATCH_SECONDS, final_placement_pool=None, setup_pool=None
):
    """Gather a bounded independent lesson set, then apply a single update."""
    started = perf_counter()
    deadline = started + max_seconds
    gather_deadline = deadline - LEARNING_RESERVE_SECONDS
    statuses = Counter()
    preferences = []
    kinds = Counter()
    final_placements = ()
    if final_placement_pool is not None:
        final_placements = final_placement_pool.drain()[
            : min(40, max(1, positions // 5), positions)
        ]
    placement_slots = {
        index * 5: witness
        for index, witness in enumerate(final_placements)
        if index * 5 < positions
    }
    setup_witnesses = ()
    if setup_pool is not None:
        setup_witnesses = setup_pool.drain()[: min(20, positions // 10)]
    setup_slots = {
        index * 10 + 2: witness
        for index, witness in enumerate(setup_witnesses)
        if index * 10 + 2 < positions
    }
    # Reserved original tradeoff work is selected only among generated slots.
    generated_slots = tuple(
        i for i in range(positions) if i not in placement_slots and i not in setup_slots
    )
    tradeoff_slots = set(
        random.Random(runner.config.seed + runner.batch_number * 100_003).sample(
            generated_slots, min(len(generated_slots), int(positions * TRADEOFF_FRACTION))
        )
    )
    interactions = comparisons = attempted = lifted = 0
    loss = 0.0
    updated = False
    model = runner.trainer.model
    mode = model.training
    python_rng = random.getstate()
    torch_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    model.eval()
    try:
        for index in range(positions):
            if runner.stop_after_evaluation_callback and runner.stop_after_evaluation_callback():
                statuses["cutoff_skipped"] += positions - index
                break
            if perf_counter() >= gather_deadline:
                statuses["budget_skipped"] += positions - index
                break
            # Independent training-only positions; rotate which maturity and
            # map/player cell appears first across batches if budget is exhausted.
            slot = (index + runner.batch_number * 7) % 36
            seed = (runner.config.seed + 1) * 1_000_000_007 + runner.batch_number * 100_003 + index
            attempted += 1
            position_deadline = min(gather_deadline, perf_counter() + POSITION_SECONDS)
            if index in placement_slots:
                from experiments.targeted_search_teacher import find_final_placement_preference

                try:
                    result = find_final_placement_preference(
                        placement_slots[index],
                        model,
                        seed=seed,
                        max_seconds=position_deadline - perf_counter(),
                        full_income_square_green_city=runner.trainer.config.full_income_square_green_city,
                    )
                except Exception as error:
                    statuses["placement_search_failed"] += 1
                    runner._report(f"Final placement search skipped position: {error}")
                    continue
                statuses[result.status] += 1
                interactions += result.interactions
                comparisons += result.comparisons
                if result.status == "accepted" and result.preference is not None:
                    preferences.append(result.preference)
                    kinds[result.kind or "final_placement"] += 1
                continue
            if index in setup_slots:
                from experiments.setup_search_teacher import find_setup_preference

                try:
                    result = find_setup_preference(
                        setup_slots[index],
                        model,
                        seed=seed,
                        max_seconds=position_deadline - perf_counter(),
                        full_income_square_green_city=runner.trainer.config.full_income_square_green_city,
                    )
                except Exception as error:
                    statuses["setup_search_failed"] += 1
                    runner._report(f"Verified setup search skipped position: {error}")
                    continue
                statuses[result.status] += 1
                interactions += result.interactions
                comparisons += result.comparisons
                if result.status == "accepted" and result.preference is not None:
                    preferences.append(result.preference)
                    kinds[result.kind or "verified_setup"] += 1
                continue
            try:
                board = generated_position(
                    slot,
                    seed,
                    deadline=position_deadline,
                    reserved_origins=getattr(runner, "demonstration_holdout_origins", ()),
                )
            except StateGenerationError:
                statuses["generation_failed"] += 1
                continue
            except Exception as error:
                statuses["generation_error"] += 1
                runner._report(f"Search teaching skipped generation: {error}")
                continue
            remaining = position_deadline - perf_counter()
            if remaining <= 0:
                statuses["generation_budget"] += 1
                continue
            try:
                result = find_preference(
                    board,
                    model,
                    seed=seed,
                    max_seconds=remaining,
                    allow_tradeoff=index in tradeoff_slots,
                    full_income_square_green_city=runner.trainer.config.full_income_square_green_city,
                )
            except Exception as error:
                statuses["search_failed"] += 1
                runner._report(f"Search teaching skipped position: {error}")
                continue
            statuses[result.status] += 1
            interactions += result.interactions
            comparisons += result.comparisons
            if result.status == "accepted" and result.preference is not None:
                preferences.append(result.preference)
                kinds[result.kind or "same_turn"] += 1
        cutoff = runner.stop_after_evaluation_callback and runner.stop_after_evaluation_callback()
        if preferences and perf_counter() < deadline and not cutoff:
            # The optimizer might fail or consume its remaining time. Snapshot
            # parameters AND Adam before the single optional step, and restore
            # both if a complete finite outcome cannot be verified.
            old_model = old_optimizer = None
            try:
                old_model = deepcopy(model.state_dict())
                old_optimizer = deepcopy(runner.trainer.optimizer.state_dict())
                before_margins = preference_margins(model, preferences)
                if perf_counter() >= deadline:
                    raise TimeoutError("Search learning budget expired")
                loss = optimize_preferences(runner.trainer, preferences)
                after_margins = preference_margins(model, preferences)
                if not all(math.isfinite(m) for m in before_margins + after_margins):
                    raise ValueError("Nonfinite search preference margin")
                tensors = (
                    *model.state_dict().values(),
                    *(
                        v
                        for state in runner.trainer.optimizer.state.values()
                        for v in state.values()
                        if isinstance(v, torch.Tensor)
                    ),
                )
                if not all(bool(torch.isfinite(t).all().item()) for t in tensors):
                    raise ValueError("Nonfinite search model or optimizer tensor")
                if perf_counter() >= deadline:
                    raise TimeoutError("Search learning budget expired")
                lifted = sum(a > b for a, b in zip(after_margins, before_margins, strict=True))
                if loss > 0 and (
                    not lifted
                    or any(a < b - 1e-4 for a, b in zip(after_margins, before_margins, strict=True))
                ):
                    raise ValueError(
                        "Search preference update did not preserve every confirmed comparison"
                    )
                updated = loss > 0
            except Exception as error:
                if old_model is not None and old_optimizer is not None:
                    model.load_state_dict(old_model)
                    runner.trainer.optimizer.load_state_dict(old_optimizer)
                    runner.trainer.optimizer.zero_grad(set_to_none=True)
                loss = 0.0
                lifted = 0
                statuses["update_rolled_back"] += 1
                runner._report(f"Search teaching update discarded: {error}")
        elif preferences:
            runner._report(
                "Search preferences not applied: batch budget or scheduled cutoff reached."
            )
    finally:
        random.setstate(python_rng)
        torch.random.set_rng_state(torch_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        model.train(mode)
    elapsed = perf_counter() - started
    runner._report(
        f"Experimental bounded strategic search: {len(preferences)}/{positions} accepted; "
        f"{dict(sorted(statuses.items()))}; lesson types {dict(sorted(kinds.items()))}; {interactions} interactions; "
        f"{comparisons} completed confirmation pairs; preference loss {loss:.3f}; "
        f"Q comparison margin improved {lifted}/{len(preferences)}; "
        f"updated_in_memory={updated}; {elapsed:.1f}s"
    )
    return {
        "batch_number": runner.batch_number,
        "positions": positions,
        "attempted": attempted,
        "statuses": dict(sorted(statuses.items())),
        "accepted": len(preferences),
        "accepted_types": dict(sorted(kinds.items())),
        "tradeoff_slots": len(tradeoff_slots),
        **(
            {
                "final_placement_captured": len(final_placements),
                "final_placement_slots": len(placement_slots),
                "final_placement_capture_errors_total": final_placement_pool.capture_errors,
            }
            if final_placement_pool is not None
            else {}
        ),
        **(
            {
                "setup_captured": len(setup_witnesses),
                "setup_slots": len(setup_slots),
                "setup_capture_errors_total": setup_pool.capture_errors,
            }
            if setup_pool is not None
            else {}
        ),
        "interactions": interactions,
        "confirmation_pairs": comparisons,
        "preference_loss": loss,
        "q_margin_improved": lifted,
        "updated": updated,
        "seconds": elapsed,
    }
