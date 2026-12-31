"""Bounded, opt-in human-winner lessons from the permanent played-game archive."""

from collections import Counter
from itertools import chain
from copy import deepcopy
import math
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from experiments.search_teacher import Preference, optimize_preferences, preference_margins
from game.action_groups import (
    ai_exchange_loop_indices,
    ai_income_favour_indices,
    ai_swap_office_indices,
)
from game.turn_state import TurnPhase
from tools.audit_played_archive import verified_archive_examples
from notation.exact_archive import history_key, read_exact_archive
from notation.played_archive import read_played_archive
from training.practice_positions import PRACTICE_ROOT
from training.self_play import (
    apply_full_income_square_green_city_policy,
    semantic_group_q_value,
)

BATCH_SECONDS = 30.0
MAX_GAMES = 3
MAX_DECISIONS_PER_GAME = 8
MAX_FILE_BYTES = 512_000
MAX_INTERACTIONS = 2_000


def eligible_actions(game, legal, *, full_income_square_green_city):
    """Don't teach human choices masked by the current AI policy.

    Normal Move continuation has a trainer-specific pickup scaffold, so only
    teach initiation, not its subsequent pickup/placement choices.
    """
    if game.turn_phase is TurnPhase.MOVE_PIECES:
        return ()
    legal = ai_income_favour_indices(game, legal)
    legal = ai_exchange_loop_indices(game, ai_swap_office_indices(game, legal))
    if full_income_square_green_city:
        mask = torch.zeros_like(torch.as_tensor(game.ai_action_mask(), dtype=torch.bool))
        mask[list(legal)] = True
        if apply_full_income_square_green_city_policy(game, mask):
            return ()
        legal = tuple(index for index in legal if bool(mask[index]))
    return legal


def sample_archives(root, rng, *, check_budget=lambda: None):
    """Uniform game sampling, not proportional to a game's length."""
    root = Path(root) / "played_games"
    paths = []
    for board in (1, 2, 3):
        for players in (3, 4, 5):
            folder = root / f"map{board}" / f"{players}p"
            if any(path.is_symlink() for path in (folder, *folder.parents)):
                continue
            for path in chain(folder.glob("*.htn"), folder.glob("*.exact")):
                check_budget()
                if not path.is_symlink():
                    paths.append(path)
    return rng.sample(sorted(set(paths)), min(MAX_GAMES, len(set(paths))))


def sample_decisions(examples, rng):
    """Rotate across the game's chronological quarters and favor varied action families."""
    if len(examples) <= MAX_DECISIONS_PER_GAME:
        return list(examples)
    buckets = [
        list(examples[i * len(examples) // 4 : (i + 1) * len(examples) // 4]) for i in range(4)
    ]
    families = Counter()
    selected = []
    while len(selected) < MAX_DECISIONS_PER_GAME and any(buckets):
        for bucket in buckets:
            if bucket and len(selected) < MAX_DECISIONS_PER_GAME:
                least = min(families[e.family] for e in bucket)
                index = rng.choice([i for i, e in enumerate(bucket) if families[e.family] == least])
                example = bucket.pop(index)
                selected.append(example)
                families[example.family] += 1
    return selected


def teach_batch(runner, *, root=PRACTICE_ROOT, max_seconds=BATCH_SECONDS):
    started = perf_counter()
    deadline = started + max_seconds
    statuses = Counter()
    preferences = []
    games = []
    history_keys = set()
    rng = random.Random(runner.config.seed + runner.batch_number * 91_003)
    trainer = runner.trainer
    model = trainer.model
    mode = model.training
    python_rng = random.getstate()
    torch_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    loss = 0.0
    lifted = 0
    updated = False

    def cutoff():
        return bool(
            runner.stop_after_evaluation_callback and runner.stop_after_evaluation_callback()
        )

    def budget():
        if perf_counter() >= deadline - min(5.0, max_seconds / 3) or cutoff():
            raise TimeoutError("Human teaching gather budget or cutoff reached")

    def filter_actions(game, legal):
        return eligible_actions(
            game,
            legal,
            full_income_square_green_city=trainer.config.full_income_square_green_city,
        )

    model.eval()
    try:
        try:
            paths = sample_archives(root, rng, check_budget=budget)
        except TimeoutError:
            paths = ()
            statuses["budget_skipped"] += 1
        for path in paths:
            try:
                budget()
                sidecar = path if path.suffix == ".exact" else path.with_suffix(".json")
                if sidecar.is_symlink() or any(
                    item.stat().st_size > MAX_FILE_BYTES for item in (path, sidecar)
                ):
                    raise ValueError("Archive exceeds the teaching file budget or is linked")
                with sidecar.open("rb") as source:
                    raw = source.read(MAX_FILE_BYTES + 1)
                if len(raw) > MAX_FILE_BYTES:
                    raise ValueError("Archive exceeds the teaching file budget")
                data = json.loads(raw)
                if path.suffix == ".exact":
                    data = data["payload"]["recording"]
                if len(data.get("action_trace", ())) > MAX_INTERACTIONS:
                    raise ValueError("Archive exceeds the teaching interaction budget")
                provenance = (
                    read_exact_archive(path, root)
                    if path.suffix == ".exact"
                    else read_played_archive(path, root)
                )
                key = history_key(provenance[3], provenance[5])
                if key in history_keys:
                    raise ValueError("Duplicate exact game history")
                records = verified_archive_examples(
                    [path],
                    root=root,
                    additional_suites=(runner.evaluation_suite_directory,),
                    eligible_actions=filter_actions,
                    check_budget=budget,
                )
                ((identity, examples),) = records.items()
                if identity in games:
                    raise ValueError("Duplicate archive")
                games.append(identity)
                history_keys.add(key)
                game_preferences = []
                for example in sample_decisions(examples, rng):
                    budget()
                    features = example.observation.features.detach().cpu()
                    with torch.inference_mode():
                        values = model.forward_q(features.unsqueeze(0).float())[0]
                        means = [
                            float(semantic_group_q_value(values, group).item())
                            for group in example.legal_groups
                        ]
                    if not all(math.isfinite(score) for score in means):
                        raise ValueError("Nonfinite Q estimate")
                    chosen = example.selected_group
                    best = max((i for i in range(len(means)) if i != chosen), key=means.__getitem__)
                    if means[chosen] >= means[best]:
                        statuses["already_top"] += 1
                        continue
                    game_preferences.append(
                        Preference(
                            features, example.legal_groups[chosen], example.legal_groups[best]
                        )
                    )
                preferences.extend(game_preferences)
                statuses["verified_games"] += 1
            except TimeoutError:
                statuses["budget_skipped"] += 1
                break
            except (
                OSError,
                ValueError,
                RuntimeError,
                TypeError,
                KeyError,
                AttributeError,
            ) as error:
                statuses["invalid_or_unsupported"] += 1
                runner._report(f"Human teaching skipped {path.name}: {error}")
        if preferences and perf_counter() < deadline and not cutoff():
            old_model = old_optimizer = None
            try:
                old_model = deepcopy(model.state_dict())
                old_optimizer = deepcopy(trainer.optimizer.state_dict())
                before = preference_margins(model, preferences)
                if perf_counter() >= deadline:
                    raise TimeoutError("Human teaching budget expired")
                loss = optimize_preferences(trainer, preferences)
                after = preference_margins(model, preferences)
                tensors = (
                    *model.state_dict().values(),
                    *(
                        v
                        for state in trainer.optimizer.state.values()
                        for v in state.values()
                        if isinstance(v, torch.Tensor)
                    ),
                )
                if not all(bool(torch.isfinite(t).all().item()) for t in tensors):
                    raise ValueError("Nonfinite human teaching update")
                if not all(math.isfinite(m) for m in before + after):
                    raise ValueError("Nonfinite human teaching margins")
                if perf_counter() >= deadline or cutoff():
                    raise TimeoutError("Human teaching budget or cutoff reached")
                lifted = sum(a > b for a, b in zip(after, before, strict=True))
                if loss > 0 and (
                    not lifted or any(a < b - 1e-4 for a, b in zip(after, before, strict=True))
                ):
                    raise ValueError("Human teaching did not preserve every selected comparison")
                updated = loss > 0
            except (Exception, KeyboardInterrupt) as error:
                if old_model is not None and old_optimizer is not None:
                    model.load_state_dict(old_model)
                    trainer.optimizer.load_state_dict(old_optimizer)
                    trainer.optimizer.zero_grad(set_to_none=True)
                loss = 0.0
                lifted = 0
                statuses["update_rolled_back"] += 1
                runner._report(f"Human teaching update discarded: {error}")
                if isinstance(error, KeyboardInterrupt):
                    raise
    finally:
        model.train(mode)
        random.setstate(python_rng)
        torch.random.set_rng_state(torch_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    elapsed = perf_counter() - started
    runner._report(
        f"Human game lessons: {len(games)} verified games; {len(preferences)} selected; "
        f"{dict(statuses)}; Q margin improved {lifted}/{len(preferences)}; "
        f"updated_in_memory={updated}; {elapsed:.1f}s"
    )
    return {
        "batch_number": runner.batch_number,
        "archive_ids": games,
        "statuses": dict(statuses),
        "accepted": len(preferences),
        "q_margin_improved": lifted,
        "preference_loss": loss,
        "updated": updated,
        "seconds": elapsed,
    }
