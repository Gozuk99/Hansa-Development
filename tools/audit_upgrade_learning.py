"""Compare upgrade-teacher and ordinary-update ordering on disposable model copies.

This diagnostic uses real generated lessons, the engine and ordinary training
returns. It never saves model weights, checkpoints or results. Its matched
single-game comparison is not evidence of improved long-term play.
"""

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from ai.ai_model import HansaNN  # noqa: E402
from ai.slot_alignment import activate_training_model_layout  # noqa: E402
from game.action_groups import group_mean_scores  # noqa: E402
from game.persistence import save_game  # noqa: E402
from training.self_play import (  # noqa: E402
    FRESH_OPTIMIZER_UPDATES_PER_TRAJECTORY,
    IncompleteGameError,
    NoReplacementRouteError,
    SelfPlayTrainer,
    TrainingConfig,
)
from training.upgrade_demonstrations import (  # noqa: E402
    UpgradeDemonstrationUnavailable,
    generate_upgrade_demonstration,
)

CASES = (
    (1, 3, "fresh", "Actions", "place"),
    (1, 4, "mid", "Book", "move"),
    (1, 5, "late", "Privilege", "displace"),
    (2, 3, "mid", "Bank", "place"),
    (2, 4, "late", "Actions", "move"),
    (2, 5, "mid", "Keys", "displace"),
    (3, 3, "late", "Privilege", "place"),
    (3, 4, "mid", "Bank", "move"),
    (3, 5, "late", "Book", "displace"),
    (1, 3, "early", "Keys", "place"),
    (2, 4, "early", "Privilege", "place"),
    (3, 5, "mid", "Actions", "place"),
)
PHASES = ("before", "after_teacher", "teacher_first_final", "after_suffix", "teacher_last_final")


def _file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def score_paid_lesson(q_values, decision):
    """Reconstruct legal semantic groups for a paid lesson, not raw post aliases."""
    chosen = decision.equivalent_action_indices or (decision.action_index,)
    legal = {i for i, flag in enumerate(decision.legal_action_mask) if flag}
    groups = list(decision.equivalent_action_groups)
    # Non-singleton groups are recorded; restore the missing singleton choices.
    covered = set()
    for group in groups:
        if not group or set(group) & covered or not set(group) <= legal:
            raise ValueError("Invalid saved semantic action groups")
        covered.update(group)
    groups.extend((i,) for i in legal - covered)
    groups.sort(key=min)
    if chosen not in groups:
        raise ValueError("Lesson action group is not legal")
    scores = group_mean_scores(q_values.tolist(), groups)
    if not all(math.isfinite(q) for q in scores):
        raise ValueError("Non-finite lesson scores")
    position = groups.index(chosen)
    value = scores[position]
    other = [q for i, q in enumerate(scores) if i != position]
    references = decision.upgrade_demonstration_alternative_groups
    if any(group not in groups or group == chosen for group in references):
        raise ValueError("Lesson references are not distinct legal groups")
    ref = max((scores[groups.index(group)] for group in references), default=None)
    rank = 1 + sum(q > value or (q == value and i < position) for i, q in enumerate(scores))
    return {
        "chosen_q": value,
        "gap": value - max(other) if other else None,
        "teacher_reference_gap": value - ref if ref is not None else None,
        "rank": rank,
        "legal_groups": len(groups),
        "category": decision.upgrade_demonstration_ranking.action_category,
        "claim": decision.upgrade_demonstration_ranking.is_goal_claim,
        "target": decision.upgrade_demonstration_return,
        "immediate_reward": decision.immediate_reward,
    }


def _measure(trainer, paid):
    # Collector evaluates one board at a time; use identical inference shape
    # for tiny paid prefixes so near-tie scores are comparable.
    with torch.inference_mode():
        return [
            score_paid_lesson(
                trainer.model.forward_q(decision.observation.float().unsqueeze(0))[0].cpu(),
                decision,
            )
            for decision in paid
        ]


def compare_orders(trainer, trajectory, maturity):
    """Each arm starts from identical model, Adam state and sampled suffix."""
    taught = tuple(
        d
        for d in trajectory.decisions
        if d.upgrade_demonstration
        and not d.scripted_filler
        and d.local_training_target is None
        and not getattr(d, "route_planned", False)
        and not getattr(d, "adaptive_goal_source", None)
    )
    ordinary = tuple(
        d for d in trajectory.decisions if not d.upgrade_demonstration and not d.scripted_filler
    )
    paid = tuple(
        d
        for d in taught
        if d.upgrade_demonstration_ranking is not None
        and d.upgrade_demonstration_ranking.phase == "actions"
    )
    if not trajectory.completed or not ordinary or not paid:
        return {"status": "no_completed_paid_lesson"}
    # Copy before sampling too: caller's RNG, model and optimizer stay unchanged.
    first = deepcopy(trainer)
    if maturity == "early":
        batches = first._early_training_batches(ordinary)
    else:
        batches = first._training_batches(
            ordinary,
            max_training_decisions=first._trajectory_training_decision_cap(maturity),
            effective_batch_count=(
                FRESH_OPTIMIZER_UPDATES_PER_TRAJECTORY if maturity == "fresh" else None
            ),
        )
    if not batches:
        return {"status": "no_ordinary_samples"}
    last = deepcopy(first)
    before = _measure(first, paid)
    for measured, decision in zip(before, paid, strict=True):
        logged = decision.upgrade_demonstration_ranking
        if (
            measured["legal_groups"] != logged.legal_group_count
            or measured["rank"] != logged.model_rank
            or not math.isclose(measured["chosen_q"], logged.chosen_q, rel_tol=1e-5, abs_tol=0.02)
        ):
            return {
                "status": "rank_mismatch",
                "expected_rank": logged.model_rank,
                "observed_rank": measured["rank"],
                "expected_groups": logged.legal_group_count,
                "observed_groups": measured["legal_groups"],
                "expected_q": logged.chosen_q,
                "observed_q": measured["chosen_q"],
            }
    start = perf_counter()
    first.model.train()
    first_loss, first_step = first._optimize_upgrade_demonstration(taught)
    after_teacher = _measure(first, paid)
    for batch in batches:
        first._optimize_effective_batch(batch)
    first_final = _measure(first, paid)
    first_time = perf_counter() - start
    start = perf_counter()
    last.model.train()
    for batch in batches:
        last._optimize_effective_batch(batch)
    after_suffix = _measure(last, paid)
    last_loss, last_step = last._optimize_upgrade_demonstration(taught)
    last_final = _measure(last, paid)
    return {
        "status": "ok",
        "teacher_samples": len(taught),
        "hard_target_skips": sum(d.upgrade_demonstration for d in trajectory.decisions)
        - len(taught),
        "ordinary_samples": sum(map(len, batches)),
        "ordinary_steps": len(batches),
        "teacher_first_step": first_step,
        "teacher_last_step": last_step,
        "teacher_first_loss": first_loss,
        "teacher_last_loss": last_loss,
        "teacher_first_seconds": first_time,
        "teacher_last_seconds": perf_counter() - start,
        "before": before,
        "after_teacher": after_teacher,
        "teacher_first_final": first_final,
        "after_suffix": after_suffix,
        "teacher_last_final": last_final,
    }


def summarize(records):
    """Report paid setup and goal claim separately; no claim of policy strength."""
    summary = {}
    for kind, is_claim in (("setup", False), ("claim", True)):
        pairs = [
            (record, i)
            for record in records
            if record["status"] == "ok"
            for i, item in enumerate(record["before"])
            if item["claim"] == is_claim and item["gap"] is not None
        ]
        if not pairs:
            continue
        n = len(pairs)
        stages = {}
        for phase in PHASES:
            samples = [record[phase][i] for record, i in pairs]
            stages[phase] = {
                "median_chosen_q": statistics.median(s["chosen_q"] for s in samples),
                "median_absolute_target_error": statistics.median(
                    abs(s["chosen_q"] - s["target"]) for s in samples
                ),
                "median_q_gap": statistics.median(s["gap"] for s in samples),
                "median_rank": statistics.median(s["rank"] for s in samples),
                "top1": sum(s["rank"] == 1 for s in samples),
            }
        delta = [
            r["teacher_first_final"][i]["gap"] - r["after_teacher"][i]["gap"] for r, i in pairs
        ]
        summary[kind] = {
            "count": n,
            "median_target": statistics.median(r["before"][i]["target"] for r, i in pairs),
            "teacher_raised_gap_count": sum(
                r["after_teacher"][i]["gap"] > r["before"][i]["gap"] for r, i in pairs
            ),
            "teacher_gain_erased_count": sum(
                r["after_teacher"][i]["gap"] > r["before"][i]["gap"]
                and r["teacher_first_final"][i]["gap"] <= r["before"][i]["gap"]
                for r, i in pairs
            ),
            "suffix_lowered_gap_count": sum(d < 0 for d in delta),
            "median_suffix_gap_delta": statistics.median(delta),
            "suffix_gap_delta_min_max": [min(delta), max(delta)],
            "teacher_last_higher_final_gap_count": sum(
                r["teacher_last_final"][i]["gap"] > r["teacher_first_final"][i]["gap"]
                for r, i in pairs
            ),
            "stages": stages,
        }
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--checkpoint", type=Path, help="Read-only checkpoint; restores Adam in RAM"
    )
    inputs.add_argument("--model", type=Path, help="Read-only playable model; starts Adam fresh")
    parser.add_argument("--cases", type=int, default=len(CASES), choices=range(1, len(CASES) + 1))
    parser.add_argument("--seed", type=int, default=240000)
    parser.add_argument("--max-actions", type=int, default=4500)
    args = parser.parse_args(argv)
    if args.max_actions < 1 or args.seed < 0:
        parser.error("max-actions must be positive and seed nonnegative")
    return args


def run_case(trainer, index, case, seed, directory):
    map_num, players, maturity, ability, approach = case
    network_size = (2 if maturity in ("fresh", "early") else 4) if ability == "Keys" else None
    record = dict(
        case=index,
        map=map_num,
        players=players,
        stage=maturity,
        ability=ability,
        approach=approach,
        keys_network_size=network_size,
    )
    for offset in range(8):
        setup_seed = seed + index * 5000 + offset
        try:
            demo = generate_upgrade_demonstration(
                map_num,
                players,
                setup_seed,
                maturity,
                ability,
                approach,
                network_size=network_size,
            )
            break
        except UpgradeDemonstrationUnavailable:
            if offset == 7:
                return {**record, "status": "setup_unavailable"}
    record["setup_seed"] = setup_seed
    # Exact ordinary collector loads a disposable, validated board.
    path = save_game(demo.start_game, directory / f"lesson-{index}.hansa")
    collector = deepcopy(trainer)
    collector.rng = random.Random(setup_seed)
    try:
        trajectory = collector.collect_game(
            path,
            capture_action_limit=True,
            restrict_fresh_opening=True,
            upgrade_demonstration_actions=demo.collector_actions,
            upgrade_demonstration_goal=(
                demo.actor_index,
                demo.ability,
                demo.track_before,
                demo.track_after,
            ),
        )
    except (IncompleteGameError, NoReplacementRouteError) as error:
        return {**record, "status": "unfinished", "reason": str(error)}
    if not trajectory.completed:
        return {**record, "status": "unfinished", "reason": trajectory.completion_reason}
    record.update(
        interactions=len(trajectory.action_trace),
        learner=demo.actor_index,
        winners=trajectory.winner_indices,
    )
    return {**record, **compare_orders(collector, trajectory, maturity)}


def main(argv=None):
    args = parse_args(argv)
    path = (args.checkpoint or args.model).resolve(strict=True)
    original_hash = _file_hash(path)
    torch.set_num_threads(1)
    records = []
    # Keep stdout machine-readable; normal engine messages belong to stderr.
    try:
        with redirect_stdout(sys.stderr):
            if args.checkpoint is not None:
                trainer = SelfPlayTrainer.from_checkpoint(path)
            else:
                model = HansaNN(model_file=path)
                activate_training_model_layout(model)
                trainer = SelfPlayTrainer(model=model, config=TrainingConfig())
            trainer.config = replace(
                trainer.config,
                max_actions=args.max_actions,
                disable_move_action=False,
                pointless_move_attribution_audit_enabled=False,
            )
            if (
                trainer.config.opening_placement_preference
                or trainer.config.learn_avoidable_move_undos
                or trainer.config.full_income_square_green_city
            ):
                raise ValueError("Audit requires the ordinary AI learning configuration")
            trainer.model.eval()
        with TemporaryDirectory(prefix="hansa-upgrade-audit-") as temp:
            for index, case in enumerate(CASES[: args.cases]):
                with redirect_stdout(sys.stderr):
                    record = run_case(trainer, index, case, args.seed, Path(temp))
                records.append(record)
                print(json.dumps(record, allow_nan=False), flush=True)
    finally:
        if _file_hash(path) != original_hash:
            raise RuntimeError("Input artifact changed during the read-only audit")
    print(
        json.dumps(
            {
                "summary": summarize(records),
                "completed_cases": sum(r["status"] == "ok" for r in records),
                "requested_cases": args.cases,
                "artifact_sha256": original_hash,
                "optimizer": "checkpoint" if args.checkpoint else "fresh",
                "gamma": trainer.config.gamma,
                "learning_rate": trainer.config.learning_rate,
                "warning": (
                    "Selected generated lessons; single-trajectory effects, not independent "
                    "game-playing strength or a full curriculum sample."
                ),
            },
            allow_nan=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
