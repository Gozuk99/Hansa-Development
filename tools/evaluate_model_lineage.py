"""Compare archived Hansa models with fixed evaluation and balanced head-to-head games.

Standard win rates use completed games; the legacy early_t1_* headings label the
fresh split when present. Head-to-head win rates and final scores use only pairs
with both mirrors completed. Scheduled games/control seats and failure counts
still include incomplete attempts. Old run outputs are not rewritten on resume.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.ai_model import SHARED_MODEL_FILE, HansaNN  # noqa: E402
from ai.current_model import WIDE_PLAYABLE_PATH, verify_default_playable  # noqa: E402
from game.persistence import save_game  # noqa: E402
from tools.evaluation_suite import (
    CURRENT_EVALUATION_RULES_PROTOCOL,
    evaluation_rules_protocol,  # noqa: E402
    ACTION_SEED_OFFSET as ACTION_SEED_OFFSET,
    EVALUATION_RETRY_LIMIT,
    active_evaluation_entries,
    lineage_action_seed,
    matches_lineage_mirrors,
    mirrored_seat_ownership as mirrored_seat_ownership,
    suite_fingerprint,
)
from tools.evaluation_turns import TurnRecords  # noqa: E402
from training.balanced_curriculum import BalancedCurriculumRunner  # noqa: E402
from training.curriculum import CurriculumConfig  # noqa: E402
from training.self_play import (  # noqa: E402
    IncompleteGameError,
    PolicyTier,
    SelfPlayTrainer,
    TrainingConfig,
    evaluation_failure_kind,
)

DEFAULT_ARCHIVE_DIRECTORY = ROOT / "training_output/archive"
DEFAULT_CURRENT_MODEL = WIDE_PLAYABLE_PATH
DEFAULT_EVALUATION_SUITE = ROOT / "training_data/generated/evaluation"
DEFAULT_OUTPUT_DIRECTORY = ROOT / "training_output/model_lineage_evaluation"
MODEL_GLOB = f"{Path(SHARED_MODEL_FILE).stem}*{Path(SHARED_MODEL_FILE).suffix}"
T0_SELECTION_MODE = "T0"
T5_SELECTION_MODE = "T5"
HEAD_TO_HEAD_SELECTION_MODES = (T0_SELECTION_MODE, T5_SELECTION_MODE)
EVALUATION_ACTION_LIMIT = 10_000
FAILURE_DIRECTORY = "head_to_head_failures"
STANDARD_FAILURE_DIRECTORY = "standard_failures"
RUN_CONFIG_FILENAME = "run_config.json"

DISCOVERY_FIELDS = ("model", "model_path", "model_hash", "status", "detail")
SUMMARY_FIELDS = (
    "model",
    "model_path",
    "model_hash",
    "standard_evaluation_games",
    "early_t1_wins",
    "early_t1_win_rate",
    "mid_late_end_t1_wins",
    "mid_late_end_t1_win_rate",
    "overall_t1_wins",
    "overall_t1_win_rate",
    "average_actions",
    "timeouts",
    "evaluation_runtime_seconds",
)
HEAD_TO_HEAD_FIELDS = (
    "selection_mode",
    "archived_model",
    "current_model",
    "games",
    "archived_controlled_seats",
    "current_controlled_seats",
    "archived_wins",
    "current_wins",
    "archived_win_rate_per_controlled_seat",
    "current_win_rate_per_controlled_seat",
    "draws_or_ties",
    "archived_average_final_score",
    "current_average_final_score",
    "average_actions",
    "timeouts",
    "failed_games",
)
GAME_DETAIL_FIELDS = (
    "comparison",
    "selection_mode",
    "model",
    "archived_model",
    "current_model",
    "evaluation_set",
    "evaluation_state",
    "scenario",
    "map",
    "player_count",
    "state_seed",
    "action_seed",
    "seat_ownership",
    "seat_tiers",
    "selection_configuration",
    "winner_players",
    "winner_models",
    "final_scores",
    "completion_reason",
    "action_count",
    "retry_count",
    "failure_detail",
    "evaluation_rules_protocol",
)


@dataclass(frozen=True)
class ModelArtifact:
    name: str
    path: Path
    sha256: str


def _sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _load_model(path_or_stream):
    model = HansaNN()
    model.load_model(path_or_stream)
    return model


def _load_frozen_model(artifact):
    """Load the recorded checkpoint through the same verified open file."""

    def verify(source):
        source.seek(0)
        if hashlib.file_digest(source, "sha256").hexdigest() != artifact.sha256:
            raise RuntimeError(
                f"Model {artifact.name!r} changed since discovery; start a new evaluation"
            )
        source.seek(0)

    with artifact.path.open("rb") as source:
        verify(source)
        model = _load_model(source)
        verify(source)
        return model


def discover_models(archive_directory, current_model, *, model_loader=_load_model):
    """Discover one unambiguous, loadable model per immediate archive directory."""
    archive_directory = Path(archive_directory)
    current_model = Path(current_model)
    artifacts = []
    rows = []

    candidates_by_name = []
    if archive_directory.is_dir():
        for directory in sorted(
            (path for path in archive_directory.iterdir() if path.is_dir()),
            key=lambda path: path.name.lower(),
        ):
            if directory.name.casefold() == "current":
                raise ValueError(f"Archive label 'current' is reserved; rename {directory}")
            candidates_by_name.append((directory.name, tuple(sorted(directory.rglob(MODEL_GLOB)))))
    candidates_by_name.append(("current", (current_model,) if current_model.is_file() else ()))

    for name, candidates in candidates_by_name:
        if not candidates:
            rows.append(
                {
                    "model": name,
                    "model_path": "",
                    "model_hash": "",
                    "status": "missing",
                    "detail": f"No {MODEL_GLOB} model file found",
                }
            )
            continue
        if len(candidates) > 1:
            rows.append(
                {
                    "model": name,
                    "model_path": "",
                    "model_hash": "",
                    "status": "ambiguous",
                    "detail": "; ".join(str(path) for path in candidates),
                }
            )
            continue
        path = candidates[0].resolve()
        try:
            artifact_hash = _sha256(path)
            loaded_model = model_loader(path)
            del loaded_model
            if _sha256(path) != artifact_hash:
                raise RuntimeError("Model changed during discovery")
        except Exception as error:
            rows.append(
                {
                    "model": name,
                    "model_path": str(path),
                    "model_hash": "",
                    "status": "invalid",
                    "detail": f"{type(error).__name__}: {error}",
                }
            )
            continue
        artifact = ModelArtifact(name, path, artifact_hash)
        artifacts.append(artifact)
        rows.append(
            {
                "model": name,
                "model_path": str(path),
                "model_hash": artifact.sha256,
                "status": "ready",
                "detail": "",
            }
        )
    return tuple(artifacts), tuple(rows)


def load_evaluation_manifest(directory, *, limit=None):
    manifest_path = Path(directory) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = tuple(active_evaluation_entries(manifest))
    return entries if limit is None else entries[:limit]


def _materialize_evaluation_subset(source_directory, entries, destination):
    source_directory = Path(source_directory)
    destination = Path(destination)
    for entry in entries:
        for field in ("save_file", "metadata_file"):
            relative = Path(entry[field])
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_directory / relative, target)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "manifest.json").write_text(
        json.dumps(entries, indent=2) + "\n", encoding="utf-8"
    )


def _evaluation_trainer(model):
    return SelfPlayTrainer(
        model=model,
        config=TrainingConfig(
            max_actions=EVALUATION_ACTION_LIMIT,
            disable_move_action=False,
            shadow_filter_audit_enabled=False,
        ),
    )


def evaluate_standard_model(
    artifact,
    evaluation_suite,
    work_directory,
    *,
    evaluation_rotation=0,
    limit=None,
    progress_callback=None,
    failure_directory=None,
):
    """Run the canonical curriculum fixed evaluator without entering its training loop."""
    entries = load_evaluation_manifest(evaluation_suite, limit=limit)
    subset = Path(work_directory) / "fixed_suite"
    _materialize_evaluation_subset(evaluation_suite, entries, subset)
    trainer = _evaluation_trainer(_load_frozen_model(artifact))
    config = CurriculumConfig(iterations=1, training_games_per_batch=1)
    runner = BalancedCurriculumRunner(
        trainer,
        config,
        checkpoint_path=Path(work_directory) / "unused_checkpoint.pth",
        playable_model_path=artifact.path,
        csv_path=Path(work_directory) / "unused_results.csv",
        temporary_directory=Path(work_directory) / "states",
        failure_directory=(
            Path(work_directory) / "failures" if failure_directory is None else failure_directory
        ),
        evaluation_suite_directory=subset,
        backup_directory=Path(work_directory) / "backups",
        progress_callback=progress_callback,
    )
    runner.batch_number = evaluation_rotation + 1
    runner.report_batch_number = 1
    started = perf_counter()
    rows, _trajectories, incomplete = runner._collect_evaluation(  # noqa: SLF001
        config.stages[runner.stage_index], Path(work_directory) / "states"
    )
    return tuple(rows), incomplete, perf_counter() - started


def _json_values(value):
    return tuple(json.loads(value)) if isinstance(value, str) else tuple(value)


def _t1_win_share(row):
    winner_tiers = _json_values(row["winner_tier"])
    return winner_tiers.count(1) / len(winner_tiers) if winner_tiers else 0.0


def _result_completed(row):
    return str(row.get("completed", True)).strip().lower() != "false" and row.get(
        "completion_reason"
    ) not in {
        "action_limit",
        "engine_dead_end",
        "no_replacement_route",
    }


def summarize_standard(artifact, rows, runtime):
    completed = [row for row in rows if _result_completed(row)]

    def results_for(run):
        selected = [row for row in completed if row["run"] == run]
        wins = sum(_t1_win_share(row) for row in selected)
        return wins, wins / len(selected) if selected else None

    # Keep the established CSV headings. For a fresh suite these columns report
    # the fresh split; older early-game suites retain their original meaning.
    early_run = (
        "evaluation_fresh"
        if any(row["run"] == "evaluation_fresh" for row in rows)
        else "evaluation_early"
    )
    early_wins, early_rate = results_for(early_run)
    developed_wins, developed_rate = results_for("evaluation_mid_late_end")
    overall_wins = sum(_t1_win_share(row) for row in completed)
    actions = [int(row["action_count"]) for row in rows]
    return {
        "model": artifact.name,
        "model_path": str(artifact.path),
        "model_hash": artifact.sha256,
        "standard_evaluation_games": len(rows),
        "early_t1_wins": early_wins,
        "early_t1_win_rate": early_rate,
        "mid_late_end_t1_wins": developed_wins,
        "mid_late_end_t1_win_rate": developed_rate,
        "overall_t1_wins": overall_wins,
        "overall_t1_win_rate": overall_wins / len(completed) if completed else None,
        "average_actions": sum(actions) / len(actions) if actions else None,
        "timeouts": sum(row["completion_reason"] == "action_limit" for row in rows),
        "evaluation_runtime_seconds": runtime,
    }


def standard_game_details(artifact, rows, entries):
    entries_by_seed = {entry["seed"]: entry for entry in entries}
    details = []
    for row in rows:
        entry = entries_by_seed[int(row["state_seed"])]
        details.append(
            {
                "comparison": "standard",
                "selection_mode": "",
                "model": artifact.name,
                "archived_model": "",
                "current_model": "",
                "evaluation_set": entry.get("evaluation_set", "mid_late_end"),
                "evaluation_state": entry["name"],
                "scenario": entry.get("scenario", ""),
                "map": row["map"],
                "player_count": row["player_count"],
                "state_seed": row["state_seed"],
                "action_seed": row["action_seed"],
                "seat_ownership": json.dumps([artifact.name] * int(row["player_count"])),
                "seat_tiers": row["tier_to_seat_assignments"],
                "selection_configuration": "fixed evaluation tiers; epsilon=0",
                "winner_players": row["winner_player"],
                "winner_models": json.dumps(
                    [artifact.name] * len(_json_values(row["winner_player"]))
                ),
                "final_scores": row["final_player_scores"],
                "completion_reason": row["completion_reason"],
                "action_count": row["action_count"],
                "retry_count": row["retry_count"],
                "failure_detail": "",
                "evaluation_rules_protocol": CURRENT_EVALUATION_RULES_PROTOCOL,
            }
        )
    return tuple(details)


class FixedTierHeadToHeadTrainer(SelfPlayTrainer):
    """Use one fixed zero-epsilon semantic-Q tier for every independent seat."""

    _selection_tier = None

    def _assign_evaluation_tiers(self, player_count, rotation):
        return (self._selection_tier,) * player_count


class GreedyHeadToHeadTrainer(FixedTierHeadToHeadTrainer):
    """Use greedy semantic Q Top-1 selection for every independent player seat."""

    _selection_tier = PolicyTier(number=0, top_k=1, epsilon=0.0)


class TierFiveHeadToHeadTrainer(FixedTierHeadToHeadTrainer):
    """Use rank-weighted semantic Q Top-10 selection with no epsilon exploration."""

    _selection_tier = PolicyTier(number=5, top_k=10, epsilon=0.0)


HEAD_TO_HEAD_TRAINERS = {
    T0_SELECTION_MODE: GreedyHeadToHeadTrainer,
    T5_SELECTION_MODE: TierFiveHeadToHeadTrainer,
}
HEAD_TO_HEAD_SELECTION_CONFIGURATIONS = {
    T0_SELECTION_MODE: "all seats T0 greedy semantic Q Top-1; epsilon=0; policy unused",
    T5_SELECTION_MODE: (
        "all seats T5 inverse-sqrt rank-weighted semantic Q Top-10; epsilon=0; policy unused"
    ),
}


def _save_head_to_head_failure(directory, context, game, trace, error):
    directory.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
    record = {
        **context,
        "failure_kind": evaluation_failure_kind(error),
        "exception_type": type(error).__name__,
        "detail": str(error),
        "turn_number": game.turn_number if game is not None else None,
        "action_trace": list(trace) if trace is not None else None,
        "state_file": None,
        "state_save_error": None,
    }
    if game is not None:
        try:
            save_game(game, attempt / "last_board.hansa")
            record["state_file"] = "last_board.hansa"
        except Exception as save_error:
            record["state_save_error"] = str(save_error)
    temporary = attempt / "attempt.tmp"
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(attempt / "attempt.json")


def _attempt_failure_recorder(directory, progress, context):
    recorded = False

    def record(game, trace, _seat_tiers, error):
        nonlocal recorded
        if directory is None or recorded:
            return
        recorded = True
        try:
            _save_head_to_head_failure(directory, context, game, trace, error)
        except Exception as write_error:
            # A diagnostic failure must not replace the gameplay exception.
            try:
                message = f"Could not save evaluation failure details: {write_error}"
                if progress is None:
                    print(message, file=sys.stderr)
                else:
                    progress(message)
            except Exception:
                pass

    return record


def captured_failed_attempts(directory):
    """Count recorded attempts only; no claims about uninstrumented history."""
    counts = Counter()
    skipped = 0
    kinds = {
        "action_rejected",
        "board_invariant",
        "engine_dead_end",
        "interaction_limit",
        "no_replacement_route",
        "other_error",
    }
    for path in directory.glob("attempt-*/attempt.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            skipped += 1
            continue
        if not isinstance(record, dict):
            skipped += 1
            continue
        mode, kind = record.get("selection_mode"), record.get("failure_kind")
        if (
            mode not in HEAD_TO_HEAD_SELECTION_MODES
            or not isinstance(kind, str)
            or kind not in kinds
        ):
            skipped += 1
            continue
        counts[(mode, kind)] += 1
    return dict(sorted(counts.items())), skipped


def _trace_identity(action_trace):
    encoded = json.dumps(action_trace, separators=(",", ":")).encode("ascii")
    return f"{len(action_trace)} interactions; action trace SHA-256 {hashlib.sha256(encoded).hexdigest()}"


def evaluate_head_to_head_pair(
    current_artifact,
    archived_artifact,
    evaluation_suite,
    *,
    selection_mode=T0_SELECTION_MODE,
    limit=None,
    skip_evaluation_states=(),
    progress_callback=None,
    completed_pair_callback=None,
    failure_directory=None,
    turn_records=None,
):
    skipped_states = frozenset(skip_evaluation_states)
    entries = tuple(
        entry
        for entry in load_evaluation_manifest(evaluation_suite, limit=limit)
        if entry["name"] not in skipped_states
    )
    current_model = _load_frozen_model(current_artifact)
    archived_model = _load_frozen_model(archived_artifact)
    try:
        trainer_class = HEAD_TO_HEAD_TRAINERS[selection_mode]
    except KeyError as error:
        raise ValueError(f"Unknown head-to-head selection mode: {selection_mode}") from error
    trainer = trainer_class(
        model=current_model,
        config=TrainingConfig(
            max_actions=EVALUATION_ACTION_LIMIT,
            disable_move_action=False,
            shadow_filter_audit_enabled=False,
        ),
    )
    details = []
    models = {current_artifact.name: current_model, archived_artifact.name: archived_model}
    for entry in entries:
        state_path = Path(evaluation_suite) / entry["save_file"]
        ownership_pairs = mirrored_seat_ownership(
            entry["player_count"], current_artifact.name, archived_artifact.name
        )
        completed_pair = None
        failure_reason = "engine_dead_end"
        failure_detail = ""
        retry_count = 0
        for retry_count in range(EVALUATION_RETRY_LIMIT + 1):
            action_seed = lineage_action_seed(entry["seed"], retry_count)
            pair = []
            for mirror_index, ownership in enumerate(ownership_pairs, start=1):
                trainer.rng.seed(action_seed)
                if progress_callback is not None:
                    retry = "" if retry_count == 0 else f", retry {retry_count}"
                    progress_callback(
                        f"Head-to-head {selection_mode} {archived_artifact.name}, "
                        f"{entry['name']}, "
                        f"mirror {mirror_index}/2{retry}"
                    )
                record_failure = _attempt_failure_recorder(
                    failure_directory,
                    progress_callback,
                    {
                        "current_model": current_artifact.name,
                        "archived_model": archived_artifact.name,
                        "selection_mode": selection_mode,
                        "evaluation_state": entry["name"],
                        "state_seed": entry["seed"],
                        "map": entry["map_num"],
                        "player_count": entry["player_count"],
                        "action_seed": action_seed,
                        "retry_count": retry_count,
                        "mirror": mirror_index,
                        "seat_ownership": list(ownership),
                    },
                )

                try:
                    trajectory = trainer.collect_game(
                        state_path,
                        evaluation=True,
                        capture_action_limit=True,
                        evaluation_models_by_seat=tuple(models[owner] for owner in ownership),
                        failure_callback=record_failure if failure_directory is not None else None,
                    )
                except IncompleteGameError as error:
                    record_failure(None, None, (), error)
                    failure_reason = "engine_dead_end"
                    failure_detail = (
                        f"Pair discarded after mirror {mirror_index}/2 failed "
                        f"(seats {json.dumps(ownership)}): {error}"
                    )
                    pair = []
                    break
                except Exception as error:
                    record_failure(None, None, (), error)
                    raise
                if trajectory.completion_reason == "no_replacement_route":
                    failure_reason = "no_replacement_route"
                    failure_detail = (
                        f"Pair discarded after mirror {mirror_index}/2 failed "
                        f"(seats {json.dumps(ownership)}): No legal replacement route remained; "
                        f"{_trace_identity(trajectory.action_trace)}"
                    )
                    pair = []
                    break
                pair.append((ownership, trajectory))
            if len(pair) == len(ownership_pairs):
                completed_pair = pair
                break
            if progress_callback is not None and retry_count < EVALUATION_RETRY_LIMIT:
                detail = f": {failure_detail}" if failure_detail else ""
                progress_callback(
                    f"Head-to-head {selection_mode} {archived_artifact.name}, "
                    f"{entry['name']}: "
                    f"{failure_reason}{detail}; retrying both mirrors"
                )

        pair_details = []
        if completed_pair is not None:
            for ownership, trajectory in completed_pair:
                winner_players = tuple(index + 1 for index in trajectory.winner_indices)
                winner_models = tuple(ownership[index] for index in trajectory.winner_indices)
                pair_details.append(
                    _head_to_head_detail(
                        current_artifact,
                        archived_artifact,
                        entry,
                        ownership,
                        action_seed,
                        retry_count,
                        selection_mode,
                        trajectory=trajectory,
                        winner_players=winner_players,
                        winner_models=winner_models,
                    )
                )
        else:
            if progress_callback is not None:
                detail = f": {failure_detail}" if failure_detail else ""
                progress_callback(
                    f"Head-to-head {selection_mode} {archived_artifact.name}, "
                    f"{entry['name']}: "
                    f"recording {failure_reason}{detail} after {retry_count} retries"
                )
            pair_details.extend(
                _head_to_head_detail(
                    current_artifact,
                    archived_artifact,
                    entry,
                    ownership,
                    action_seed,
                    retry_count,
                    selection_mode,
                    failure_reason=failure_reason,
                    failure_detail=failure_detail,
                )
                for ownership in ownership_pairs
            )
        if turn_records is not None:
            trajectories = (
                tuple(trajectory for _, trajectory in completed_pair)
                if completed_pair is not None
                else None
            )
            try:
                turn_records.write_pair(pair_details, trajectories)
            except (OSError, ValueError) as error:
                print(f"Could not save evaluation turn receipt: {error}", file=sys.stderr)
        details.extend(pair_details)
        if completed_pair_callback is not None:
            completed_pair_callback(tuple(pair_details))
    return tuple(details)


def _head_to_head_detail(
    current_artifact,
    archived_artifact,
    entry,
    ownership,
    action_seed,
    retry_count,
    selection_mode,
    *,
    trajectory=None,
    winner_players=(),
    winner_models=(),
    failure_reason="",
    failure_detail="",
):
    if trajectory is not None and trajectory.completion_reason == "action_limit":
        failure_detail = (
            f"Interaction cap {EVALUATION_ACTION_LIMIT}; {_trace_identity(trajectory.action_trace)}"
        )
    return {
        "comparison": "head_to_head",
        "selection_mode": selection_mode,
        "model": "",
        "archived_model": archived_artifact.name,
        "current_model": current_artifact.name,
        "evaluation_set": entry.get("evaluation_set", "mid_late_end"),
        "evaluation_state": entry["name"],
        "scenario": entry.get("scenario", ""),
        "map": entry["map_num"],
        "player_count": entry["player_count"],
        "state_seed": entry["seed"],
        "action_seed": action_seed,
        "seat_ownership": json.dumps(ownership),
        "seat_tiers": json.dumps(
            trajectory.seat_tiers
            if trajectory is not None
            else (HEAD_TO_HEAD_TRAINERS[selection_mode]._selection_tier.number,)
            * entry["player_count"]
        ),
        "selection_configuration": HEAD_TO_HEAD_SELECTION_CONFIGURATIONS[selection_mode],
        "winner_players": json.dumps(winner_players),
        "winner_models": json.dumps(winner_models),
        "final_scores": json.dumps(trajectory.final_scores if trajectory is not None else ()),
        "completion_reason": (
            trajectory.completion_reason if trajectory is not None else failure_reason
        ),
        "action_count": len(trajectory.action_trace) if trajectory is not None else "",
        "retry_count": retry_count,
        "failure_detail": failure_detail,
        "evaluation_rules_protocol": CURRENT_EVALUATION_RULES_PROTOCOL,
    }


def summarize_head_to_head(current_artifact, archived_artifact, details):
    names = (archived_artifact.name, current_artifact.name)
    seats = dict.fromkeys(names, 0)
    wins = dict.fromkeys(names, 0.0)
    eligible_seats = dict.fromkeys(names, 0)
    score_totals = dict.fromkeys(names, 0)
    scored_seats = dict.fromkeys(names, 0)
    draws = 0
    pair_lengths = {}
    # Keep both mirrors or neither for performance metrics. Allocation counts
    # still describe all scheduled games, including failures.
    incomplete_states = {row["evaluation_state"] for row in details if not _result_completed(row)}
    for row in details:
        ownership = _json_values(row["seat_ownership"])
        scores = _json_values(row["final_scores"])
        winners = _json_values(row["winner_models"])
        for owner in ownership:
            seats[owner] += 1
        state = row["evaluation_state"]
        if state in incomplete_states:
            continue
        count = row["action_count"]
        pair_lengths.setdefault(state, []).append(None if count in ("", None) else int(count))
        for owner in ownership:
            eligible_seats[owner] += 1
        if scores:
            if len(scores) != len(ownership):
                raise ValueError(
                    "Completed head-to-head result has a different number of scores and seats"
                )
            for owner, score in zip(ownership, scores, strict=True):
                score_totals[owner] += score
                scored_seats[owner] += 1
        if len(winners) > 1:
            draws += 1
        for winner in winners:
            wins[winner] += 1 / len(winners)
    action_counts = [
        count
        for pair in pair_lengths.values()
        if len(pair) == 2 and None not in pair
        for count in pair
    ]
    return {
        "selection_mode": details[0]["selection_mode"] if details else "",
        "archived_model": archived_artifact.name,
        "current_model": current_artifact.name,
        "games": len(details),
        "archived_controlled_seats": seats[archived_artifact.name],
        "current_controlled_seats": seats[current_artifact.name],
        "archived_wins": wins[archived_artifact.name],
        "current_wins": wins[current_artifact.name],
        "archived_win_rate_per_controlled_seat": (
            wins[archived_artifact.name] / eligible_seats[archived_artifact.name]
            if eligible_seats[archived_artifact.name]
            else None
        ),
        "current_win_rate_per_controlled_seat": (
            wins[current_artifact.name] / eligible_seats[current_artifact.name]
            if eligible_seats[current_artifact.name]
            else None
        ),
        "draws_or_ties": draws,
        "archived_average_final_score": (
            score_totals[archived_artifact.name] / scored_seats[archived_artifact.name]
            if scored_seats[archived_artifact.name]
            else None
        ),
        "current_average_final_score": (
            score_totals[current_artifact.name] / scored_seats[current_artifact.name]
            if scored_seats[current_artifact.name]
            else None
        ),
        "average_actions": sum(action_counts) / len(action_counts) if action_counts else None,
        "timeouts": sum(row["completion_reason"] == "action_limit" for row in details),
        "failed_games": sum(
            row["completion_reason"] in {"engine_dead_end", "no_replacement_route"}
            for row in details
        ),
    }


def _write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=path.parent,
            delete=False,
            newline="",
            encoding="utf-8",
        ) as output:
            temporary = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _read_csv(path, fields):
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"Cannot resume: missing {path}")
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != fields:
            raise RuntimeError(f"Cannot resume: incompatible CSV schema in {path}")
        return list(reader)


def _lineage_run_config(
    evaluation_suite, entries, *, evaluation_rotation, standard_limit, head_to_head_limit
):
    fingerprint, _ = suite_fingerprint(evaluation_suite, entries)
    return {
        "summary_metrics_version": 2,
        "evaluation_suite_sha256": fingerprint,
        "evaluation_rules_protocol": CURRENT_EVALUATION_RULES_PROTOCOL,
        "evaluation_rotation": evaluation_rotation,
        "standard_limit": standard_limit,
        "head_to_head_limit": head_to_head_limit,
    }


def _validate_resume_config(path, current_config):
    if not path.is_file():
        raise RuntimeError(
            f"Cannot resume: missing {path.name}. Start a new run; the original evaluation "
            "suite cannot be verified."
        )
    try:
        saved_config = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot resume: invalid {path.name}") from error
    if not isinstance(saved_config, dict):
        raise RuntimeError(f"Cannot resume: invalid {path.name}")
    try:
        same_protocol = evaluation_rules_protocol(saved_config) == evaluation_rules_protocol(
            current_config
        )
    except ValueError as error:
        raise RuntimeError("Cannot resume: invalid evaluation rules protocol") from error
    if not same_protocol:
        raise RuntimeError(
            "Cannot resume: evaluation rules changed. Start a new evaluation run "
            "with the same models and suite; historical results remain intact."
        )
    if saved_config.get("evaluation_suite_sha256") != current_config["evaluation_suite_sha256"]:
        raise RuntimeError(
            "Cannot resume: evaluation suite changed since the run started. "
            "Use the original suite or start a new run."
        )
    if saved_config.get("summary_metrics_version") != current_config["summary_metrics_version"]:
        raise RuntimeError("Cannot resume: summary metrics changed. Start a new run.")
    if saved_config != current_config:
        raise RuntimeError("Cannot resume: use the original evaluation rotation and limits")


def _validate_resume_discovery(saved_rows, current_rows):
    def identity(rows):
        return tuple(
            (
                row["model"],
                row["model_path"],
                row["model_hash"],
                row["status"],
            )
            for row in rows
        )

    if identity(saved_rows) != identity(current_rows):
        raise RuntimeError(
            "Cannot resume: discovered models or model hashes changed since the run started"
        )


def _completed_head_to_head_states(
    details, expected_entries, current_name, archived_name, selection_mode
):
    pairs = {}
    for row in details:
        state = row["evaluation_state"]
        if state not in expected_entries:
            raise RuntimeError(
                f"Cannot resume: head-to-head details contain unexpected state {state!r}"
            )
        pairs.setdefault(state, []).append(row)
    tier = HEAD_TO_HEAD_TRAINERS[selection_mode]._selection_tier.number
    configuration = HEAD_TO_HEAD_SELECTION_CONFIGURATIONS[selection_mode]
    for state, rows in pairs.items():
        fixture = expected_entries[state]
        expected_tiers = [tier] * fixture["player_count"]
        try:
            matching_selection = all(
                row["selection_mode"] == selection_mode
                and row["selection_configuration"] == configuration
                and tiers == expected_tiers
                and all(type(value) is int for value in tiers)
                for row, tiers in zip(
                    rows, (json.loads(row["seat_tiers"]) for row in rows), strict=True
                )
            )
        except (KeyError, TypeError, ValueError):
            matching_selection = False
        if (
            len(rows) != 2
            or not matches_lineage_mirrors(rows, fixture, current_name, archived_name)
            or not matching_selection
        ):
            raise RuntimeError(
                f"Cannot resume: state {state!r} must contain both mirrors with matching fixture, "
                "seeds and selection configuration"
            )
    return frozenset(pairs)


def _standard_coverage_complete(details, entries):
    expected = {(entry["name"], str(entry["seed"])): entry for entry in entries}
    actual = {(row["evaluation_state"], str(row["state_seed"])) for row in details}
    return (
        bool(entries)
        and len(details) == len(entries) == len(expected)
        and actual == expected.keys()
        # Fresh evaluation records interaction limits as censored rows. They
        # establish fixture coverage, not a completed game or win. Unrecorded
        # or otherwise failed fixtures must still prevent a standard summary.
        and all(
            _result_completed(row)
            or (
                row.get("evaluation_set") == "fresh"
                and expected[(row["evaluation_state"], str(row["state_seed"]))].get(
                    "evaluation_set"
                )
                == "fresh"
                and row.get("completion_reason") == "action_limit"
            )
            for row in details
        )
    )


def run_lineage_evaluation(
    *,
    archive_directory=DEFAULT_ARCHIVE_DIRECTORY,
    current_model=None,
    evaluation_suite=DEFAULT_EVALUATION_SUITE,
    output_directory=DEFAULT_OUTPUT_DIRECTORY,
    evaluation_rotation=0,
    standard_limit=None,
    head_to_head_limit=None,
    resume_directory=None,
    progress_callback=print,
):
    if current_model is None:
        current_model = verify_default_playable(DEFAULT_CURRENT_MODEL)
    artifacts, discovery_rows = discover_models(archive_directory, current_model)
    if resume_directory is None:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        run_directory = Path(output_directory) / timestamp
        run_directory.mkdir(parents=True, exist_ok=False)
        _write_csv(run_directory / "model_discovery.csv", DISCOVERY_FIELDS, discovery_rows)
        _write_csv(run_directory / "model_summary.csv", SUMMARY_FIELDS, ())
        _write_csv(run_directory / "head_to_head.csv", HEAD_TO_HEAD_FIELDS, ())
        _write_csv(run_directory / "game_details.csv", GAME_DETAIL_FIELDS, ())
        summary_rows = []
        game_details = []
    else:
        run_directory = Path(resume_directory).resolve()
        if not run_directory.is_dir():
            raise RuntimeError(f"Cannot resume: run directory does not exist: {run_directory}")
        saved_discovery_rows = _read_csv(run_directory / "model_discovery.csv", DISCOVERY_FIELDS)
        _validate_resume_discovery(saved_discovery_rows, discovery_rows)
        summary_rows = _read_csv(run_directory / "model_summary.csv", SUMMARY_FIELDS)
    current = next((artifact for artifact in artifacts if artifact.name == "current"), None)
    if current is None:
        raise RuntimeError(
            "The selected current model is missing, ambiguous, or invalid; "
            f"see {run_directory / 'model_discovery.csv'}"
        )

    all_entries = load_evaluation_manifest(evaluation_suite)
    run_config = _lineage_run_config(
        evaluation_suite,
        all_entries,
        evaluation_rotation=evaluation_rotation,
        standard_limit=standard_limit,
        head_to_head_limit=head_to_head_limit,
    )
    run_config_path = run_directory / RUN_CONFIG_FILENAME
    if resume_directory is None:
        run_config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    else:
        _validate_resume_config(run_config_path, run_config)
        game_details = _read_csv(run_directory / "game_details.csv", GAME_DETAIL_FIELDS)
        if any(
            evaluation_rules_protocol(row) != CURRENT_EVALUATION_RULES_PROTOCOL
            for row in game_details
        ):
            raise RuntimeError(
                "Cannot resume: game details contain a different evaluation rules protocol"
            )
        archived_names = {artifact.name for artifact in artifacts if artifact.name != "current"}
        for row in game_details:
            if (
                row["comparison"] == "head_to_head"
                and row["current_model"] == current.name
                and row["archived_model"] in archived_names
                and row.get("selection_mode") not in HEAD_TO_HEAD_SELECTION_MODES
            ):
                raise RuntimeError(
                    "Cannot resume: head-to-head details contain an unknown or missing "
                    f"selection mode {row.get('selection_mode')!r}"
                )

    entries = all_entries[:standard_limit]
    summaries_by_model = {row["model"]: row for row in summary_rows}
    for artifact in artifacts:
        existing_summary = summaries_by_model.get(artifact.name)
        existing_details = [
            row
            for row in game_details
            if row["comparison"] == "standard" and row.get("model") == artifact.name
        ]
        if (
            existing_summary is not None
            and (
                int(existing_summary["standard_evaluation_games"]) != len(entries)
                or existing_summary["model_hash"] != artifact.sha256
            )
        ) or (existing_details and not _standard_coverage_complete(existing_details, entries)):
            raise RuntimeError(
                f"Cannot resume: incomplete or incompatible standard results for {artifact.name}. "
                "Start a new run; the existing reports were left unchanged."
            )
        if existing_summary is not None and existing_details:
            if progress_callback is not None:
                progress_callback(
                    f"Resume: standard fixed evaluation already complete: {artifact.name}"
                )
            continue
        if progress_callback is not None:
            progress_callback(f"Standard fixed evaluation: {artifact.name}")
        failure_directory = run_directory / STANDARD_FAILURE_DIRECTORY / artifact.name
        with tempfile.TemporaryDirectory(dir=run_directory) as temporary:
            rows, failed_attempts, runtime = evaluate_standard_model(
                artifact,
                evaluation_suite,
                temporary,
                evaluation_rotation=evaluation_rotation,
                limit=standard_limit,
                progress_callback=None,
                failure_directory=failure_directory,
            )
        details = standard_game_details(artifact, rows, entries)
        # Failed attempts that later recovered are fine; every fixture must have
        # a result. Retained Fresh timeouts count toward coverage, not wins.
        if not _standard_coverage_complete(details, entries):
            completed = sum(_result_completed(row) for row in details)
            diagnostics = (
                f" Failure records: {failure_directory}."
                if any(failure_directory.glob("*/diagnostics.json"))
                else ""
            )
            raise RuntimeError(
                f"Standard evaluation incomplete for {artifact.name}: "
                f"{completed}/{len(entries)} completed fixture results, "
                f"{len(details)}/{len(entries)} recorded rows, "
                f"{failed_attempts} incomplete attempts; no summary was written for this model. "
                f"Check the fixture coverage before resuming {run_directory}.{diagnostics}"
            )
        # A stopped writer can leave only the details (or a summary from an older
        # writer). Re-run this model and replace its orphan output after validation.
        new_summary = summarize_standard(artifact, rows, runtime)
        summary_rows = [row for row in summary_rows if row["model"] != artifact.name]
        if existing_summary is not None:
            # Clear the old marker before replacing its details. If interrupted
            # again, resume sees only orphan details, not a mismatched pair.
            _write_csv(run_directory / "model_summary.csv", SUMMARY_FIELDS, summary_rows)
        summary_rows.append(new_summary)
        game_details = [
            row
            for row in game_details
            if row["comparison"] != "standard" or row.get("model") != artifact.name
        ]
        game_details.extend(details)
        _write_csv(run_directory / "game_details.csv", GAME_DETAIL_FIELDS, game_details)
        _write_csv(run_directory / "model_summary.csv", SUMMARY_FIELDS, summary_rows)

    head_to_head_entries = all_entries[:head_to_head_limit]
    expected_head_to_head_entries = {entry["name"]: entry for entry in head_to_head_entries}
    if len(expected_head_to_head_entries) != len(head_to_head_entries):
        raise RuntimeError("Evaluation state names must be unique for resumable head-to-head runs")
    head_to_head_rows = []
    turn_records = None
    for archived in (artifact for artifact in artifacts if artifact.name != "current"):
        for selection_mode in HEAD_TO_HEAD_SELECTION_MODES:
            existing_details = [
                row
                for row in game_details
                if row["comparison"] == "head_to_head"
                and row["archived_model"] == archived.name
                and row["current_model"] == current.name
                and row["selection_mode"] == selection_mode
            ]
            completed_states = _completed_head_to_head_states(
                existing_details,
                expected_head_to_head_entries,
                current.name,
                archived.name,
                selection_mode,
            )

            def save_completed_pair(pair_details):
                game_details.extend(pair_details)
                _write_csv(run_directory / "game_details.csv", GAME_DETAIL_FIELDS, game_details)

            if completed_states == expected_head_to_head_entries.keys():
                if progress_callback is not None:
                    progress_callback(
                        f"Resume: head-to-head {selection_mode} {archived.name} already complete"
                    )
                details = tuple(existing_details)
            else:
                if turn_records is None:
                    try:
                        turn_records = TurnRecords.from_run(run_directory, create=True)
                    except (OSError, ValueError) as error:
                        print(
                            f"Could not identify run for evaluation turn receipts: {error}",
                            file=sys.stderr,
                        )
                        turn_records = TurnRecords(run_directory / "turn_records", None)
                new_details = evaluate_head_to_head_pair(
                    current,
                    archived,
                    evaluation_suite,
                    selection_mode=selection_mode,
                    limit=head_to_head_limit,
                    skip_evaluation_states=completed_states,
                    progress_callback=progress_callback,
                    completed_pair_callback=save_completed_pair,
                    failure_directory=run_directory / FAILURE_DIRECTORY,
                    turn_records=turn_records,
                )
                details = tuple(existing_details) + new_details
            if len(details) != len(head_to_head_entries) * 2:
                raise RuntimeError(
                    f"Head-to-head {selection_mode} {archived.name} did not produce both mirrors "
                    "for every evaluation state"
                )
            head_to_head_rows.append(summarize_head_to_head(current, archived, details))
            _write_csv(
                run_directory / "head_to_head.csv",
                HEAD_TO_HEAD_FIELDS,
                head_to_head_rows,
            )

    return run_directory, artifacts, discovery_rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE_DIRECTORY)
    parser.add_argument(
        "--current-model",
        type=Path,
        help="Explicit current model (default: verified wide playable)",
    )
    parser.add_argument("--evaluation-suite", type=Path, default=DEFAULT_EVALUATION_SUITE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--evaluation-rotation", type=int, default=0)
    parser.add_argument(
        "--standard-limit",
        type=int,
        default=None,
        help="Limit fixed states per model for a smoke test (default: complete suite)",
    )
    parser.add_argument(
        "--head-to-head-limit",
        type=int,
        default=None,
        help="Limit fixed states per archive comparison for a smoke test (default: complete suite)",
    )
    parser.add_argument(
        "--resume-run",
        type=Path,
        default=None,
        help="Resume a timestamped output directory with the same models, suite and settings",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_directory, artifacts, discovery_rows = run_lineage_evaluation(
        archive_directory=args.archive,
        current_model=args.current_model,
        evaluation_suite=args.evaluation_suite,
        output_directory=args.output,
        evaluation_rotation=args.evaluation_rotation,
        standard_limit=args.standard_limit,
        head_to_head_limit=args.head_to_head_limit,
        resume_directory=args.resume_run,
    )
    ready = ", ".join(artifact.name for artifact in artifacts)
    unavailable = [row for row in discovery_rows if row["status"] != "ready"]
    print(f"Models evaluated: {ready}")
    for row in unavailable:
        print(f"Model {row['model']}: {row['status']} ({row['detail']})")
    standard_failures = run_directory / STANDARD_FAILURE_DIRECTORY
    if any(standard_failures.glob("*/*/diagnostics.json")):
        print(f"Captured standard evaluation failure records: {standard_failures}")
    failures, skipped = captured_failed_attempts(run_directory / FAILURE_DIRECTORY)
    if failures:
        print("Captured failed head-to-head attempts (includes retries and resumed runs):")
        for (mode, kind), count in failures.items():
            print(f"  {mode}: {kind.replace('_', ' ')}: {count}")
    if skipped:
        print(f"Skipped {skipped} unreadable or unrecognized failed-attempt records.")
    print(f"Results: {run_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
