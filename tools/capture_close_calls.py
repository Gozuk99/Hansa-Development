"""Capture close late-game decisions from trusted saves or a selected replay step."""

import argparse
from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict
from datetime import UTC, datetime
import hashlib
import json
import math
import re
from pathlib import Path
import pickle
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.observation_schema import observation_schema_metadata  # noqa: E402
from game.action_codec import DEFAULT_ACTION_CODEC  # noqa: E402
from game.action_schema import action_schema_metadata  # noqa: E402
from game.game_info import GAME_END_SCORE  # noqa: E402
from game.game_runner import configure_simulation_rules  # noqa: E402
from game.loaded_state_validation import validate_loaded_game  # noqa: E402
from game.persistence import (  # noqa: E402
    SAVE_FORMAT_VERSION,
    _deserialize_snapshot,
    _serialize_snapshot,
    load_game,
    save_game,
)
from game.turn_state import TurnPhase  # noqa: E402
from notation.export_base import export_base_game  # noqa: E402
from notation.htn import parse  # noqa: E402
from notation.played_archive import read_played_archive  # noqa: E402
from notation.replay import replay  # noqa: E402
from notation.review import ranked_action_values  # noqa: E402
from tools.review_evaluation import describe_choice, replay_record  # noqa: E402
from training.evaluation_records import (  # noqa: E402
    FORMAT as EVALUATION_RECORD_FORMAT,
    load_evaluation_record_with_digest,
)
from training.practice_overlap import verified_holdout, verify_practice_disjoint  # noqa: E402
from training.practice_positions import (  # noqa: E402
    PRACTICE_STAGES,
    RetiredPracticePositionError,
    message_neutral_position_key,
    retire_practice_position,
    save_close_call_practice,
    trusted_close_call_input,
)


def late_game_reasons(game, *, score_gap, city_gap, markers_remaining):
    """Use engine end-condition counters; don't estimate remaining turns."""
    if game.game_end or game.turn_phase is not TurnPhase.ACTIONS:
        return []
    board = game.selected_map
    reasons = []
    if GAME_END_SCORE - max(player.score for player in game.players) <= score_gap:
        reasons.append("near_score_limit")
    if board.max_full_cities - sum(city.city_is_full() for city in board.cities) <= city_gap:
        reasons.append("near_full_city_limit")
    if len(board.bonus_marker_pool) <= markers_remaining:
        reasons.append("near_marker_pool_exhaustion")
    return reasons


def candidate_record(game, model, *, top, max_q_gap, min_best_q, encoder=None):
    # Same legal alias grouping and raw mean-Q ranking as the replay reviewer.
    if game.game_end:
        return None

    if encoder is None:
        from ai.observation_encoder import ObservationEncoder

        encoder = ObservationEncoder()
    observation = encoder.build(game)
    legal = set(observation.legal_action_mask.nonzero().flatten().tolist())
    ranked, raw_q = ranked_action_values(game, model, observation=observation)
    indices = [index for group, _ in ranked for index in group]
    if len(indices) != len(legal) or set(indices) != legal:
        raise ValueError("Candidate groups do not cover legal actions exactly once")
    if not all(math.isfinite(raw_q[index]) for index in indices):
        raise ValueError("Model returned non-finite legal Q values")
    if len(ranked) < top:
        return None
    gap = ranked[0][1] - ranked[top - 1][1]
    if gap > max_q_gap or (min_best_q is not None and ranked[0][1] < min_best_q):
        return None
    candidates = []
    for rank, (group, score) in enumerate(ranked, 1):
        actions = []
        for index in group:
            action = DEFAULT_ACTION_CODEC.decode(index)
            actions.append(
                {
                    "index": index,
                    "type": type(action).__name__,
                    **asdict(action),
                    "raw_q": raw_q[index],
                }
            )
        candidates.append({"rank": rank, "mean_member_q": score, "actions": actions})
    return {"top_count": top, "top_q_gap": gap, "candidates": candidates}


def _read_capture_record(target, fingerprint):
    record_path = target / "capture.json"
    if target.is_symlink() or record_path.is_symlink() or not record_path.is_file():
        raise ValueError("Invalid existing capture record")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("state_payload_sha256") != fingerprint:
        raise ValueError("Existing capture does not match the position fingerprint")
    count = record.get("encounter_count", 1)
    if type(count) is not int or count < 1:
        raise ValueError("Invalid existing capture encounter count")
    return record_path, record, count


def _count_encounter(target, staging, fingerprint, incoming_payload):
    record_path, record, count = _read_capture_record(target, fingerprint)
    position = target / "position.hansa"
    if position.is_symlink() or not position.is_file():
        raise ValueError("Invalid existing capture position")
    if incoming_payload is not None:
        stored = json.loads(position.read_text(encoding="utf-8"))
        # Exact matches reuse the already verified incoming bytes.
        if not isinstance(stored, dict) or stored.get("payload") != incoming_payload:
            raise ValueError("Existing capture position does not match its verified payload")
    load_game(position, restore_ai_model=False, expected_payload_sha256=fingerprint)
    record["encounter_count"] = count + 1
    updated = staging / "capture.json"
    updated.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    updated.replace(record_path)


def _selected_capture(output, name):
    match = re.fullmatch(r"state-([0-9a-f]{64})", name)
    target = output / name
    position = target / "position.hansa"
    if not match or target.is_symlink() or position.is_symlink() or not position.is_file():
        raise ValueError("Choose a trusted state folder by name inside --output")
    fingerprint = match[1]
    _read_capture_record(target, fingerprint)
    game = load_game(position, restore_ai_model=False, expected_payload_sha256=fingerprint)
    return message_neutral_position_key(game), (target, fingerprint, None)


def _empty_saved_details():
    return {
        "by_map": Counter(),
        "by_player_count": Counter(),
        "by_late_game_reason": Counter(),
        "by_top_two_action_types": Counter(),
    }


def run(
    args,
    model,
    model_sha256,
    *,
    source_evaluation=None,
    ranked=None,
    known_positions=None,
    allow_new=True,
):
    """Consume at most max_inputs snapshots and add at most max_states total records."""
    if args.output.resolve().is_relative_to(ROOT / "training_data/generated/evaluation"):
        raise ValueError("Choose a separate output directory, not the fixed evaluation suite")
    args.output.mkdir(parents=True, exist_ok=True)
    stored = sum(p.is_dir() for p in args.output.glob("state-*"))
    summary = dict(
        examined=0,
        ineligible=0,
        not_close=0,
        duplicate=0,
        saved=0,
        invalid=0,
        cap_skipped=0,
    )
    saved_details = _empty_saved_details()
    saved_q_gaps = []
    reuse_known_positions = known_positions is not None or min(len(args.saves), args.max_inputs) > 1
    if known_positions is None:
        known_positions = {}
    selected_key = None
    match_capture = getattr(args, "match_capture", None)
    if match_capture is not None:
        selected_key, capture = _selected_capture(args.output, match_capture)
        known_positions[selected_key] = capture
    for source in args.saves[: args.max_inputs]:
        summary["examined"] += 1
        # Evaluate and publish the exact same bytes; never reopen a mutable source.
        with TemporaryDirectory(prefix=".capture-", dir=args.output) as directory:
            staging = Path(directory)
            position = staging / "position.hansa"
            try:
                shutil.copyfile(source, position)
                game = load_game(position, restore_ai_model=False)
                snapshot = json.loads(position.read_text(encoding="utf-8"))
                fingerprint = snapshot["metadata"]["payload_sha256"]
                target = args.output / f"state-{fingerprint}"
                reasons = late_game_reasons(
                    game,
                    score_gap=args.score_gap,
                    city_gap=args.city_gap,
                    markers_remaining=args.markers_remaining,
                )
                if not reasons:
                    summary["ineligible"] += 1
                    continue
                key = message_neutral_position_key(game) if selected_key is not None else None
                if key != selected_key or selected_key is None:
                    if target.exists() or target.is_symlink():
                        _count_encounter(target, staging, fingerprint, snapshot["payload"])
                        if reuse_known_positions:
                            known_positions.setdefault(
                                message_neutral_position_key(game),
                                (target, fingerprint, snapshot["payload"]),
                            )
                        summary["duplicate"] += 1
                        continue
                if key is None:
                    key = message_neutral_position_key(game)
                if key in known_positions:
                    first_target, first_fingerprint, first_payload = known_positions[key]
                    _count_encounter(first_target, staging, first_fingerprint, first_payload)
                    summary["duplicate"] += 1
                    continue
                if stored >= args.max_states:
                    summary["cap_skipped"] += 1
                    continue
                if not allow_new:
                    summary["archive_cap_skipped"] = summary.get("archive_cap_skipped", 0) + 1
                    continue
                ranking = (
                    ranked
                    if ranked is not None
                    else candidate_record(
                        game,
                        model,
                        top=args.top,
                        max_q_gap=args.max_q_gap,
                        min_best_q=args.min_best_q,
                    )
                )
                if ranking is None:
                    summary["not_close"] += 1
                    continue
                record = {
                    "capture_version": 1,
                    "discovered_at": datetime.now(UTC).isoformat(),
                    "encounter_count": 1,
                    "save_format_version": SAVE_FORMAT_VERSION,
                    **action_schema_metadata(),
                    **observation_schema_metadata(),
                    "state_payload_sha256": fingerprint,
                    "engine_revision": args.engine_revision,
                    "model_sha256": model_sha256,
                    "model_architecture": type(model).__name__,
                    "metric": "semantic_group_mean_raw_q",
                    "source_save": source.name,
                    "seed": game.seed,
                    "map": game.map_num,
                    "player_count": len(game.players),
                    "mission_cards": game.use_mission_cards,
                    "emperors_favour": game.use_emperors_favour,
                    "active_seat": game.active_player + 1,
                    "turn": game.turn_number,
                    "paid_actions_spent_this_turn": game.current_player.paid_actions_spent_this_turn,
                    "scores": [player.score for player in game.players],
                    "score_limit": GAME_END_SCORE,
                    "full_cities": sum(city.city_is_full() for city in game.selected_map.cities),
                    "city_limit": game.selected_map.max_full_cities,
                    "markers_remaining": len(game.selected_map.bonus_marker_pool),
                    "late_game_reasons": reasons,
                    "score_gap_limit": args.score_gap,
                    "city_gap_limit": args.city_gap,
                    "marker_limit": args.markers_remaining,
                    "max_q_gap": args.max_q_gap,
                    "min_best_q": args.min_best_q,
                    **ranking,
                }
                if source_evaluation is not None:
                    record["source_evaluation"] = source_evaluation
                (staging / "capture.json").write_text(
                    json.dumps(record, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                staging.rename(target)
                known_positions[key] = (target, fingerprint, snapshot["payload"])
            except (OSError, ValueError, RuntimeError) as error:
                print(f"{source.name}: {error}", file=sys.stderr)
                summary["invalid"] += 1
                continue
        stored += 1
        summary["saved"] += 1
        saved_q_gaps.append(record["top_q_gap"])
        saved_details["by_map"][record["map"]] += 1
        saved_details["by_player_count"][record["player_count"]] += 1
        saved_details["by_late_game_reason"].update(reasons)
        top_two_types = [
            "/".join(sorted({action["type"] for action in candidate["actions"]}))
            for candidate in record["candidates"][:2]
        ]
        saved_details["by_top_two_action_types"][" vs ".join(top_two_types)] += 1
    saved_details["average_top_q_gap"] = (
        math.fsum(saved_q_gaps) / len(saved_q_gaps) if saved_q_gaps else None
    )
    summary["saved_details"] = saved_details
    return summary


def _load_completed_evaluation(args):
    try:
        archive_sha, record, game = load_evaluation_record_with_digest(
            args.evaluation_record,
            restore_ai_model=False,
            expected_archive_sha256=getattr(args, "expected_archive_sha256", None),
        )
        completion_reason = record["completion_reason"]
        for field in ("action_trace", "scores", "winner_seats"):
            values = record[field]
            if not isinstance(values, list) or any(type(value) is not int for value in values):
                raise ValueError("Evaluation archive has invalid or missing fields")
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Evaluation archive has invalid or missing fields") from error
    if game.use_mission_cards:
        raise ValueError("Cannot capture evaluations with hidden Mission Cards")
    if completion_reason != "normal":
        raise ValueError("Close-call capture requires a completed evaluation")
    return archive_sha, record, game


def list_evaluation_steps(args):
    """List possible late-game positions without scoring or saving them."""
    _, record, game = _load_completed_evaluation(args)
    steps = []

    def inspect(step, state):
        if len(steps) >= args.max_inputs:
            return
        reasons = late_game_reasons(
            state,
            score_gap=args.score_gap,
            city_gap=args.city_gap,
            markers_remaining=args.markers_remaining,
        )
        if reasons:
            steps.append(
                {
                    "after_interactions": step,
                    "turn": state.turn_number,
                    "active_seat": state.active_player + 1,
                    "reasons": reasons,
                }
            )

    replay_record(record, game, emit=None, before_interaction=inspect)
    return steps


def scan_evaluations(args, model, *, keep=None, prefer_closest=False):
    """Score only verified replays, with a separate position budget for each."""
    from ai.observation_encoder import ObservationEncoder

    encoder = ObservationEncoder()
    summary = dict(
        archives_checked=0,
        archives_rejected=0,
        positions_scored=0,
        positions_skipped_at_limit=0,
        close_calls=0,
    )
    archives = []
    for path in dict.fromkeys(path.resolve() for path in args.evaluation_record):
        summary["archives_checked"] += 1
        row = {
            "archive": str(path),
            "positions_scored": 0,
            "positions_skipped_at_limit": 0,
            "close_calls": [],
        }
        archives.append(row)
        options = argparse.Namespace(**(vars(args) | {"evaluation_record": path}))

        def reasons_at(state):
            return late_game_reasons(
                state,
                score_gap=args.score_gap,
                city_gap=args.city_gap,
                markers_remaining=args.markers_remaining,
            )

        latest_steps = deque(maxlen=args.max_inputs) if prefer_closest else None
        eligible_count = 0

        def remember_late_step(step, state):
            nonlocal eligible_count
            if reasons_at(state):
                eligible_count += 1
                latest_steps.append(step)

        try:
            digest, record, game = _load_completed_evaluation(options)
            if prefer_closest:
                replay_record(
                    record,
                    deepcopy(game),
                    emit=None,
                    before_interaction=remember_late_step,
                )
            else:
                replay_record(record, deepcopy(game), emit=None)
        except (OSError, ValueError, RuntimeError, EOFError) as error:
            summary["archives_rejected"] += 1
            row["error"] = str(error)
            continue

        chosen_steps = set(latest_steps) if prefer_closest else None

        def inspect(step, state):
            if chosen_steps is not None and step not in chosen_steps:
                return
            reasons = reasons_at(state)
            if not reasons:
                return
            if row["positions_scored"] >= args.max_inputs:
                row["positions_skipped_at_limit"] += 1
                return
            row["positions_scored"] += 1
            close = candidate_record(
                state,
                model,
                top=args.top,
                max_q_gap=args.max_q_gap,
                min_best_q=args.min_best_q,
                encoder=encoder,
            )
            if close is not None:
                played_index = record["action_trace"][step]
                played = next(
                    (
                        action
                        | {
                            "rank": group["rank"],
                            "mean_member_q": group["mean_member_q"],
                        }
                        for group in close["candidates"]
                        for action in group["actions"]
                        if action["index"] == played_index
                    ),
                    None,
                )
                if keep is not None:
                    keep(path, digest, record, step, state, close)
                row["close_calls"].append(
                    {
                        "after_interactions": step,
                        "recorded_action_index": played_index,
                        "recorded_action": played,
                        "turn": state.turn_number,
                        "active_seat": state.active_player + 1,
                        "reasons": reasons,
                        "top_q_gap": close["top_q_gap"],
                        "top_candidates": close["candidates"][: args.top],
                    }
                )

        row["archive_sha256"] = digest
        row["recorded_result"] = {
            "final_scores": record["scores"],
            "winner_seats": record["winner_seats"],
        }
        replay_record(record, game, emit=None, before_interaction=inspect)
        if prefer_closest:
            row["positions_skipped_at_limit"] = eligible_count - row["positions_scored"]
        summary["positions_scored"] += row["positions_scored"]
        summary["positions_skipped_at_limit"] += row["positions_skipped_at_limit"]
        summary["close_calls"] += len(row["close_calls"])
    return {"summary": summary, "archives": archives}


def save_evaluation_close_calls(args, model, model_sha256):
    """Keep reviewed snapshots with the same validation and dedup as single captures."""
    output = ROOT / "training_output" / "review_only_close_calls"
    if output.resolve() != output:
        raise ValueError("Review-only output must not redirect to another directory")
    counters = Counter(saved=0, duplicate=0, invalid=0, cap_skipped=0)
    saved_details = _empty_saved_details()
    saved_q_gaps = []
    known_positions = {}
    max_new_per_archive = getattr(args, "max_new_per_archive", None)
    new_by_archive = Counter()
    if max_new_per_archive is not None:
        counters["archive_cap_skipped"] = 0
    prefer_closest = getattr(args, "prefer_closest", False)
    staged = []
    with TemporaryDirectory(prefix="hansa-capture-") as directory:

        def publish(position, source, ranked):
            try:
                options = argparse.Namespace(
                    **(vars(args) | {"saves": [position], "output": output})
                )
                result = run(
                    options,
                    model,
                    model_sha256,
                    source_evaluation=source,
                    ranked=ranked,
                    known_positions=known_positions,
                    allow_new=(
                        max_new_per_archive is None
                        or new_by_archive[source["archive_sha256"]] < max_new_per_archive
                    ),
                )
            except (OSError, ValueError, RuntimeError) as error:
                print(
                    f"{source['record']} step {source['after_interactions']}: {error}",
                    file=sys.stderr,
                )
                counters["invalid"] += 1
                return
            for key in counters:
                counters[key] += result.get(key, 0)
            if result["saved"]:
                if max_new_per_archive is not None:
                    new_by_archive[source["archive_sha256"]] += result["saved"]
                for key, counts in saved_details.items():
                    counts.update(result["saved_details"][key])
                saved_q_gaps.append(ranked["top_q_gap"])

        def keep(path, digest, record, step, state, ranked):
            source = {
                "record": path.name,
                "archive_sha256": digest,
                "start_sha256": record["start_sha256"],
                "after_interactions": step,
                "recorded_action_index": record["action_trace"][step],
            }
            try:
                folder = Path(directory)
                if prefer_closest:
                    folder = folder / str(len(staged))
                    folder.mkdir(exist_ok=True)
                position = save_game(state, folder / f"{path.name}-step-{step}.hansa")
            except (OSError, ValueError, RuntimeError) as error:
                print(f"{path.name} step {step}: {error}", file=sys.stderr)
                counters["invalid"] += 1
                return
            if prefer_closest:
                first, second = ranked["candidates"][:2]
                gap = first["mean_member_q"] - second["mean_member_q"]
                staged.append((gap, -step, position, source, ranked))
            else:
                publish(position, source, ranked)

        report = scan_evaluations(args, model, keep=keep, prefer_closest=prefer_closest)
        for _gap, _offset, position, source, ranked in sorted(staged, key=lambda hit: hit[:2]):
            publish(position, source, ranked)
    saved_details["average_top_q_gap"] = (
        math.fsum(saved_q_gaps) / len(saved_q_gaps) if saved_q_gaps else None
    )
    report["storage"] = {"directory": str(output), **counters}
    report["saved_details"] = saved_details
    return report


def capture_evaluation_step(args, model, model_sha256):
    """Verify the complete archive before extracting its one selected position."""
    source = args.evaluation_record
    archive_sha, record, game = _load_completed_evaluation(args)
    step = args.after_interactions
    if not 0 <= step < len(record["action_trace"]):
        raise ValueError("Choose a pre-action step before the final interaction has been applied")
    replay_record(record, deepcopy(game), emit=None)
    replay_record(record, game, step=step, emit=None)
    source_evaluation = {
        "record": source.name,
        "archive_sha256": archive_sha,
        "start_sha256": record["start_sha256"],
        "after_interactions": step,
        "recorded_action_index": record["action_trace"][step],
    }
    with TemporaryDirectory(prefix="hansa-capture-") as directory:
        position = save_game(game, Path(directory) / f"{source.name}-step-{step}.hansa")
        options = argparse.Namespace(**(vars(args) | {"saves": [position]}))
        return run(options, model, model_sha256, source_evaluation=source_evaluation)


def show_capture(folder):
    """Read one saved decision; reconstruct its move labels without a model."""
    match = re.fullmatch(r"state-([0-9a-f]{64})", folder.name)
    record_path, position = folder / "capture.json", folder / "position.hansa"
    if (
        not match
        or folder.is_symlink()
        or any(path.is_symlink() or not path.is_file() for path in (record_path, position))
    ):
        raise ValueError("Choose one trusted state folder with capture.json and position.hansa")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    fingerprint = match[1]
    if (
        not isinstance(record, dict)
        or record.get("capture_version") != 1
        or record.get("state_payload_sha256") != fingerprint
    ):
        raise ValueError("Capture details do not match the saved position")
    game = load_game(position, restore_ai_model=False, expected_payload_sha256=fingerprint)
    legal = game.ai_action_mask()

    def label(index):
        if type(index) is not int or not 0 <= index < len(legal) or not legal[index]:
            raise ValueError("Capture contains a move that is not legal in the saved position")
        text = describe_choice(game, index)
        return f"Move {index} (no readable label)" if text == f"Action {index}" else text

    reason_labels = {
        "near_score_limit": "near the score limit",
        "near_full_city_limit": "near the full-city limit",
        "near_marker_pool_exhaustion": "few bonus markers left",
    }
    try:
        count = record["top_count"]
        candidates = record["candidates"][:count]
        if count not in (2, 3) or len(candidates) != count:
            raise ValueError("Capture is missing its top moves")
        reasons = ", ".join(reason_labels[reason] for reason in record["late_game_reasons"])
        lines = [
            f"Map {game.map_num}, {len(game.players)} players, turn {game.turn_number}, "
            f"seat {game.active_player + 1}",
            f"Late game: {reasons}",
            f"Saved position SHA-256: {fingerprint}",
            f"Scoring model: {record['model_sha256'][:12]}",
            f"Gap across top {count} choices: {record['top_q_gap']:.3f} raw Q (not a percentage)",
        ]
        cutoff = record.get("max_q_gap")
        if type(cutoff) in (int, float) and 0 <= cutoff <= sys.float_info.max:
            lines.append(f"Capture cutoff for that gap: {cutoff:.3f} raw Q")
        for candidate in candidates:
            move = label(candidate["actions"][0]["index"])
            lines.append(f"{candidate['rank']}. {move} (mean Q {candidate['mean_member_q']:.3f})")
        source = record.get("source_evaluation", {})
        archive_sha = source.get("archive_sha256")
        if archive_sha is not None:
            if not re.fullmatch(r"[0-9a-f]{64}", archive_sha):
                raise ValueError("Capture has an invalid recorded archive hash")
            lines.append(f"Recorded archive SHA-256 (from capture): {archive_sha}")
        if "after_interactions" in source:
            offset = source["after_interactions"]
            if type(offset) is not int or offset < 0:
                raise ValueError("Capture has an invalid recorded replay offset")
            lines.append(f"Replay position (from capture): after {offset} interactions")
        played = source.get("recorded_action_index")
        if played is not None:
            lines.append(f"Move actually played: {label(played)}")
            lines.append(f"Recorded action index: {played}")
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise ValueError("Capture details are missing or invalid") from error
    return "\n".join(lines)


def capture_practice(args, inputs, model, model_sha256):
    summary = dict(
        examined=0,
        positions_scored=0,
        ineligible=0,
        not_close=0,
        duplicate=0,
        retired=0,
        saved=0,
    )
    seen = set()
    for game, document in inputs:
        if summary["saved"] >= args.max_states:
            break
        summary["examined"] += 1
        reasons = late_game_reasons(
            game,
            score_gap=args.score_gap,
            city_gap=args.city_gap,
            markers_remaining=args.markers_remaining,
        )
        selected_stage = args.practice_stage or document.get("practice", {}).get("stage")
        if not reasons and selected_stage is None:
            summary["ineligible"] += 1
            continue
        key = message_neutral_position_key(game)
        if key in seen:
            summary["duplicate"] += 1
            continue
        seen.add(key)
        summary["positions_scored"] += 1
        ranking = candidate_record(
            game,
            model,
            top=args.top,
            max_q_gap=args.max_q_gap,
            min_best_q=args.min_best_q,
        )
        if ranking is None:
            summary["not_close"] += 1
            continue
        stage = selected_stage or "late"
        try:
            _, created = save_close_call_practice(
                game,
                document,
                stage=stage,
                discovery={
                    "engine_revision": args.engine_revision,
                    "model_sha256": model_sha256,
                    "max_q_gap": args.max_q_gap,
                    "late_game_reasons": reasons,
                    **ranking,
                },
            )
        except RetiredPracticePositionError:
            summary["retired"] += 1
            continue
        summary["saved" if created else "duplicate"] += 1
    summary["inputs_skipped_at_input_limit"] = len(args.saves) - len(inputs)
    summary["loaded_inputs_skipped_at_save_limit"] = len(inputs) - summary["examined"]
    return summary


def human_import_positions(args):
    """Verify complete, explicitly attested human HTN before any model scoring."""
    missions = None
    if args.missions is not None:
        missions = json.loads(args.missions.read_text(encoding="utf-8"))
        if not isinstance(missions, dict):
            raise ValueError("Mission mapping must be a confirmed JSON object")
    positions = []
    source_count = 0
    eligible_count = 0
    skipped_rule_states = 0
    seen_sources = set()
    held_out, _ = verified_holdout(args.held_out_suite)
    for requested in args.trusted_human_htn:
        path = requested.absolute()
        if any(part.is_symlink() for part in (path, *path.parents)):
            raise ValueError("Human imports must use unlinked paths")
        path = path.resolve(strict=True)
        if (
            path.suffix.lower() != ".htn"
            or path.is_relative_to(ROOT / "training_output")
            or path.is_relative_to(ROOT / "training_data/generated/evaluation")
        ):
            raise ValueError(f"{path.name}: choose an imported human HTN, not training/evaluation")
        with path.open("rb") as stream:
            raw = stream.read(256 * 1024 + 1)
        if len(raw) > 256 * 1024:
            raise ValueError(f"{path.name}: HTN exceeds the import limit")
        digest = hashlib.sha256(raw).hexdigest()
        record = parse(raw.decode("utf-8-sig"))
        if record.profile is not None:
            raise ValueError("Experimental HTN profiles cannot provide training practice states")
        replay_rules = {}
        setup_seed = None
        archive_identity = None
        archive_root = path.parent.parent.parent
        if (
            archive_root.name == "played_games"
            and path.parent.parent.name in ("map1", "map2", "map3")
            and path.parent.name in ("3p", "4p", "5p")
        ):
            # A known desktop archive has stronger provenance than external
            # notation. Never accept its AI turns via a human attestation.
            archive_identity, text, record, indexed, humans, tiles = read_played_archive(
                path,
                archive_root.parent,
                raw=raw,
                max_sidecar_bytes=4 * 1024 * 1024,
            )
            if humans != set(range(1, indexed.num_players + 1)):
                raise ValueError("The recorded desktop game is not entirely human-played")
            if export_base_game(indexed, initial_favours=tiles) != text:
                raise ValueError("The desktop archive does not reproduce its imported HTN")
            replay_rules = {
                "explicit_bonus_end_turn": indexed.explicit_bonus_end_turn,
                "britannia_rules_version": indexed.britannia_rules_version,
                "green_city_tribute_rules_version": indexed.green_city_tribute_rules_version,
            }
            setup_seed = indexed.seed
            if (indexed.map_num, indexed.num_players, setup_seed) in held_out:
                raise ValueError("The indexed human game belongs to held-out evaluation")
        else:
            companion = path.with_suffix(".json")
            if companion.is_symlink():
                raise ValueError("Cannot verify linked HTN provenance")
            if companion.is_file():
                with companion.open("rb") as stream:
                    payload = stream.read(4 * 1024 * 1024 + 1)
                if len(payload) > 4 * 1024 * 1024:
                    raise ValueError("HTN provenance exceeds the limit")
                try:
                    metadata = json.loads(payload)
                except (UnicodeError, ValueError):
                    metadata = None  # Unrelated malformed JSON is not evidence of origin.
                if isinstance(metadata, dict):
                    if metadata.get("format") in (
                        "hansa-played-game-v1",
                        "hansa-played-game-v2",
                    ):
                        # A known copied archive must retain its verified path/identity.
                        # An attestation cannot override contradictory or damaged provenance.
                        raise ValueError(
                            "Known played-game provenance requires its canonical archive"
                        )
                    if (
                        metadata.get("format") == EVALUATION_RECORD_FORMAT
                        or "source_evaluation" in metadata
                        or (
                            isinstance(metadata.get("metadata"), dict)
                            and "source_evaluation" in metadata["metadata"]
                        )
                    ):
                        raise ValueError("Evaluation provenance cannot provide human captures")
        source_key = (digest, archive_identity)
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)
        source_count += 1

        latest = deque(maxlen=args.max_inputs)
        item_number = 0
        start_seat = int(record.headers.get("StartSeat", "1"))

        def before_item(game, item):
            nonlocal eligible_count, item_number, skipped_rule_states
            item_number += 1
            reasons = late_game_reasons(
                game,
                score_gap=args.score_gap,
                city_gap=args.city_gap,
                markers_remaining=args.markers_remaining,
            )
            if not reasons:
                return
            active_seat = (game.active_player + start_seat - 1) % len(game.players) + 1
            if active_seat != item.seat:
                raise ValueError("Imported item does not identify the active human seat")
            eligible_count += 1
            copied = deepcopy(game)
            try:
                configure_simulation_rules(
                    copied,
                    explicit_bonus_end_turn=True,
                    britannia_rules_version=1,
                    green_city_tribute_rules_version=1,
                )
            except ValueError:
                # A midturn under historical rules may not safely convert for training.
                skipped_rule_states += 1
                return
            # Imported HTN has no original controller RNG; match the native
            # loader's explicit unknown field before snapshotting.
            copied._saved_controller_rng_state = None
            provenance = {
                "kind": "trusted_imported_human_htn",
                "file": path.name,
                "htn_sha256": digest,
                "source_setup_seed": setup_seed,
                "source_archive_id": archive_identity,
                "reconstructed_replay_seed": copied.seed,
                "turn": item.turn,
                "seat": active_seat,
                "item_number": item_number,
                "line": item.line,
                "column": item.column,
                "human_item": item.text,
            }
            latest.append((copied, provenance, reasons))

        result = replay(record, missions=missions, before_item=before_item, **replay_rules)
        if not result.game.game_end:
            raise ValueError(f"{path.name}: a completed human game is required")
        # Native unpickling normalizes incidental replay-graph memo references.
        # Normalize only the retained, verified pre-item states before ranking.
        for copied, provenance, reasons in latest:
            state = _deserialize_snapshot(_serialize_snapshot(copied, None))
            normalized = state["game"]
            normalized._saved_controller_rng_state = state.get("controller_rng_state")
            validate_loaded_game(normalized)
            if (
                normalized.get_legal_actions() != copied.get_legal_actions()
                or normalized.projected_scores() != copied.projected_scores()
                or normalized.rng.getstate() != copied.rng.getstate()
            ):
                raise ValueError("Native normalization changed a human capture")
            positions.append((normalized, provenance, reasons))
    verify_practice_disjoint([game for game, _, _ in positions], held_out=held_out)
    return positions, {
        "human_games_verified": source_count,
        "late_positions": eligible_count,
        "positions_skipped_at_limit": eligible_count - skipped_rule_states - len(positions),
        "incompatible_legacy_positions": skipped_rule_states,
    }


def save_human_close_calls(args, positions, model, model_sha256, summary):
    """Rank verified human positions once, then publish closest new examples."""
    summary.update(positions_scored=0, duplicate=0, not_close=0, retired=0, saved=0)
    seen = set()
    ranked_positions = []
    for game, provenance, reasons in positions:
        key = message_neutral_position_key(game)
        if key in seen:
            summary["duplicate"] += 1
            continue
        seen.add(key)
        summary["positions_scored"] += 1
        ranking = candidate_record(
            game,
            model,
            top=args.top,
            max_q_gap=args.max_q_gap,
            min_best_q=args.min_best_q,
        )
        if ranking is None:
            summary["not_close"] += 1
            continue
        ranked_positions.append(
            (
                ranking["top_q_gap"],
                -provenance["item_number"],
                game,
                provenance,
                reasons,
                ranking,
            )
        )
    with TemporaryDirectory(prefix="hansa-human-capture-") as directory:
        for _, _, game, provenance, reasons, ranking in sorted(
            ranked_positions, key=lambda item: item[:2]
        ):
            if summary["saved"] >= args.max_states:
                break
            snapshot = save_game(game, Path(directory) / "position.hansa")
            document = json.loads(snapshot.read_text(encoding="utf-8"))
            restored = load_game(
                snapshot,
                restore_ai_model=False,
                expected_payload_sha256=document["metadata"]["payload_sha256"],
            )
            if (
                message_neutral_position_key(restored) != message_neutral_position_key(game)
                or restored.get_legal_actions() != game.get_legal_actions()
                or restored.projected_scores() != game.projected_scores()
                or restored.rng.getstate() != game.rng.getstate()
            ):
                raise ValueError("Human capture did not survive native save/load")
            document["source_human_htn"] = provenance
            try:
                _, created = save_close_call_practice(
                    restored,
                    document,
                    stage="late",
                    discovery={
                        "source_human_htn": provenance,
                        "engine_revision": args.engine_revision,
                        "model_sha256": model_sha256,
                        "late_game_reasons": reasons,
                        "max_q_gap": args.max_q_gap,
                        **ranking,
                    },
                )
            except RetiredPracticePositionError:
                summary["retired"] += 1
                continue
            summary["saved" if created else "duplicate"] += 1
    return summary


def _capture_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("saves", nargs="*", type=Path)
    parser.add_argument(
        "--trusted-human-htn",
        action="append",
        type=Path,
        help="Import a complete HTN you attest was played entirely by humans",
    )
    parser.add_argument("--missions", type=Path, help="Confirmed mission ID mapping for imports")
    parser.add_argument(
        "--evaluation-record",
        type=Path,
        action="append",
        help="Trusted local evaluation archive",
    )
    parser.add_argument(
        "--after-interactions",
        type=int,
        help="Replay N interactions; capture before N+1",
    )
    parser.add_argument(
        "--expected-archive-sha256",
        help="Optional archive hash printed by --list-close-steps",
    )
    listing = parser.add_mutually_exclusive_group()
    listing.add_argument("--list-late-steps", action="store_true")
    listing.add_argument("--list-close-steps", action="store_true")
    listing.add_argument("--save-close-steps", action="store_true")
    parser.add_argument(
        "--prefer-closest",
        action="store_true",
        help="Score the latest eligible steps first and save the smallest top-two gaps",
    )
    listing.add_argument("--show-capture", type=Path, help="Read one trusted saved capture folder")
    listing.add_argument("--retire-practice", type=Path, help="Retire one active practice save")
    parser.add_argument(
        "--trusted-non-eval-practice",
        action="store_true",
        help="Collect from explicitly chosen trusted .hansa positions known not to come from eval",
    )
    parser.add_argument("--practice-stage", choices=PRACTICE_STAGES)
    parser.add_argument("--held-out-suite", type=Path, action="append", default=[])
    parser.add_argument("--max-archives", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--match-capture",
        help="Count matching copies against one trusted state folder in --output",
    )
    parser.add_argument("--trusted-mature-model", type=Path)
    parser.add_argument("--engine-revision", help="Exact checked-out Git commit SHA")
    parser.add_argument("--max-q-gap", type=float)
    parser.add_argument("--top", choices=(2, 3), default=2, type=int)
    parser.add_argument("--min-best-q", type=float)
    parser.add_argument("--score-gap", type=int, default=4)
    parser.add_argument("--city-gap", type=int, default=1)
    parser.add_argument("--markers-remaining", type=int, default=2)
    parser.add_argument(
        "--max-inputs",
        type=int,
        default=50,
        help="Max local position files to open, or max eligible positions to score per "
        "evaluation archive with --list-close-steps",
    )
    parser.add_argument(
        "--max-states",
        type=int,
        default=20,
        help="Max captures in the output directory, or max new practice positions",
    )
    parser.add_argument(
        "--max-new-per-archive",
        type=int,
        help="Max new review captures per exact source archive in this invocation",
    )
    return parser


def _load_mature_model(path):
    from ai.ai_model import HansaNN

    with path.open("rb") as source:
        model_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        model = HansaNN()
        model.load_model(source)
        model.eval()
    return model, model_sha256


def main(argv=None):
    parser = _capture_parser()
    args = parser.parse_args(argv)
    if args.trusted_human_htn:
        if (
            args.saves
            or args.evaluation_record
            or args.output
            or args.match_capture
            or args.after_interactions is not None
            or args.expected_archive_sha256 is not None
            or args.trusted_non_eval_practice
            or args.practice_stage
            or args.show_capture
            or args.retire_practice
            or args.list_late_steps
            or args.list_close_steps
            or args.save_close_steps
            or args.prefer_closest
            or args.max_new_per_archive is not None
        ):
            parser.error("Human HTN import is a separate capture source")
        if not 1 <= len(args.trusted_human_htn) <= args.max_archives:
            parser.error("Choose a bounded number of imported human games")
        if args.max_inputs < 1 or args.max_states < 1:
            parser.error("input and save caps must be positive")
        if min(args.score_gap, args.city_gap, args.markers_remaining) < 0:
            parser.error("late-game gap limits must be nonnegative")
        if args.trusted_mature_model is None or args.max_q_gap is None:
            parser.error("Human captures require --trusted-mature-model and --max-q-gap")
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", args.engine_revision or ""):
            parser.error("Human captures require --engine-revision with a full Git commit SHA")
        if not math.isfinite(args.max_q_gap) or args.max_q_gap < 0:
            parser.error("--max-q-gap must be finite and nonnegative")
        if args.min_best_q is not None and not math.isfinite(args.min_best_q):
            parser.error("--min-best-q must be finite")
        try:
            positions, report = human_import_positions(args)
            model, model_sha256 = _load_mature_model(args.trusted_mature_model)
            print(
                json.dumps(
                    save_human_close_calls(args, positions, model, model_sha256, report),
                    sort_keys=True,
                )
            )
        except (
            OSError,
            ValueError,
            RuntimeError,
            EOFError,
            pickle.UnpicklingError,
        ) as error:
            parser.exit(1, f"Human capture stopped: {error}\n")
        return 0
    if args.missions is not None:
        parser.error("--missions requires --trusted-human-htn")
    if not (
        args.show_capture or args.retire_practice or args.list_late_steps or args.list_close_steps
    ):
        parser.error("New close-call captures require --trusted-human-htn")
    if args.max_new_per_archive is not None and (
        args.max_new_per_archive < 1 or not args.save_close_steps
    ):
        parser.error("--max-new-per-archive requires --save-close-steps and a positive cap")
    if args.prefer_closest and not args.save_close_steps:
        parser.error("--prefer-closest requires --save-close-steps")
    if args.retire_practice is not None:
        if (
            args.saves
            or args.trusted_non_eval_practice
            or any(
                value is not None
                for value in (
                    args.output,
                    args.evaluation_record,
                    args.after_interactions,
                    args.expected_archive_sha256,
                    args.trusted_mature_model,
                    args.engine_revision,
                    args.max_q_gap,
                    args.min_best_q,
                    args.match_capture,
                    args.practice_stage,
                )
            )
            or args.held_out_suite
        ):
            parser.error("--retire-practice takes only one active practice path")
        try:
            print(f"Retired: {retire_practice_position(args.retire_practice)}")
        except (OSError, ValueError) as error:
            parser.exit(1, f"Could not retire practice position: {error}\n")
        return 0
    if args.trusted_non_eval_practice:
        if (
            not args.saves
            or args.evaluation_record
            or args.after_interactions is not None
            or args.expected_archive_sha256 is not None
            or args.output is not None
            or args.match_capture is not None
            or args.list_late_steps
            or args.list_close_steps
            or args.save_close_steps
            or args.show_capture is not None
        ):
            parser.error(
                "--trusted-non-eval-practice takes trusted saves only, not eval or --output"
            )
    elif args.practice_stage or args.held_out_suite:
        parser.error("--practice-stage and --held-out-suite require --trusted-non-eval-practice")
    if args.match_capture is not None and (
        args.show_capture is not None
        or args.list_late_steps
        or args.list_close_steps
        or args.save_close_steps
    ):
        parser.error("--match-capture is only for saving or counting captures")
    if args.show_capture is not None:
        if args.saves or any(
            value is not None
            for value in (
                args.evaluation_record,
                args.after_interactions,
                args.expected_archive_sha256,
                args.output,
                args.trusted_mature_model,
                args.engine_revision,
                args.max_q_gap,
                args.min_best_q,
            )
        ):
            parser.error("--show-capture takes only a trusted capture folder")
        try:
            print(show_capture(args.show_capture))
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f"Could not show capture: {error}\n")
        return 0
    if min(args.score_gap, args.city_gap, args.markers_remaining) < 0:
        parser.error("late-game gap limits must be nonnegative")
    if args.max_inputs < 1 or args.max_states < 1:
        parser.error("input and dataset caps must be positive")

    if args.expected_archive_sha256 is not None:
        if (
            not args.evaluation_record
            or args.after_interactions is None
            or args.list_late_steps
            or args.list_close_steps
            or args.save_close_steps
        ):
            parser.error("--expected-archive-sha256 is only for capturing a selected replay step")
        if not re.fullmatch(r"[0-9a-f]{64}", args.expected_archive_sha256):
            parser.error("--expected-archive-sha256 must be a SHA-256 digest")

    scan = args.list_close_steps or args.save_close_steps
    if scan:
        if not args.evaluation_record or args.saves or args.after_interactions is not None:
            parser.error("Close-call scans need evaluation archives, not saves or a chosen step")
        if args.output is not None:
            parser.error("Omit --output: listing writes nothing and batch saving is review-only")
        if args.trusted_mature_model is None or args.max_q_gap is None:
            parser.error("Close-call scans need --trusted-mature-model and --max-q-gap")
        if not 1 <= len(args.evaluation_record) <= args.max_archives:
            parser.error("Choose no more than --max-archives evaluation archives")
    elif args.evaluation_record:
        if len(args.evaluation_record) != 1:
            parser.error("Only close-call scans support more than one archive")
        args.evaluation_record = args.evaluation_record[0]

    if args.list_late_steps:
        if args.evaluation_record is None or args.saves or args.after_interactions is not None:
            parser.error("--list-late-steps needs an evaluation record, not a selected step")
        try:
            steps = list_evaluation_steps(args)
        except (OSError, ValueError, RuntimeError, EOFError) as error:
            parser.exit(1, f"Replay stopped: {error}\n")
        print(json.dumps(steps, indent=2))
        return 0
    if not scan:
        required = args.trusted_mature_model, args.engine_revision, args.max_q_gap
        if any(value is None for value in required) or (
            args.output is None and not args.trusted_non_eval_practice
        ):
            parser.error(
                "Capture requires --output, --trusted-mature-model, --engine-revision and --max-q-gap"
            )
        if args.evaluation_record is None:
            if not args.saves or args.after_interactions is not None:
                parser.error(
                    "Supply trusted saves or --evaluation-record with --after-interactions"
                )
        elif args.saves or args.after_interactions is None:
            parser.error(
                "--evaluation-record requires --after-interactions and no saved-game inputs"
            )
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", args.engine_revision):
            parser.error("--engine-revision must be a full Git commit SHA")
    if args.save_close_steps and not re.fullmatch(
        r"[0-9a-f]{40}|[0-9a-f]{64}", args.engine_revision or ""
    ):
        parser.error("--save-close-steps needs --engine-revision with a full Git commit SHA")
    if not math.isfinite(args.max_q_gap) or args.max_q_gap < 0:
        parser.error("--max-q-gap must be finite and nonnegative")
    if args.min_best_q is not None and not math.isfinite(args.min_best_q):
        parser.error("--min-best-q must be finite")
    try:
        if args.trusted_non_eval_practice:
            inputs = [trusted_close_call_input(path) for path in args.saves[: args.max_inputs]]
            verify_practice_disjoint([game for game, _ in inputs], args.held_out_suite)
        # Keep the same file open for hashing and loading across path replacements.
        model, model_sha256 = _load_mature_model(args.trusted_mature_model)
        if args.trusted_non_eval_practice:
            print(json.dumps(capture_practice(args, inputs, model, model_sha256), sort_keys=True))
            return 0
        if scan:
            report = (
                save_evaluation_close_calls(args, model, model_sha256)
                if args.save_close_steps
                else scan_evaluations(args, model)
            )
            print(json.dumps(report, indent=2, allow_nan=False))
            return int(
                bool(
                    report["summary"]["archives_rejected"]
                    or report.get("storage", {}).get("invalid")
                )
            )
        collector = capture_evaluation_step if args.evaluation_record else run
        summary = collector(args, model, model_sha256)
    except (
        OSError,
        ValueError,
        RuntimeError,
        EOFError,
        pickle.UnpicklingError,
    ) as error:
        parser.exit(1, f"Capture stopped: {error}\n")
    print(json.dumps(summary, sort_keys=True))
    return int(summary["invalid"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
