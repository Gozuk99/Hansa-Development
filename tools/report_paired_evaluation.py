"""Report score margin and score-based rank from saved lineage games.

This analyzes one opponent and selection mode; it never runs a game. Each
winning seat receives an equal share of one game win; mirrors count equally. A tied
final score receives the midrank, regardless of game-rule victory tiebreakers.
Only complete mirrored pairs count toward performance metrics, including game
length. Incomplete pairs are counted once by their recorded reasons, not by
failed attempts. Timeout lengths are reported separately. Lengths are engine interactions,
not turns or paid actions. The report separates scores by map and player count,
and compares both models at each seat position. Each complete mirror pair gives
one result per model at every occupied seat; shared winners split win credit.
The win-share interval resamples whole paired results, by map/player count,
clustering shared state seeds. It is descriptive, not a promotion decision.
Use --holdout-manifest to verify planned coverage,
bind results to the lineage suite fingerprint, check the writer's seat and retry
seeds, and suppress metrics for an incomplete holdout. This checks disjointness
from v11 monitoring, not exposure
to training or prior tuning; lock the suite before selecting the candidate.

Example:
    python tools/report_paired_evaluation.py game_details.csv --archive v9 --mode T0
"""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from random import Random
from statistics import mean, median
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.evaluation_suite import (
    HISTORICAL_EVALUATION_RULES_PROTOCOL,
    evaluation_rules_protocol,  # noqa: E402
    EVALUATION_STRATA,
    active_evaluation_entries,
    matches_lineage_mirrors,
    suite_fingerprint,
)
from tools.evaluation_turns import TurnRecords  # noqa: E402


def _suite_identity(manifest):
    entries = active_evaluation_entries(json.loads(manifest.read_text(encoding="utf-8")))
    fingerprint, saves = suite_fingerprint(manifest.resolve().parent, entries)
    return entries, fingerprint, {entry["seed"] for entry in entries}, saves


def holdout_plan(manifest, monitoring_manifest, run_config):
    """Verify the planned suite's coverage, disjointness, and recorded fingerprint."""
    entries, fingerprint, seeds, game_hashes = _suite_identity(manifest)
    if any(entry.get("scenario") == "endgame" for entry in entries):
        raise ValueError("Use the locked endgame report for synthetic endgame positions")
    monitoring, _, monitor_seeds, monitor_games = _suite_identity(monitoring_manifest)
    if not monitoring or seeds & monitor_seeds or game_hashes & monitor_games:
        raise ValueError("Holdout must be disjoint from the monitoring suite in seeds and saves")
    expected = {entry["name"]: entry for entry in entries}
    if not len(entries) == len(expected) == len(seeds) == len(game_hashes):
        raise ValueError("Holdout must not reuse fixture names, seeds or saves")
    strata = {(entry["map_num"], entry["player_count"]) for entry in entries}
    if strata != set(EVALUATION_STRATA):
        raise ValueError("Holdout must cover all nine map/player-count combinations")
    config = json.loads(run_config.read_text(encoding="utf-8"))
    evaluation_rules_protocol(config)
    if config.get("evaluation_suite_sha256") != fingerprint or "head_to_head_limit" not in config:
        raise ValueError("Lineage run does not identify the exact holdout suite")
    if config["head_to_head_limit"] is not None:
        raise ValueError("A limited head-to-head run cannot verify holdout coverage")
    return expected


def _interaction_count(row):
    value = row.get("action_count")
    if value in (None, ""):
        return None
    count = int(value)
    if count < 0:
        raise ValueError("The interaction count cannot be negative")
    return count


def _length_summary(lengths, *, show_statistics=True):
    return {
        "games_with_recorded_length": len(lengths),
        "mean_interactions": mean(lengths) if lengths and show_statistics else None,
        "median_interactions": median(lengths) if lengths and show_statistics else None,
        "max_interactions": max(lengths) if lengths and show_statistics else None,
    }


_COMPLETED_END_CONDITIONS = {"20_points", "bonus_markers_exhausted", "full_cities"}
_INCOMPLETE_REASONS = {"action_limit", "engine_dead_end", "no_replacement_route"}


def _incomplete_reasons(pair):
    reasons = {"missing_mirror"} if len(pair) == 1 else set()
    for row in pair:
        reason = row["completion_reason"]
        if reason in _INCOMPLETE_REASONS:
            reasons.add(reason)
            continue
        conditions = reason.split("+") if reason else ()
        if reason != "normal" and (
            not conditions
            or len(conditions) != len(set(conditions))
            or not _COMPLETED_END_CONDITIONS.issuperset(conditions)
        ):
            reasons.add("unknown")
            continue
        try:
            winners = json.loads(row["winner_players"])
        except (KeyError, TypeError, ValueError):
            winners = None
        if not winners:
            reasons.add("unknown")
    return tuple(sorted(reasons))


def _turn_summary(turns, *, show_statistics=True):
    handoffs = [end - start for start, end, _ in turns]
    terminal_inclusive = [end - start + terminal for start, end, terminal in turns]
    visible = bool(turns) and show_statistics
    return {
        "games_with_recorded_turns": len(turns),
        "mean_completed_handoffs": mean(handoffs) if visible else None,
        "median_completed_handoffs": median(handoffs) if visible else None,
        "max_completed_handoffs": max(handoffs) if visible else None,
        "terminal_turns": sum(terminal for _, _, terminal in turns) if visible else None,
        "mean_turns_including_terminal": mean(terminal_inclusive) if visible else None,
        "median_turns_including_terminal": median(terminal_inclusive) if visible else None,
        "max_turns_including_terminal": max(terminal_inclusive) if visible else None,
    }


def _win_share_interval(strata):
    """95% percentile interval for paired wins, resampling seed clusters."""
    if not strata or any(len(clusters) < 2 or None in clusters for clusters in strata.values()):
        return None
    groups = [
        [(sum(sorted(shares)), len(shares)) for _, shares in sorted(clusters.items())]
        for _, clusters in sorted(strata.items())
    ]
    sizes = [sum(count for _, count in group) for group in groups]
    total = sum(sizes)
    rng = Random(0)
    samples = []
    for _ in range(4000):
        weighted = 0.0
        for group, size in zip(groups, sizes, strict=True):
            drawn = rng.choices(group, k=len(group))
            weighted += size * sum(wins for wins, _ in drawn) / sum(count for _, count in drawn)
        samples.append(weighted / total)
    samples.sort()
    # A constant resampling distribution cannot support an uncertainty estimate.
    if isclose(samples[0], samples[-1], rel_tol=0.0, abs_tol=1e-12):
        return None
    # Nearest-rank 2.5th and 97.5th percentiles of 4,000 draws.
    tail = len(samples) // 40
    return [samples[tail - 1], samples[-tail - 1]]


def _seed_cluster(value):
    try:
        return int(value) if isinstance(value, str) or type(value) is int else None
    except ValueError:
        return None


def report(rows, archive, mode, *, expected=None, turn_records=None, rules_protocol=None):
    """Summarize paired observations, weighting each starting position equally."""
    by_state = {}
    current_models = set()
    protocols = set()
    for row in rows:
        if (row["comparison"], row["selection_mode"], row["archived_model"]) != (
            "head_to_head",
            mode,
            archive,
        ):
            continue
        protocols.add(evaluation_rules_protocol(row))
        state = row["evaluation_state"]
        current_models.add(row["current_model"])
        by_state.setdefault(state, []).append(row)
    if not by_state and expected is None:
        raise ValueError(f"No {mode} head-to-head results for archive {archive!r}")

    if len(protocols) > 1 or (rules_protocol is not None and protocols - {rules_protocol}):
        raise ValueError("Selected results use different evaluation rules protocols")
    protocol = next(iter(protocols), rules_protocol or HISTORICAL_EVALUATION_RULES_PROTOCOL)
    if len(current_models) > 1 or any(not name for name in current_models):
        raise ValueError("Selected rows must identify one current model")
    missing = sorted(expected.keys() - by_state.keys()) if expected is not None else []
    margins, ranks, incomplete = [], [], []
    completed_lengths, timeout_lengths, win_shares = [], [], []
    completed_turns, timeout_turns = [], []
    groups = {}
    win_share_clusters = {}
    seat_samples = {}
    by_reason = {("not_recorded",): missing} if missing else {}
    for entry in (expected or {}).values():
        key = (entry["map_num"], entry["player_count"])
        group = groups.setdefault(key, {"expected": 0, "recorded": 0, "margins": []})
        group["expected"] += 1
    for state, pair in by_state.items():
        if expected is not None:
            if state not in expected:
                raise ValueError(f"{state}: not in the holdout manifest")
            if not matches_lineage_mirrors(
                pair, expected[state], pair[0]["current_model"], archive
            ):
                raise ValueError(
                    f"{state}: result does not match its holdout fixture and writer's seat/retry seeds"
                )
        key = (int(pair[0]["map"]), int(pair[0]["player_count"]))
        group = groups.setdefault(key, {"expected": 0, "recorded": 0, "margins": []})
        group["recorded"] += 1
        for row in pair:
            if row["completion_reason"] == "action_limit":
                length = _interaction_count(row)
                if length is not None:
                    timeout_lengths.append(length)
        if len(pair) == 1:
            incomplete.append(state)
            by_reason.setdefault(_incomplete_reasons(pair), []).append(state)
            continue
        if len(pair) != 2 or any(
            pair[0][field] != pair[1][field]
            for field in ("state_seed", "action_seed", "player_count", "current_model", "map")
        ):
            raise ValueError(f"{state}: expected two rows with matching pair configuration")
        ownership = [json.loads(row["seat_ownership"]) for row in pair]
        current = pair[0]["current_model"]
        count = int(pair[0]["player_count"])
        if (
            count not in (3, 4, 5)
            or current == archive
            or any(
                len(owners) != count or set(owners) != {current, archive} for owners in ownership
            )
            or any(first == second for first, second in zip(*ownership, strict=True))
        ):
            raise ValueError(f"{state}: expected swapped model ownership for every seat")
        turns = turn_records.read_pair(pair) if turn_records is not None else None
        if turns is not None:
            timeout_turns.extend(
                receipt
                for row, receipt in zip(pair, turns, strict=True)
                if row["completion_reason"] == "action_limit"
            )
        reasons = _incomplete_reasons(pair)
        if reasons:
            incomplete.append(state)
            by_reason.setdefault(reasons, []).append(state)
            continue

        if turns is not None:
            completed_turns.extend(turns)
        lengths = [_interaction_count(row) for row in pair]
        # Count both mirrors or neither; older reports may not have a length.
        if all(length is not None for length in lengths):
            completed_lengths.extend(lengths)
        pair_margins, pair_ranks, pair_win_shares = [], [], []
        for row, owners in zip(pair, ownership, strict=True):
            winners = json.loads(row["winner_players"])
            if (
                not isinstance(winners, list)
                or any(type(seat) is not int or not 1 <= seat <= count for seat in winners)
                or len(set(winners)) != len(winners)
            ):
                raise ValueError(f"{state}: expected distinct winning seat numbers")
            scores = json.loads(row["final_scores"])
            if (
                not isinstance(scores, list)
                or len(scores) != count
                or any(type(score) is not int for score in scores)
            ):
                raise ValueError(f"{state}: expected one integer final score per seat")
            best_score = max(scores)
            if any(scores[seat - 1] != best_score for seat in winners):
                raise ValueError(
                    f"{state}: a reported winner has fewer than the highest final points"
                )
            pair_win_shares.append(
                sum(owners[seat - 1] == current for seat in winners) / len(winners)
            )
            for seat, (owner, score) in enumerate(zip(owners, scores, strict=True), 1):
                samples = seat_samples.setdefault(seat, {"current": [], "archive": []})
                side = "current" if owner == current else "archive"
                samples[side].append((score, 1 / len(winners) if seat in winners else 0.0))
            own = [score for score, owner in zip(scores, owners, strict=True) if owner == current]
            other = [score for score, owner in zip(scores, owners, strict=True) if owner == archive]
            pair_margins.append(mean(own) - mean(other))
            # Pairwise comparisons are equivalent to normalized descending midranks.
            pair_ranks.append(
                mean(
                    (
                        sum(other_score < score for other_score in scores)
                        + (scores.count(score) - 1) / 2
                    )
                    / (count - 1)
                    for score in own
                )
            )
        margin = mean(pair_margins)
        group["margins"].append(margin)
        margins.append(margin)
        ranks.append(mean(pair_ranks))
        win_share = mean(pair_win_shares)
        win_shares.append(win_share)
        cluster = _seed_cluster(pair[0]["state_seed"])
        win_share_clusters.setdefault(key, {}).setdefault(cluster, []).append(win_share)

    eligible = bool(margins) and (expected is None or not (missing or incomplete))
    result = {
        "archive": archive,
        "mode": mode,
        "evaluation_rules_protocol": protocol,
        "recorded_pairs": len(by_state),
        "complete_pairs": len(margins),
        "incomplete_states": sorted(incomplete),
        "incomplete_pairs_by_reason": [
            {"reasons": list(reasons), "pairs": len(states), "states": sorted(states)}
            for reasons, states in sorted(by_reason.items())
        ],
        "by_map_and_player_count": [
            {
                "map": map_num,
                "player_count": player_count,
                "recorded_pairs": group["recorded"],
                "complete_pairs": len(group["margins"]),
                "mean_score_margin_per_seat": (
                    mean(group["margins"]) if eligible and group["margins"] else None
                ),
                **({"expected_pairs": group["expected"]} if expected is not None else {}),
            }
            for (map_num, player_count), group in sorted(groups.items())
        ],
        "by_seat_position": [
            {
                "seat": seat,
                "complete_pairs": len(samples["current"]),
                "mean_current_win_share": (
                    mean(credit for _, credit in samples["current"]) if eligible else None
                ),
                "mean_archive_win_share": (
                    mean(credit for _, credit in samples["archive"]) if eligible else None
                ),
                "mean_current_score_margin": (
                    mean(score for score, _ in samples["current"])
                    - mean(score for score, _ in samples["archive"])
                    if eligible
                    else None
                ),
            }
            for seat, samples in sorted(seat_samples.items())
        ],
        "mean_current_win_share": mean(win_shares) if eligible else None,
        "current_win_share_minus_neutral": mean(win_shares) - 0.5 if eligible else None,
        "win_share_interval_basis": (
            "verified_holdout" if expected is not None else "available_completed_pairs"
        ),
        "current_win_share_95_percent_interval": (
            _win_share_interval(win_share_clusters) if eligible else None
        ),
        "mean_score_margin_per_seat": mean(margins) if eligible else None,
        "mean_current_normalized_score_rank": mean(ranks) if eligible else None,
        "completed_pair_game_length": _length_summary(
            completed_lengths,
            show_statistics=eligible
            and (expected is None or len(completed_lengths) == 2 * len(margins)),
        ),
        "recorded_timeout_length": _length_summary(timeout_lengths),
        "completed_pair_turns": _turn_summary(
            completed_turns,
            show_statistics=eligible
            and (expected is None or len(completed_turns) == 2 * len(margins)),
        ),
        "recorded_timeout_turns": _turn_summary(timeout_turns),
    }
    if expected is not None:
        result.update(
            expected_pairs=len(expected),
            missing_states=missing,
            coverage_complete=eligible,
            manifest_phase_coverage=_manifest_phase_coverage(expected),
        )
    return result


def _manifest_phase_coverage(entries):
    phases = ("fresh_game", "played_midgame")
    present = set()
    unlabeled = []
    for name, entry in entries.items():
        phase = entry.get("scenario")
        if phase in phases:
            present.add((entry["map_num"], entry["player_count"], phase))
        else:
            unlabeled.append(name)
    missing = [
        {"map": board, "player_count": seats, "scenario": phase}
        for board, seats in sorted(EVALUATION_STRATA)
        for phase in phases
        if (board, seats, phase) not in present
    ]
    return {"complete": not missing, "missing": missing, "unlabeled_states": sorted(unlabeled)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("details", type=Path, help="Lineage game_details.csv")
    parser.add_argument("--archive", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--holdout-manifest", type=Path)
    parser.add_argument(
        "--monitoring-manifest",
        type=Path,
        default=ROOT / "training_data/generated/evaluation/manifest.json",
    )
    args = parser.parse_args(argv)
    try:
        run_config_path = args.details.with_name("run_config.json")
        rules_protocol = (
            evaluation_rules_protocol(json.loads(run_config_path.read_text(encoding="utf-8")))
            if run_config_path.is_file()
            else None
        )
        expected = (
            holdout_plan(
                args.holdout_manifest,
                args.monitoring_manifest,
                args.details.with_name("run_config.json"),
            )
            if args.holdout_manifest is not None
            else None
        )
        turn_records = (
            TurnRecords.from_run(args.details.parent)
            if args.details.with_name("turn_records").exists()
            else None
        )
        with args.details.open(newline="", encoding="utf-8") as source:
            result = report(
                csv.DictReader(source),
                args.archive,
                args.mode,
                expected=expected,
                turn_records=turn_records,
                rules_protocol=rules_protocol,
            )
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Cannot report paired evaluation: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
