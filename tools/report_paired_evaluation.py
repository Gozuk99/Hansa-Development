"""Report score margin and score-based rank from saved lineage games.

This analyzes one opponent and selection mode; it never runs a game. A tied
final score receives the midrank, regardless of game-rule victory tiebreakers.
Only complete mirrored pairs count; results are conditional on completion,
not a promotion decision or evidence of coverage of the planned suite.

Example:
    python tools/report_paired_evaluation.py game_details.csv --archive v9 --mode T0
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def report(rows, archive, mode):
    """Summarize paired observations, weighting each starting position equally."""
    by_state = {}
    for row in rows:
        if (row["comparison"], row["selection_mode"], row["archived_model"]) != (
            "head_to_head",
            mode,
            archive,
        ):
            continue
        state = row["evaluation_state"]
        by_state.setdefault(state, []).append(row)
    if not by_state:
        raise ValueError(f"No {mode} head-to-head results for archive {archive!r}")

    margins, ranks, incomplete = [], [], []
    for state, pair in by_state.items():
        if len(pair) == 1:
            incomplete.append(state)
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
        if any(
            row["completion_reason"] in {"action_limit", "engine_dead_end", "no_replacement_route"}
            or not json.loads(row["winner_players"])
            for row in pair
        ):
            incomplete.append(state)
            continue

        pair_margins, pair_ranks = [], []
        for row, owners in zip(pair, ownership, strict=True):
            scores = json.loads(row["final_scores"])
            if len(scores) != count or any(type(score) is not int for score in scores):
                raise ValueError(f"{state}: expected one integer final score per seat")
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
        margins.append(mean(pair_margins))
        ranks.append(mean(pair_ranks))

    return {
        "archive": archive,
        "mode": mode,
        "recorded_pairs": len(by_state),
        "complete_pairs": len(margins),
        "incomplete_states": sorted(incomplete),
        "mean_score_margin_per_seat": mean(margins) if margins else None,
        "mean_current_normalized_score_rank": mean(ranks) if ranks else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("details", type=Path, help="Lineage game_details.csv")
    parser.add_argument("--archive", required=True)
    parser.add_argument("--mode", required=True)
    args = parser.parse_args(argv)
    try:
        with args.details.open(newline="", encoding="utf-8") as source:
            result = report(csv.DictReader(source), args.archive, args.mode)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Cannot report paired evaluation: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
