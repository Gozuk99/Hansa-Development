"""Report the starting turn owner's two-action finish from a trusted saved evaluation."""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.game_info import GAME_END_SCORE  # noqa: E402
from tools.evaluation_suite import suite_fingerprint  # noqa: E402
from tools.review_evaluation import _replay_loaded_evaluation, replay_record  # noqa: E402
from training.balanced_state_generator import EndingCondition  # noqa: E402
from training.evaluation_records import load_evaluation_record  # noqa: E402


def conversion_result(record, game, *, loaded_archive=False):
    """Check the actual result, without rewarding a particular route or move."""
    if game.game_end:
        raise ValueError("The starting position is already finished")
    actor = game.current_player
    starting_turn = game.turn_number
    starting_paid = actor.paid_actions_spent_this_turn
    replay = _replay_loaded_evaluation if loaded_archive else replay_record
    game = replay(record, game, emit=None)
    same_turn = game.turn_number == starting_turn and game.current_player is actor
    paid = actor.paid_actions_spent_this_turn - starting_paid if same_turn else None
    if not game.game_end:
        if record["completion_reason"] != "action_limit":
            raise ValueError("An unfinished game cannot count as a completed result")
        winners, triggers, status = [], [], "unfinished"
    else:
        if record["completion_reason"] == "action_limit":
            raise ValueError("Replay finished but was recorded as unfinished")
        winners = record["winner_seats"]
        triggers = []
        if any(player.score >= GAME_END_SCORE for player in game.players):
            triggers.append("score")
        if game.bonus_pool_exhausted_during_claim:
            triggers.append("bonus_markers")
        if game.current_full_cities_count >= game.selected_map.max_full_cities:
            triggers.append("full_cities")
        converted = paid is not None and 0 <= paid <= 2 and winners == [actor.order]
        status = "converted" if converted else "miss"

    return {
        "starting_seat": actor.order,
        "same_turn": same_turn,
        "paid_actions_after_start": paid,
        "status": status,
        "winner_seats": winners,
        "ending_triggers": triggers,
        "completion_reason": record["completion_reason"],
    }


def _read_result(path):
    record, game = load_evaluation_record(path, restore_ai_model=False)
    return record, conversion_result(record, game, loaded_archive=True)


def _locked_starts(manifest, expected_sha256):
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("The endgame manifest must list at least one start")
    root = manifest.resolve().parent
    if any(
        not isinstance(entry, dict)
        or entry.get("evaluation_set", "mid_late_end") != "mid_late_end"
        or entry.get("scenario") != "endgame"
        or any(
            not isinstance(entry.get(field), str) or not entry[field]
            for field in ("name", "save_file", "metadata_file")
        )
        or any(
            type(entry.get(field)) is not int
            for field in ("map_num", "player_count", "seed", "setup_seed", "starting_seat")
        )
        or entry["map_num"] not in (1, 2, 3)
        or entry["player_count"] not in (3, 4, 5)
        or not 1 <= entry["starting_seat"] <= entry["player_count"]
        for entry in entries
    ):
        raise ValueError(
            "Expected endgame starts with name, map, seat count, scheduled seed, "
            "setup seed and starting seat"
        )
    fingerprint, saved_digests = suite_fingerprint(root, entries)
    if expected_sha256 != fingerprint:
        raise ValueError("Endgame suite does not match the pinned SHA-256")
    names, starts = set(), {}
    for entry in entries:
        save = root / entry["save_file"]
        with save.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest in starts or entry["name"] in names:
            raise ValueError("The locked endgame suite repeats a start or name")
        names.add(entry["name"])
        condition = entry.get("ending_condition", "unknown")
        if "ending_condition" in entry:
            try:
                condition = EndingCondition(condition).value
            except ValueError as error:
                raise ValueError("Invalid locked endgame ending_condition") from error
        identity = (
            save.name,
            entry["map_num"],
            entry["player_count"],
            entry["seed"],
            entry["setup_seed"],
            entry["starting_seat"],
        )
        starts[digest] = identity, condition
    if set(starts) != {digest.hex() for digest in saved_digests}:
        raise ValueError("Endgame starts changed while reading the suite")
    return starts


def _summarize_counts(counts, *, locked):
    completed = counts["converted"] + counts["miss"]
    rate = None
    if completed and (not locked or not counts["unfinished"]):
        rate = counts["converted"] / completed
    return {
        "archived_games": completed + counts["unfinished"],
        "completed_games": completed,
        "converted": counts["converted"],
        "misses": counts["miss"],
        "unfinished_games": counts["unfinished"],
        "conversion_rate_among_completed": rate,
    }


def batch_result(directory, *, manifest=None, suite_sha256=None):
    if (manifest is None) != (suite_sha256 is None):
        raise ValueError("A locked batch requires both the manifest and its suite SHA-256")
    starts = _locked_starts(manifest, suite_sha256) if manifest is not None else None
    covered = set()
    paths = sorted(directory.glob("game-*.json.gz"))
    if not paths:
        raise ValueError(f"No evaluation replays found in {directory}")
    games = []
    seen = set()
    counts = dict(converted=0, miss=0, unfinished=0)
    by_condition = {}
    for path in paths:
        if starts is None:
            record, result = _read_result(path)
        else:
            record, game = load_evaluation_record(path, restore_ai_model=False)
        game_number = record["game"]
        if directory.name != f"batch-{record['batch']}" or game_number in seen:
            raise ValueError(f"{path.name}: wrong batch or duplicate game number")
        seen.add(game_number)
        if starts is not None:
            start = record.get("start_sha256")
            identity = (
                record.get("source"),
                record.get("map"),
                record.get("player_count"),
                record.get("state_seed"),
                game.seed,
                game.current_player.order,
            )
            if (
                start not in starts
                or start in covered
                or starts[start][0] != identity
                or record.get("map") != game.map_num
                or record.get("player_count") != len(game.players)
                or record.get("scenario") != "endgame"
                or record.get("run") != "evaluation_mid_late_end"
            ):
                raise ValueError(f"{path.name}: unexpected, duplicate or mismatched locked start")
            covered.add(start)
            result = conversion_result(record, game, loaded_archive=True)
            condition = starts[start][1]
            result["intended_ending_condition"] = condition
            group = by_condition.setdefault(condition, dict(converted=0, miss=0, unfinished=0))
            group[result["status"]] += 1
        counts[result["status"]] += 1
        games.append({"record": path.name, **result})
    if starts is not None and len(covered) != len(starts):
        raise ValueError(f"Missing locked endgame starts: found {len(covered)} of {len(starts)}")
    report = {**_summarize_counts(counts, locked=starts is not None), "games": games}
    if starts is not None:
        report.update(
            diagnostic="Observed replay outcomes; not a measure of model performance",
            expected_starts=len(starts),
            by_intended_ending_condition={
                condition: _summarize_counts(group, locked=True)
                for condition, group in sorted(by_condition.items())
            },
            suite_sha256=suite_sha256,
        )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Paid actions are counted after the saved position, or omitted if the turn changed. "
            "This reports one observed finish, not whether the start offered a forced win."
        ),
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("record", nargs="?", type=Path, help="Trusted local game-*.json.gz")
    inputs.add_argument("--batch", type=Path, help="Trusted local batch-N replay folder")
    parser.add_argument("--manifest", type=Path, help="Require every start in an endgame suite")
    parser.add_argument("--suite-sha256", help="Previously locked evaluation suite fingerprint")
    args = parser.parse_args(argv)
    if (args.manifest is None) != (args.suite_sha256 is None) or (
        args.manifest is not None and args.batch is None
    ):
        parser.error("--manifest and --suite-sha256 must be used together with --batch")
    with redirect_stdout(io.StringIO()):
        result = (
            batch_result(args.batch, manifest=args.manifest, suite_sha256=args.suite_sha256)
            if args.batch is not None
            else _read_result(args.record)[1]
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
