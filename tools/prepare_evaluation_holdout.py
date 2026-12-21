"""Prepare a private, model-free evaluation suite from an explicit JSON plan."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.game_runner import (  # noqa: E402
    GameRunError,
    create_headless_game,
    legal_action_indices,
    run_game,
)
from game.invariants import validate_game  # noqa: E402
from game.persistence import load_game, save_game  # noqa: E402
from game.turn_state import TurnPhase  # noqa: E402
from tools.evaluation_suite import EVALUATION_STRATA, suite_fingerprint  # noqa: E402
from training.balanced_state_generator import EndingCondition  # noqa: E402
from training.near_term_win import generate_near_term_win  # noqa: E402
from training.practice_overlap import verify_practice_disjoint  # noqa: E402
from training.targeted_state_generator import StateGenerationError  # noqa: E402

MONITORING = ROOT / "training_data/generated/evaluation/manifest.json"
STRATA = set(EVALUATION_STRATA)


def validate_plan(plan, monitoring_seeds, *, synthetic_endgame=False):
    if not re.fullmatch(r"[0-9a-f]{40}", plan["engine_revision"]):
        raise ValueError("Use the full Git commit for engine_revision")
    if not synthetic_endgame:
        cap = plan["max_actions"]
        if type(cap) is not int or not 1 <= cap <= 10_000:
            raise ValueError("max_actions must be an integer from 1 to 10000")
    excluded = plan.get("excluded_seeds", [])
    if not isinstance(excluded, list) or any(type(seed) is not int for seed in excluded):
        raise ValueError("excluded_seeds must be a list of integers")

    names, seeds, coverage = set(), set(), set()
    fixtures = plan["fixtures"]
    if not isinstance(fixtures, list) or not fixtures:
        raise ValueError("fixtures must be a nonempty list")
    blocked = set(excluded) | monitoring_seeds
    for row in fixtures:
        name, seed = row["name"], row["seed"]
        board, seats = row["map_num"], row["player_count"]
        target = row.get("round")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Each fixture needs a unique, nonempty name")
        if type(seed) is not int or seed <= 0 or seed in seeds or seed in blocked:
            raise ValueError(f"{name}: use a unique positive seed not already in use")
        if type(board) is not int or type(seats) is not int or (board, seats) not in STRATA:
            raise ValueError(f"{name}: invalid map or player count")
        if synthetic_endgame:
            if target is not None:
                raise ValueError(f"{name}: do not specify a round for a synthetic endgame")
            try:
                EndingCondition(row.get("ending_condition", EndingCondition.NEAR_SCORE))
            except ValueError as error:
                raise ValueError(f"{name}: invalid ending_condition") from error
        if target is not None and (type(target) is not int or target < 2):
            raise ValueError(f"{name}: midgame round must be an integer of at least 2")
        names.add(name)
        seeds.add(seed)
        coverage.add((board, seats, target is None))
    if not synthetic_endgame and coverage != {
        (board, seats, fresh) for board, seats in STRATA for fresh in (True, False)
    }:
        raise ValueError(
            "Plan a fresh and a midgame fixture for each of the nine map/player counts"
        )
    return fixtures


def planned_position(record, target_round):
    """Use setup or the first legal entry into a previously specified round."""
    game = create_headless_game(
        record.map_num,
        record.num_players,
        record.seed,
        explicit_bonus_end_turn=record.explicit_bonus_end_turn,
        britannia_rules_version=record.britannia_rules_version,
        green_city_tribute_rules_version=record.green_city_tribute_rules_version,
    )
    if target_round is None:
        return 0, game
    for step, action in enumerate(record.action_trace, start=1):
        if game.game_end or action not in legal_action_indices(game):
            raise ValueError("Illegal action before the planned cut")
        previous = game.round_number
        game.apply_ai_action(action)
        validate_game(game)
        if previous < target_round == game.round_number:
            if (
                game.game_end
                or game.turn_phase != TurnPhase.ACTIONS
                or game.has_pending_immediate_workflow
                or game.current_player.actions_remaining != game.current_player.actions
            ):
                raise ValueError("Planned cut is not a clean turn boundary")
            return step, game
    raise ValueError("Source never reached the planned midgame round")


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=2)
        output.write("\n")


def played_start(plan, row):
    result = run_game(
        row["map_num"], row["player_count"], row["seed"], max_actions=plan["max_actions"]
    )
    record = result.replay_record()
    terminal = record.replay()
    if (
        result.terminal_reason != "game_end"
        or not terminal.game_end
        or tuple(player.final_score for player in terminal.players) != result.final_scores
    ):
        raise ValueError("Source replay did not verify a normal game end")
    target = row.get("round")
    step, game = planned_position(record, target)
    return (
        game,
        {
            "evaluation_set": "fresh" if target is None else "mid_late_end",
            "scenario": "fresh_game" if target is None else "played_midgame",
        },
        {
            "policy": "headless_progress_rule",
            "cut_after_interactions": step,
            "cut_round": game.round_number,
            "source_result": result.final_scores,
            "source_replay": record.to_dict(),
        },
    )


def synthetic_endgame_start(row):
    condition = EndingCondition(row.get("ending_condition", EndingCondition.NEAR_SCORE))
    witness = generate_near_term_win(
        row["seed"],
        map_num=row["map_num"],
        player_count=row["player_count"],
        max_attempts=1,
        ending_condition=condition,
    )
    game = witness.game
    return (
        game,
        {
            "evaluation_set": "mid_late_end",
            "scenario": "endgame",
            "ending_condition": condition.value,
            "setup_seed": game.seed,
            "starting_seat": game.current_player.order,
        },
        {
            "policy": f"synthetic_two_action_{condition.value.removeprefix('near_')}_witness",
            "ending_condition": condition.value,
        },
    )


def preflight_endgame(fixtures, excluded_seeds):
    starts, origins = [], set()
    excluded = set(excluded_seeds)
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
        for row in fixtures:
            try:
                start = synthetic_endgame_start(row)
                game = start[0]
                actual = (game.map_num, len(game.players), game.seed)
                if actual[:2] != (row["map_num"], row["player_count"]):
                    raise ValueError(
                        "Generated position does not match the planned map and player count"
                    )
                if actual in origins or game.seed in excluded:
                    raise ValueError("Actual setup seed is repeated or excluded")
                origins.add(actual)
                starts.append(start)
            except (StateGenerationError, ValueError) as error:
                raise ValueError(f"{row['name']}: {error}") from error
    verify_practice_disjoint(game for game, _, _ in starts)
    return starts


def prepare(plan_path, directory, *, synthetic_endgame=False):
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    monitoring = json.loads(MONITORING.read_text(encoding="utf-8"))
    blocked_seeds = {entry["seed"] for entry in monitoring}
    fixtures = validate_plan(plan, blocked_seeds, synthetic_endgame=synthetic_endgame)
    starts = (
        preflight_endgame(fixtures, plan.get("excluded_seeds", [])) if synthetic_endgame else []
    )
    # A new private directory avoids overwriting existing files, even when a run fails.
    directory.mkdir(mode=0o700)
    manifest = []
    for number, row in enumerate(fixtures, 1):
        name = row["name"]
        try:
            if synthetic_endgame:
                game, labels, provenance = starts[number - 1]
            else:
                with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
                    game, labels, provenance = played_start(plan, row)
            save_file, metadata_file = f"position-{number}.hansa", f"position-{number}.json"
            save_game(game, directory / save_file)
            saved = load_game(directory / save_file, restore_ai_model=False)
            if synthetic_endgame:
                actual = (saved.map_num, len(saved.players), saved.seed)
                expected = (row["map_num"], row["player_count"], labels["setup_seed"])
                if actual != expected or saved.current_player.order != labels["starting_seat"]:
                    raise ValueError("Saved position identity does not match the witness")
            write_json(
                directory / metadata_file,
                {
                    "engine_revision": plan["engine_revision"],
                    "plan_sha256": sha256(plan_bytes).hexdigest(),
                    **provenance,
                },
            )
        except (GameRunError, StateGenerationError, ValueError, OSError) as error:
            raise ValueError(f"{name}: {error}") from error
        manifest.append(
            {
                "name": name,
                "seed": row["seed"],
                "map_num": row["map_num"],
                "player_count": row["player_count"],
                "save_file": save_file,
                "metadata_file": metadata_file,
                **labels,
            }
        )
    fingerprint, _ = suite_fingerprint(directory, manifest)
    # Only publish a manifest after every planned fixture and readback passed.
    pending = directory / "manifest.pending"
    write_json(pending, manifest)
    pending.replace(directory / "manifest.json")
    return fingerprint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "plan", type=Path, help="Private JSON plan; see docs/rl/prepare-evaluation-holdout.md"
    )
    parser.add_argument(
        "output", type=Path, help="New private directory that does not already exist"
    )
    parser.add_argument(
        "--synthetic-endgame",
        action="store_true",
        help="Build synthetic two-action ending witnesses, not a played-game holdout",
    )
    args = parser.parse_args(argv)
    try:
        fingerprint = prepare(args.plan, args.output, synthetic_endgame=args.synthetic_endgame)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Cannot prepare holdout: {error}\n")
    print(f"Suite SHA-256: {fingerprint}")


if __name__ == "__main__":
    main()
