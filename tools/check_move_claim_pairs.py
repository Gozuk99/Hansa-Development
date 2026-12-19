"""Verify three Move→Claim examples. Run: python tools/check_move_claim_pairs.py.

Prints JSON and never loads a model. With --save-practice, save separate
practice seeds for explicit --pool move_claims selection. No training runs.
Do not use these published examples as a blind evaluation set.
"""

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.action_codec import DEFAULT_ACTION_CODEC  # noqa: E402
from game.structured_actions import PostInteraction, RouteInteraction  # noqa: E402
from game.turn_state import TurnPhase  # noqa: E402
from tools.generate_move_claim_early import (  # noqa: E402
    MAX_INTERACTIONS,
    MAX_ROUND,
    board_fingerprint,
    claimable_routes,
    generate_case,
    start_board,
)
from training.practice_overlap import verify_practice_disjoint  # noqa: E402
from training.practice_positions import save_move_claim_practice_position  # noqa: E402
from training.practice_selection import select_practice_positions  # noqa: E402


# Map, seats, seed, phase, legal prefix, [pickup, fill, claim, other placement].
# Keep fixed action traces compact enough to review as data.
# fmt: off
CASES = (
    (2, 4, 871271, "early",
     (
        164, 66, 175, 48, 155, 53, 151, 95,
     ), (66, 44, 269, 66)),
    (3, 3, 881334, "mid",
     (
        101, 221, 168, 48, 35, 157, 358, 100, 737, 280, 327, 48, 319, 35, 737,
        257, 101, 287, 47, 271, 36, 267, 48, 47, 101, 100, 36, 35, 271, 577,
        287, 47, 267, 36, 221, 101, 576, 48, 35, 267, 287, 101, 271, 48, 577,
        156, 577, 100, 47, 271, 36, 267, 287, 36, 577, 100, 48, 48, 32, 156,
        267, 101, 287, 577, 155, 576, 36, 168, 168, 123, 33, 31, 35, 267, 576,
        101, 316, 576, 36, 157, 77,
     ), (2, 221, 287, 121)),
    (1, 5, 891151, "late",
     (
        85, 207, 139, 19, 8, 128, 74, 193, 137, 15, 351, 85, 308, 18, 301,
        8, 73, 343, 737, 279, 17, 306, 86, 350, 19, 262, 7, 258, 19, 18,
        86, 85, 8, 7, 73, 72, 44, 42, 262, 18, 283, 85, 258, 576, 74,
        279, 737, 280, 43, 325, 19, 262, 86, 283, 7, 8, 576, 18, 86, 86,
        62, 86, 85, 1, 2, 258, 8, 19, 262, 577, 63, 283, 576, 0, 296,
        129, 45, 45, 58, 85, 576, 182, 64, 7, 8, 576, 18, 58, 77, 77,
        86, 99, 98, 336, 576, 258, 7, 19, 262, 86, 66, 576, 100, 358, 19,
        18, 577, 129, 26, 147, 71, 65, 67, 577, 86, 262, 18, 258, 8, 71,
        83, 576, 338, 93, 283, 86, 576, 19, 7, 258, 84, 82, 93, 15, 15,
        85, 129, 207, 55, 262, 19, 577, 104, 348, 0, 206, 81, 202, 92, 176,
        42, 42, 55, 18, 262, 106, 226, 577, 1, 576, 91, 129, 198, 576, 577,
        139, 362, 576, 123, 297, 93, 355, 737, 271, 76, 75, 19, 309, 18, 19,
        86, 576, 8, 576, 344, 57, 737, 275, 105, 105, 16, 262, 19, 85, 283,
        7, 258, 178, 65, 594, 723, 57, 576, 576, 15, 19, 28, 576, 19, 18,
        86, 85,
     ), (65, 56, 274, 0)),
)
# fmt: on
SCORE_BANDS = {"early": (0, 4), "mid": (5, 10), "late": (13, 17)}


def _verify_pair(case):
    board, seats, seed, phase, prefix, suffix = case
    game = start_board(board, seats, seed)
    for index in prefix:
        game.apply_ai_action(index)
    leader = max(player.score for player in game.players)
    low, high = SCORE_BANDS[phase]
    if game.game_end or game.turn_phase != TurnPhase.ACTIONS or not low <= leader <= high:
        raise ValueError("Prefix did not reach the expected phase and score band.")
    if game.current_player.actions_remaining < 2:
        raise ValueError("Expected at least two actions left.")
    pickup, fill, claim, other = map(DEFAULT_ACTION_CODEC.decode, suffix)
    if (
        not all(isinstance(action, PostInteraction) for action in (pickup, fill, other))
        or not isinstance(claim, RouteInteraction)
        or fill.post_slot == other.post_slot
    ):
        raise ValueError("Expected one pickup, two different destinations, and a claim.")
    target = game.selected_map.routes[claim.route_slot]
    origin_route, origin = game.post_context(pickup.post_slot)
    fill_route, fill_post = game.post_context(fill.post_slot)
    other_route, other_post = game.post_context(other.post_slot)
    if (
        origin.owner is not game.current_player
        or origin_route is target
        or fill_route is not target
        or other_route is target
        or fill_post.owner is not None
        or (other.post_slot != pickup.post_slot and other_post.owner is not None)
    ):
        raise ValueError("Expected owned pickup and legal destination posts.")

    before = claimable_routes(game)
    if claim.route_slot in before:
        raise ValueError("The target route is already claimable.")
    seat = game.current_player.order
    spent = game.current_player.paid_actions_spent_this_turn
    for destination, new in ((fill, {claim.route_slot}), (other, set())):
        branch = deepcopy(game)
        actor = branch.current_player
        branch.apply_structured_action(pickup)
        branch.apply_structured_action(destination)
        if (
            branch.current_player is not actor
            or branch.turn_number != game.turn_number
            or actor.paid_actions_spent_this_turn != spent + 1
            or claimable_routes(branch) != before | new
        ):
            raise ValueError("Move did not produce the expected new claim options.")
        if new:
            branch.apply_structured_action(claim)
            if actor.paid_actions_spent_this_turn != spent + 2 or any(
                post.owner is not None
                for post in branch.selected_map.routes[claim.route_slot].posts
            ):
                raise ValueError("Next paid action did not claim the target route.")

    trace_id = hashlib.sha256(json.dumps((board, seats, seed, prefix)).encode()).hexdigest()
    return game, {
        "trace_id": trace_id,
        "map": board,
        "players": seats,
        "setup_seed": seed,
        "phase": phase,
        "leader_points": leader,
        "turn": game.turn_number,
        "seat": seat,
        "target_route": claim.route_slot,
        "prefix": prefix,
        "move_and_claim": suffix[:3],
        "other_move": (suffix[0], suffix[3]),
        "control": "return" if pickup.post_slot == other.post_slot else "other_route",
    }


def verify_pair(case):
    return _verify_pair(case)[1]


DEFAULT_PRACTICE_SEED = 921800
MAX_PER_COMBINATION = 12
ATTEMPTS_PER_POSITION = 4
MAX_EXISTING = 1000


def save_practice_pairs(*, seed=DEFAULT_PRACTICE_SEED, count=1, root=None, held_out_suites=()):
    """Generate up to count distinct early positions per map and player count."""
    if not 1 <= count <= MAX_PER_COMBINATION or seed < 0:
        raise ValueError(f"Choose a nonnegative seed and a count from 1 to {MAX_PER_COMBINATION}.")
    prior = select_practice_positions(pool="move_claims", root=root, limit=MAX_EXISTING)
    if len(prior) == MAX_EXISTING:
        raise ValueError("Review or retire existing Move→Claim positions before generating more.")
    existing = {board_fingerprint(game): game.seed for _path, game in prior}
    reserved = {case[2] for case in CASES}
    seen = set()
    positions = []
    missing = []
    for board in (1, 2, 3):
        for seats in (3, 4, 5):
            found = 0
            for candidate_seed in range(seed, seed + count * ATTEMPTS_PER_POSITION):
                if candidate_seed in reserved:
                    continue
                case = generate_case(board, seats, candidate_seed)
                if case is None:
                    continue
                game, pair = _verify_pair(case)
                if (
                    game.round_number > MAX_ROUND
                    or len(pair["prefix"]) > MAX_INTERACTIONS
                    or any(player.score or player.actions_index for player in game.players)
                ):
                    raise ValueError(
                        "Generated opening exceeds its score, action, or round limits."
                    )
                fingerprint = board_fingerprint(game)
                if (
                    fingerprint in seen
                    or existing.get(fingerprint, candidate_seed) != candidate_seed
                ):
                    continue
                seen.add(fingerprint)
                pair["board_fingerprint"] = fingerprint
                positions.append((game, pair))
                found += 1
                if found == count:
                    break
            if found < count:
                missing.append({"map": board, "players": seats, "found": found, "requested": count})
    verify_practice_disjoint((game for game, _pair in positions), held_out_suites)
    return {
        "purpose": "move_claim_practice",
        "saved": [
            str(
                save_move_claim_practice_position(
                    game, stage=pair["phase"], discovery=pair, root=root
                )
            )
            for game, pair in positions
        ],
        "missing": missing,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Diagnostic seed, or first practice seed")
    parser.add_argument(
        "--count", type=int, help="Maximum practice boards per map and player count"
    )
    parser.add_argument("--held-out-suite", type=Path, action="append", default=[])
    parser.add_argument("--save-practice", action="store_true")
    args = parser.parse_args(argv)
    if args.save_practice:
        try:
            result = save_practice_pairs(
                seed=DEFAULT_PRACTICE_SEED if args.seed is None else args.seed,
                count=1 if args.count is None else args.count,
                held_out_suites=args.held_out_suite,
            )
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return
    if args.count is not None or args.held_out_suite:
        parser.error("--count and --held-out-suite require --save-practice")
    if args.seed is not None and args.seed not in {case[2] for case in CASES}:
        parser.error("Choose a known diagnostic seed, or add --save-practice to generate boards")
    cases = [case for case in CASES if args.seed is None or case[2] == args.seed]
    pairs = [verify_pair(case) for case in cases]
    print(json.dumps({"purpose": "move_claim_diagnostic", "pairs": pairs}, indent=2))


if __name__ == "__main__":
    main()
