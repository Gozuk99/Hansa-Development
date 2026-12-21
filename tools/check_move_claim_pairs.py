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
from game.structured_actions import PieceShape, PostInteraction, RouteInteraction  # noqa: E402
from game.turn_state import TurnPhase  # noqa: E402
from tools.generate_move_claim_early import (  # noqa: E402
    MAX_INTERACTIONS,
    MAX_REGIONAL_INTERACTIONS,
    MAX_REGIONAL_ROUND,
    MAX_ROUND,
    board_fingerprint,
    claimable_routes,
    generate_case,
    generate_regional_case,
    regional_transitions,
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


def _verify_regional_pair(game, case):
    """Verify two complete pickups and drops before the next paid claim."""
    board, seats, seed, phase, prefix, suffix = case
    productive, alternative = suffix
    if len(productive) != 5 or len(alternative) != 4 or productive[:2] != alternative[:2]:
        raise ValueError("Regional practice requires two shared pickups and two placements.")
    p1, p2, fill, restore, claim = map(DEFAULT_ACTION_CODEC.decode, productive)
    other, return_piece = map(DEFAULT_ACTION_CODEC.decode, alternative[2:])
    if not all(
        isinstance(a, PostInteraction) for a in (p1, p2, fill, restore, other, return_piece)
    ) or not isinstance(claim, RouteInteraction):
        raise ValueError("Regional practice requires piece interactions and a route claim.")
    target = game.selected_map.routes[claim.route_slot]
    actor = game.current_player
    spent = actor.paid_actions_spent_this_turn
    before = claimable_routes(game)
    if (
        actor.book != 2
        or actor.general_stock_squares + actor.general_stock_circles
        or claim.route_slot in before
        or game.post_context(p1.post_slot)[0] is target
        or game.post_context(p2.post_slot)[0] is not target
        or game.post_context(fill.post_slot)[0] is not target
        or game.post_context(restore.post_slot)[0] is not target
        or game.post_context(other.post_slot)[0] is target
        or game.post_context(return_piece.post_slot)[0] is not target
        or any(game.post_context(p.post_slot)[1].owner is not actor for p in (p1, p2))
    ):
        raise ValueError("Regional practice is not a stock-ready Book2 Move into the target.")
    for trace, new in ((productive[:-1], {claim.route_slot}), (alternative, set())):
        branch = deepcopy(game)
        owner = branch.current_player
        for index in trace:
            branch.apply_ai_action(index)
        if (
            branch.current_player is not owner
            or branch.turn_number != game.turn_number
            or owner.paid_actions_spent_this_turn != spent + 1
            or claimable_routes(branch) != before | new
        ):
            raise ValueError("Regional Move did not produce the expected claim choices.")
        if new:
            branch.apply_structured_action(claim)
            if owner.paid_actions_spent_this_turn != spent + 2 or any(
                post.owner is not None
                for post in branch.selected_map.routes[claim.route_slot].posts
            ):
                raise ValueError("Next paid action did not claim the regional target.")

    trace_id = hashlib.sha256(json.dumps((board, seats, seed, prefix)).encode()).hexdigest()
    return game, {
        "trace_id": trace_id,
        "map": board,
        "players": seats,
        "setup_seed": seed,
        "phase": phase,
        "leader_points": max(player.score for player in game.players),
        "turn": game.turn_number,
        "seat": actor.order,
        "target_route": claim.route_slot,
        "prefix": prefix,
        "move_and_claim": productive,
        "other_move": alternative,
        "control": "other_route",
    }


def _verify_pair(
    case,
    *,
    explicit_bonus_end_turn=True,
    britannia_rules_version=1,
    green_city_tribute_rules_version=1,
):
    board, seats, seed, phase, prefix, suffix = case
    game = start_board(
        board,
        seats,
        seed,
        explicit_bonus_end_turn=explicit_bonus_end_turn,
        britannia_rules_version=britannia_rules_version,
        green_city_tribute_rules_version=green_city_tribute_rules_version,
    )
    for index in prefix:
        game.apply_ai_action(index)
    leader = max(player.score for player in game.players)
    low, high = SCORE_BANDS[phase]
    if game.game_end or game.turn_phase != TurnPhase.ACTIONS or not low <= leader <= high:
        raise ValueError("Prefix did not reach the expected phase and score band.")
    if game.current_player.actions_remaining < 2:
        raise ValueError("Expected at least two actions left.")
    if len(suffix) == 2:
        return _verify_regional_pair(game, case)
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
    return _verify_pair(
        case,
        explicit_bonus_end_turn=False,
        britannia_rules_version=0,
        green_city_tribute_rules_version=0,
    )[1]


def _regional_discovery(game, pair, origin, target):
    """Record country-granted access and any genuinely incompatible legal pickups."""
    pickup = DEFAULT_ACTION_CODEC.decode(pair["move_and_claim"][0])
    origin_post = game.post_context(pickup.post_slot)[1]
    target_route = game.selected_map.routes[pair["target_route"]]
    target_index, target_post = next(
        (i, post)
        for i, (route, post) in enumerate(game._post_catalogue)
        if route is target_route and not post.is_owned()
    )
    if (origin_post.region, target_post.region) != (origin, target):
        raise ValueError("Generated Move does not match the requested regional transition.")
    permission_city = {"Wales": "Cardiff", "Scotland": "Carlisle"}[origin]
    city = next(city for city in game.selected_map.cities if city.name == permission_city)
    if city.determine_controller() is not game.current_player:
        raise ValueError("The regional practice actor did not earn the required office.")
    incompatible = []
    for action in game.get_legal_actions():
        if not isinstance(action, PostInteraction):
            continue
        route, post = game.post_context(action.post_slot)
        shape = PieceShape.TRADER if post.owner_piece_shape == "square" else PieceShape.MERCHANT
        if (
            post.owner is not game.current_player
            or route is game.selected_map.routes[pair["target_route"]]
            or game.current_player.is_valid_region_transition(post.region, target)
            or action.shape is not shape
            or target_post.required_shape not in (None, post.owner_piece_shape)
        ):
            continue
        branch = deepcopy(game)
        branch.apply_structured_action(action)
        if PostInteraction(target_index, action.shape) in branch.get_legal_actions():
            raise ValueError("An incompatible regional destination was allowed.")
        incompatible.append(DEFAULT_ACTION_CODEC.encode(action))
    return {
        "setup_kind": "regional_permission",
        "round_number": game.round_number,
        "origin_region": origin or "England",
        "target_region": target or "England",
        "permission_city": permission_city,
        "incompatible_target_post": target_index,
        "incompatible_pickups": incompatible,
        "movement_witness": "book2_full_capacity_zero_general_stock",
    }


DEFAULT_PRACTICE_SEED = 921800
DEFAULT_REGIONAL_PRACTICE_SEED = 922800
MAX_PER_COMBINATION = 12
ATTEMPTS_PER_POSITION = 4
MAX_EXISTING = 1000


def save_practice_pairs(
    *, seed=DEFAULT_PRACTICE_SEED, count=1, root=None, held_out_suites=(), britannia_regional=False
):
    """Generate distinct opt-in early or region-permission positions."""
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
    combinations = (
        [
            (3, seats, variant, transition)
            for seats in (3, 4, 5)
            for variant, transition in enumerate(regional_transitions(seats))
        ]
        if britannia_regional
        else [(board, seats, 0, None) for board in (1, 2, 3) for seats in (3, 4, 5)]
    )
    for board, seats, variant, transition in combinations:
        found = 0
        # Separate seed windows by transition, independent of the requested count.
        first_seed = seed + variant * MAX_PER_COMBINATION * ATTEMPTS_PER_POSITION
        for candidate_seed in range(first_seed, first_seed + count * ATTEMPTS_PER_POSITION):
            if candidate_seed in reserved:
                continue
            case = (
                generate_regional_case(seats, candidate_seed, *transition)
                if transition is not None
                else generate_case(board, seats, candidate_seed)
            )
            if case is None:
                continue
            game, pair = _verify_pair(case)
            max_round = MAX_REGIONAL_ROUND if transition is not None else MAX_ROUND
            max_interactions = (
                MAX_REGIONAL_INTERACTIONS if transition is not None else MAX_INTERACTIONS
            )
            if (
                game.round_number > max_round
                or len(pair["prefix"]) > max_interactions
                or any(player.score or player.actions_index for player in game.players)
            ):
                raise ValueError("Generated position exceeds its score, action, or round limits.")
            if transition is not None:
                pair.update(_regional_discovery(game, pair, *transition))
            fingerprint = board_fingerprint(game)
            if fingerprint in seen or existing.get(fingerprint, candidate_seed) != candidate_seed:
                continue
            seen.add(fingerprint)
            pair["board_fingerprint"] = fingerprint
            pair["explicit_bonus_end_turn"] = game.explicit_bonus_end_turn
            pair["britannia_rules_version"] = game.britannia_rules_version
            pair["green_city_tribute_rules_version"] = game.green_city_tribute_rules_version
            positions.append((game, pair))
            found += 1
            if found == count:
                break
        if found < count:
            cell = {"map": board, "players": seats, "found": found, "requested": count}
            if transition is not None:
                cell.update(
                    origin_region=transition[0] or "England",
                    target_region=transition[1] or "England",
                )
            missing.append(cell)
    verify_practice_disjoint((game for game, _pair in positions), held_out_suites)
    return {
        "purpose": "move_claim_practice",
        **(
            {
                "setup_kind": "regional_permission",
                "training_readiness": "not_verified",
                "movement_witness": "book2_full_capacity_zero_general_stock",
            }
            if britannia_regional
            else {}
        ),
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
        "--count",
        type=int,
        help="Max boards per map/player, or per seat count/transition for Britannia",
    )
    parser.add_argument("--held-out-suite", type=Path, action="append", default=[])
    parser.add_argument("--save-practice", action="store_true")
    parser.add_argument(
        "--britannia-regional",
        action="store_true",
        help="Save low-score regional-permission practice (up to round 8)",
    )
    args = parser.parse_args(argv)
    if args.save_practice:
        default_seed = (
            DEFAULT_REGIONAL_PRACTICE_SEED if args.britannia_regional else DEFAULT_PRACTICE_SEED
        )
        try:
            result = save_practice_pairs(
                seed=default_seed if args.seed is None else args.seed,
                count=1 if args.count is None else args.count,
                held_out_suites=args.held_out_suite,
                britannia_regional=args.britannia_regional,
            )
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return
    if args.count is not None or args.held_out_suite or args.britannia_regional:
        parser.error("--count, --held-out-suite and --britannia-regional require --save-practice")
    if args.seed is not None and args.seed not in {case[2] for case in CASES}:
        parser.error("Choose a known diagnostic seed, or add --save-practice to generate boards")
    cases = [case for case in CASES if args.seed is None or case[2] == args.seed]
    pairs = [verify_pair(case) for case in cases]
    print(json.dumps({"purpose": "move_claim_diagnostic", "pairs": pairs}, indent=2))


if __name__ == "__main__":
    main()
