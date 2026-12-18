"""Check eight unmasked Move decisions using one frozen model, without training."""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.action_codec import DEFAULT_ACTION_CODEC  # noqa: E402
from game.invariants import validate_game  # noqa: E402
from game.loaded_state_validation import validate_loaded_game  # noqa: E402
from notation.review import ranked_action_values  # noqa: E402
from training.balanced_state_generator import EndingCondition  # noqa: E402
from training.near_term_win import generate_near_term_win  # noqa: E402
from training.self_play import move_workflow_exploration_categories  # noqa: E402

PRACTICE_CASES = (
    (17, 4, EndingCondition.NEAR_SCORE),
    (20, 5, EndingCondition.NEAR_SCORE),
    (8, 3, EndingCondition.NEAR_COMPLETED_CITIES),
    (10, 3, EndingCondition.NEAR_BONUS_MARKERS),
)


def _add_spare_square(game, target):
    """Leave a legal extra pickup even when the player already holds enough pieces."""
    for route in game.selected_map.routes:
        if route is target:
            continue
        empty = [post for post in route.posts if post.owner is None and post.required_shape is None]
        if len(empty) >= 2:
            break
    else:
        raise ValueError("Practice board needs an unrelated route with two free posts")

    player = game.current_player
    for stock in ("general_stock_squares", "personal_supply_squares"):
        count = getattr(player, stock)
        if count:
            setattr(player, stock, count - 1)
            empty[0].owner, empty[0].owner_piece_shape = player, "square"
            validate_game(game)
            validate_loaded_game(game)
            return
    raise ValueError("Practice player has no stock square for the extra pickup")


def _decision_scores(game, model, known_action, expected_family):
    legal = tuple(DEFAULT_ACTION_CODEC.encode(action) for action in game.get_legal_actions())
    categories = move_workflow_exploration_categories(game, legal)
    if len(categories) != 2:
        raise ValueError("Practice decision must allow both a pickup and a placement")
    pickups, placements = categories
    family = pickups if expected_family == "pickup" else placements
    if not any(known_action in group for group in family):
        raise ValueError("Known winning line does not use the expected family")

    ranked, _ = ranked_action_values(game, model)
    scores = dict(ranked)
    groups = (*pickups, *placements)
    if scores.keys() != set(groups) or not all(math.isfinite(q) for q in scores.values()):
        raise ValueError("Model did not score every legal move choice with a finite Q value")
    pickup_q = max(scores[group] for group in pickups)
    placement_q = max(scores[group] for group in placements)
    gap = pickup_q - placement_q
    if not math.isfinite(gap):
        raise ValueError("Pickup–placement Q gap was not finite")
    return {
        "known_winning_family": expected_family,
        "model_top_family": "pickup" if gap > 0 else "placement" if gap < 0 else "tie",
        "best_pickup_q": pickup_q,
        "best_placement_q": placement_q,
        "pickup_minus_placement_q": gap,
        "pickup_choices": len(pickups),
        "placement_choices": len(placements),
    }


def move_readiness_report(model):
    """Score decisions on the proven line, without playing any model-selected move."""
    decisions = []
    for seed, players, ending in PRACTICE_CASES:
        witness = generate_near_term_win(
            seed, player_count=players, ending_condition=ending, max_attempts=1
        )
        game = witness.game
        player = game.current_player
        player.messages_enabled = False
        target = game.selected_map.routes[witness.target_route_slot]
        _add_spare_square(game, target)
        needed = len(target.posts)
        for step, action in enumerate(witness.action_indices):
            if step in (1, needed):
                decisions.append(
                    {
                        "seed": seed,
                        "players": players,
                        "ending": ending.value,
                        "holding": len(player.holding_pieces),
                        "pieces_needed": needed,
                        **_decision_scores(
                            game, model, action, "placement" if step == needed else "pickup"
                        ),
                    }
                )
            game.apply_ai_action(action)
        if (
            not game.game_end
            or game.end_the_game() != [player]
            or player.paid_actions_spent_this_turn != 2
        ):
            raise ValueError(f"Practice line stopped proving a two-action win for seed {seed}")
    summary = {}
    for family in ("pickup", "placement"):
        observed = [
            row["model_top_family"] for row in decisions if row["known_winning_family"] == family
        ]
        summary[family] = {
            "matching_top_choices": observed.count(family),
            "ties": observed.count("tie"),
            "decisions": len(observed),
        }
    return {"summary": summary, "decisions": decisions}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-model", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{64}", args.expected_sha256):
        parser.error("--expected-sha256 must be a lowercase SHA-256 digest")

    from ai.ai_model import HansaNN

    try:
        with args.trusted_model.open("rb") as checkpoint:
            digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
            if digest != args.expected_sha256:
                raise ValueError("Checkpoint does not match the expected SHA-256")
            checkpoint.seek(0)
            model = HansaNN()
            model.load_model(checkpoint)
            model.eval()
        with redirect_stdout(io.StringIO()):
            report = move_readiness_report(model)
        print(json.dumps({"checkpoint_sha256": digest, **report}, indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
        parser.exit(1, f"Move check stopped: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
