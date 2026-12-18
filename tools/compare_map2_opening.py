"""Compare two forced first choices with the same frozen desktop Hard policy."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError
import re
from random import Random
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC  # noqa: E402
from game.action_groups import unmasked_action_groups  # noqa: E402
from game.game_config import (  # noqa: E402
    AI_DIFFICULTY_TOP_K,
    PlayerControl,
    choose_ranked_ai_action,
)
from game.game_runner import GameRunError, create_headless_game, legal_action_indices  # noqa: E402
from game.invariants import validate_game  # noqa: E402
from game.structured_actions import IncomeInteraction, PostInteraction  # noqa: E402

MAP, PLAYERS = 2, 4
INCOME = CODEC.encode(IncomeInteraction(0))


class FrozenHardPolicy:
    """Use the same legal choices, scoring and grouped picker as desktop Hard."""

    def __init__(self, model):
        from ai.observation_encoder import ObservationEncoder

        self.model = model
        self.encoder = ObservationEncoder()

    def __call__(self, game, legal, rng):
        import torch

        state = self.encoder.get_game_state(game, observer_index=game.active_player).float()
        with torch.inference_mode():
            scores = self.model.forward_q(state.unsqueeze(0)).squeeze(0).tolist()
        ranked = [(action, scores[action]) for action in legal]
        if any(not isfinite(score) for _, score in ranked):
            raise GameRunError("Frozen model gave a non-finite score for a legal move")
        return choose_ranked_ai_action(
            ranked, PlayerControl.HARD, rng, groups=unmasked_action_groups(game, legal)
        )


def load_frozen_policy(path, expected_sha256):
    """Hash the actual bytes passed to the existing weights-only model loader."""
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Model SHA-256 does not match the requested checkpoint")

    from ai.ai_model import HansaNN

    model = HansaNN()
    model.load_model(BytesIO(payload))
    model.eval()
    model.requires_grad_(False)
    return FrozenHardPolicy(model)


def play_branch(seed, forced_action, policy, max_actions):
    game = create_headless_game(MAP, PLAYERS, seed)
    actor = game.players[0]
    supply_before = [actor.personal_supply_squares, actor.personal_supply_circles]
    opening_bank = actor.bank
    legal = legal_action_indices(game)
    if forced_action not in legal:
        raise GameRunError(f"Seed {seed}: forced opening action {forced_action} is not legal")
    route = None
    if forced_action != INCOME:
        action = CODEC.decode(forced_action)
        if not isinstance(action, PostInteraction):
            raise GameRunError("The placement action must choose an empty post")
        selected_route, post = game.post_context(action.post_slot)
        if post.owner is not None:
            raise GameRunError("The placement action must choose an empty post")
        route = [city.name for city in selected_route.cities]
    game.apply_ai_action(forced_action)
    validate_game(game)
    if actor.paid_actions_spent_this_turn != 1:
        raise GameRunError("The opening did not spend exactly one action")
    supply_after = [actor.personal_supply_squares, actor.personal_supply_circles]

    # Forced choices consume no policy randomness. Every seat begins the same
    # independent stream in both branches, even if their later boards differ.
    rng = [Random(f"{seed}:{seat}") for seat in range(PLAYERS)]
    interactions = 1
    reason = "action_limit"
    while not game.game_end and interactions < max_actions:
        legal = legal_action_indices(game)
        if not legal:
            reason = "no_legal_actions"
            break
        action = policy(game, legal, rng[game.active_player])
        if action not in legal:
            raise GameRunError("Continuation selected an illegal action")
        game.apply_ai_action(action)
        validate_game(game)
        interactions += 1
    winners = [player.order for player in game.end_the_game()] if game.game_end else []
    return {
        "forced_action": forced_action,
        "route": route,
        "opening_bank": opening_bank,
        "supply_before": supply_before,
        "supply_after": supply_after,
        "completion_reason": "game_end" if game.game_end else reason,
        "interactions": interactions,
        "turn": game.turn_number,
        "scores": [player.final_score for player in game.players] if game.game_end else None,
        "winner_seats": winners,
        "seat_1_win_credit": int(1 in winners) / len(winners) if winners else None,
    }


def compare_openings(seeds, placement, policy, max_actions):
    rows, complete = [], []
    for seed in seeds:
        with redirect_stdout(sys.stderr):
            income = play_branch(seed, INCOME, policy, max_actions)
            route = play_branch(seed, placement, policy, max_actions)
        rows.append({"seed": seed, "income": income, "placement": route})
        if income["scores"] is not None and route["scores"] is not None:
            complete.append((income, route))
    return {
        "policy": "frozen_desktop_hard_all_seats",
        "top_k": AI_DIFFICULTY_TOP_K[PlayerControl.HARD],
        "map": MAP,
        "players": PLAYERS,
        "seat": 1,
        "action_cap": max_actions,
        "planned_pairs": len(rows),
        "complete_pairs": len(complete),
        "complete_income_games": sum(row["income"]["scores"] is not None for row in rows),
        "complete_placement_games": sum(row["placement"]["scores"] is not None for row in rows),
        "mean_income_minus_placement_score": (
            mean(a["scores"][0] - b["scores"][0] for a, b in complete) if complete else None
        ),
        "mean_income_minus_placement_win_credit": (
            mean(a["seat_1_win_credit"] - b["seat_1_win_credit"] for a, b in complete)
            if complete
            else None
        ),
        "pairs": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trusted frozen model file")
    parser.add_argument("--model-sha256", type=str.lower, required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--placement-action", type=int, required=True)
    parser.add_argument("--max-actions", type=int, default=5_000)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{64}", args.model_sha256):
        parser.error("--model-sha256 must contain 64 hexadecimal digits")
    if len(set(args.seed)) != len(args.seed):
        parser.error("Use each seed once")
    if args.max_actions < 1:
        parser.error("--max-actions must be positive")
    if args.placement_action == INCOME:
        parser.error("--placement-action must differ from Income")
    try:
        policy = load_frozen_policy(args.model, args.model_sha256)
        report = compare_openings(args.seed, args.placement_action, policy, args.max_actions)
    except (EOFError, OSError, UnpicklingError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Cannot compare openings: {error}\n")
    report["model_sha256"] = args.model_sha256
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
