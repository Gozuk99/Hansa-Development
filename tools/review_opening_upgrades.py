"""Inspect opening Income and ready-to-claim upgrades without playing or training."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.ai_model import HansaNN  # noqa: E402
from ai.observation_encoder import ObservationEncoder  # noqa: E402
from game.action_codec import DEFAULT_ACTION_CODEC  # noqa: E402
from game.action_groups import (  # noqa: E402
    group_mean_scores,
    rank_group_positions,
    unmasked_action_groups,
)
from game.game_config import GameConfiguration, human_players  # noqa: E402
from game.structured_actions import IncomeInteraction  # noqa: E402
from tools.review_evaluation import describe_choice  # noqa: E402
from training.practice_positions import load_practice_position  # noqa: E402
from training.upgrade_practice import available_upgrade_claims  # noqa: E402


def review_position(game, model, *, fresh, top=3, emit=print):
    observation = ObservationEncoder().build(game)
    legal = tuple(observation.legal_action_mask.nonzero().flatten().tolist())
    if not legal:
        raise ValueError("Position has no legal actions to review")
    groups = unmasked_action_groups(game, legal)
    with torch.inference_mode():
        output = model(observation.features.float().unsqueeze(0))
    q_values, policy_logits = output.q_values[0].tolist(), output.policy_logits[0].tolist()
    q_means = group_mean_scores(q_values, groups)
    ranked = rank_group_positions(q_means, len(groups))
    ranks = {index: rank for rank, position in enumerate(ranked, 1) for index in groups[position]}
    emit(f"Map {game.map_num}, {len(game.players)} players, seat {game.current_player_index + 1}")
    emit("Raw legal choices, before training masks or exploration. No move was played.")
    for rank, position in enumerate(ranked[:top], 1):
        representative = max(groups[position], key=lambda index: q_values[index])
        emit(
            f"Q rank {rank}: {describe_choice(game, representative)}; group Q {q_means[position]:.3f}"
        )
    if fresh:
        targets = (
            (index, describe_choice(game, index))
            for index in legal
            if isinstance(DEFAULT_ACTION_CODEC.decode(index), IncomeInteraction)
        )
    else:
        targets = (
            (claim["action_index"], f"{' to '.join(claim['route'])} for {claim['upgrade']}")
            for claim in available_upgrade_claims(game, legal)
        )
    for index, label in targets:
        emit(
            f"{label}: Q rank {ranks[index]}/{len(groups)}, "
            f"raw Q {q_values[index]:.3f}, raw policy logit {policy_logits[index]:.3f}"
            + ("; top-ranked group" if ranks[index] == 1 else "")
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Trusted local playable model")
    parser.add_argument("--position", type=Path, help="A managed upgrade-claim practice save")
    parser.add_argument("--map", type=int, choices=(1, 2, 3), dest="map_num")
    parser.add_argument("--players", type=int, choices=(3, 4, 5))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    if args.position and any(
        value is not None for value in (args.map_num, args.players, args.seed)
    ):
        parser.error("Choose a saved position or fresh-game options, not both")
    if not args.model.is_file():
        parser.error("The specified playable model file does not exist")
    if args.position:
        game, metadata = load_practice_position(args.position)
        if metadata["source"] != "upgrade_claims":
            parser.error("Choose a managed upgrade-claim practice save")
    else:
        players = args.players or 4
        game = GameConfiguration(
            map_num=args.map_num or 2,
            player_count=players,
            player_controls=human_players(players),
            seed=124 if args.seed is None else args.seed,
        ).create_game()
    game.set_interactive_errors(False)
    review_position(game, HansaNN(model_file=args.model), fresh=args.position is None)


if __name__ == "__main__":
    main()
