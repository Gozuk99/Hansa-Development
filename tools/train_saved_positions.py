"""Practice from selected saved positions and write a separate playable candidate."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.game_runner import configure_simulation_rules  # noqa: E402
from game.persistence import SaveGameError  # noqa: E402
from game.turn_state import TurnPhase  # noqa: E402
from training.practice_overlap import verify_practice_disjoint  # noqa: E402
from training.practice_positions import (  # noqa: E402
    PRACTICE_STAGES,
    load_practice_position,
    message_neutral_position_key,
)
from training.practice_selection import PRACTICE_POOLS, select_practice_positions  # noqa: E402
from training.self_play import (  # noqa: E402
    IncompleteGameError,
    InsufficientPracticeChoices,
    SelfPlayTrainer,
    TrainingRunError,
)


def practice(trainer, starts, *, choices, seed, show=print):
    """Compare first moves from identical starts; learn from complete groups only."""
    groups = 0
    for offset, (label, game) in enumerate(starts):
        trajectories = []
        for rank in range(1, choices + 1):
            trainer.rng.seed(seed + offset)
            try:
                trial = trainer.collect_game(
                    game, saved_practice_rank=rank, saved_practice_top_k=choices
                )
            except InsufficientPracticeChoices as error:
                show(f"{label}, seed {seed + offset}, choice {rank}: not played ({error}).")
                break
            except IncompleteGameError as error:
                show(f"{label}, seed {seed + offset}, choice {rank}: unfinished ({error}).")
                continue
            if trial.completed and trial.decisions:
                trajectories.append(trial)
                winners = ", ".join(str(index + 1) for index in trial.winner_indices)
                show(
                    f"{label}, seed {seed + offset}, choice {rank} "
                    f"(move {trial.action_trace[0]}): finished; winning seats {winners}."
                )
            else:
                show(
                    f"{label}, seed {seed + offset}, choice {rank}: "
                    f"unfinished ({trial.completion_reason})."
                )
        if len(trajectories) == choices:
            trainer.update_model(trajectories)
            groups += 1
            show(f"{label}: trained on all {choices} finished games.")
        else:
            show(f"{label}: {len(trajectories)}/{choices} finished; no training for this group.")
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("positions", nargs="*", type=Path, help="Trusted managed .hansa saves")
    parser.add_argument("--pool", choices=PRACTICE_POOLS)
    parser.add_argument("--map", dest="map_num", type=int, choices=(1, 2, 3))
    parser.add_argument("--players", type=int, choices=(3, 4, 5))
    parser.add_argument("--stage", choices=PRACTICE_STAGES)
    parser.add_argument("--setting", action="append", default=[], metavar="KEY=JSON")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trusted source checkpoint")
    parser.add_argument("--output", required=True, type=Path, help="New playable candidate .pth")
    parser.add_argument("--choices", type=int, choices=(2, 3), default=2)
    parser.add_argument("--seed", type=int, default=124)
    parser.add_argument("--held-out-suite", action="append", type=Path, default=[])
    args = parser.parse_args(argv)

    try:
        if bool(args.pool) == bool(args.positions):
            raise ValueError("Choose explicit saved positions or one --pool")
        if not 1 <= args.limit <= 100:
            raise ValueError("--limit must be between 1 and 100")
        if not args.pool and any((args.map_num, args.players, args.stage, args.setting)):
            raise ValueError("Map, player, stage and setting filters require --pool")
        settings = {}
        for item in args.setting:
            key, separator, value = item.partition("=")
            if not separator or not key or key in settings:
                raise ValueError("Specify each setting once as KEY=JSON")
            settings[key] = json.loads(value)
        output = args.output.absolute()
        if (
            output.suffix != ".pth"
            or output.exists()
            or output.is_symlink()
            or output.resolve() == (ROOT / "hansa_nn_model.pth").resolve()
            or any(
                output.resolve().is_relative_to((ROOT / "training_output" / name).resolve())
                for name in (
                    "expanded_owner_wide",
                    "expanded_owner_input",
                    "expanded_owner_post_symmetry",
                    "archive",
                    "backups",
                )
            )
        ):
            raise ValueError("Choose a new .pth path, not the game's default model")
        if args.pool:
            selected = select_practice_positions(
                pool=args.pool,
                map_num=args.map_num,
                players=args.players,
                stage=args.stage,
                settings=settings,
                limit=args.limit,
                selection_seed=(
                    args.seed
                    if not any((args.map_num, args.players, args.stage, settings))
                    else None
                ),
            )
        else:
            selected = [(path, load_practice_position(path)[0]) for path in args.positions]
        if not selected:
            raise ValueError("No saved positions match these filters")

        starts = []
        positions = set()
        for path, game in selected:
            if game.game_end or game.turn_phase is not TurnPhase.ACTIONS:
                raise ValueError(f"{path.name}: choose a normal-action position before game over")
            # Loaded snapshots are private in-memory copies. Refuse an unknown
            # legacy mid-turn permission history before opening the checkpoint.
            try:
                configure_simulation_rules(
                    game, explicit_bonus_end_turn=True, britannia_rules_version=1
                )
            except ValueError as error:
                raise ValueError(f"{path.name}: {error}") from error
            if not args.pool:
                key = message_neutral_position_key(game)
                if key in positions:
                    raise ValueError(f"{path.name}: the same saved position was selected twice")
                positions.add(key)
            starts.append((path.name, game))

        verify_practice_disjoint((game for _, game in starts), args.held_out_suite)
        trainer = SelfPlayTrainer.from_checkpoint(args.checkpoint)
        # Report positions as they finish, including when output is redirected to a log.
        groups = practice(
            trainer,
            starts,
            choices=args.choices,
            seed=args.seed,
            show=lambda message: print(message, flush=True),
        )
        if not groups:
            raise ValueError("No group finished all its games; no candidate was written")

        # Publish only after a complete write. Linking fails instead of replacing a file.
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as staging:
            candidate = trainer.model.save_model(Path(staging) / "candidate.pth")
            os.link(candidate, output)
    except (OSError, SaveGameError, TrainingRunError, ValueError) as error:
        parser.exit(2, f"Cannot train saved positions: {error}\n")
    print(f"Saved candidate after training on {groups}/{len(starts)} position groups: {output}")


if __name__ == "__main__":
    main()
