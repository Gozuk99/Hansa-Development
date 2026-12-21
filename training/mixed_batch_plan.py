"""Validate the fixed inputs for an isolated 250-fresh / 250-saved experiment.

This planner does not play, train, publish, choose a pool, or write checkpoints.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from game.action_groups import unmasked_action_groups
from game.game_runner import configure_simulation_rules
from game.turn_state import TurnPhase
from training.practice_overlap import verified_holdout, verify_practice_disjoint
from training.practice_positions import (
    load_practice_position,
    message_neutral_position_key,
    practice_position_metadata,
)
from training.training_balance import CONFIGURATIONS, configuration_at

FRESH_GAMES = 250
SAVED_PAIRS = 125
SAVED_RANKS = (1, 2)
PLAN_VERSION = 1


@dataclass(frozen=True)
class SavedStart:
    path: Path
    file_sha256: str
    position_key: str
    map_num: int
    player_count: int
    setup_seed: int


@dataclass(frozen=True)
class MixedBatchPlan:
    seed: int
    starts: tuple[SavedStart, ...]
    holdout_id: str
    holdout_origins: frozenset[tuple[int, int, int]]

    @property
    def identity(self):
        """Pin ordered saved inputs and policy without tying them to a folder."""
        data = (
            PLAN_VERSION,
            self.seed,
            FRESH_GAMES,
            SAVED_RANKS,
            self.holdout_id,
            tuple((slot.file_sha256, slot.position_key) for slot in self.starts),
        )
        return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()

    def fresh_configurations(self, batch_offset=0):
        """Start on a full block so every batch's nine strata stay balanced."""
        if type(batch_offset) is not int or batch_offset < 0:
            raise ValueError("Mixed batch offset must be a nonnegative integer")
        size = len(CONFIGURATIONS)
        blocks_per_batch = (FRESH_GAMES + size - 1) // size
        start = batch_offset * blocks_per_batch * size
        return tuple(configuration_at(self.seed, start + index) for index in range(FRESH_GAMES))

    def counts(self):
        """Report planned quotas, not attempted or completed training games."""
        return {
            "fresh_games": FRESH_GAMES,
            "saved_pairs": len(self.starts),
            "saved_games": len(self.starts) * len(SAVED_RANKS),
        }


def _file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def build_mixed_batch_plan(paths, *, seed, evaluation_suite, practice_root=None):
    """Validate only the explicitly listed, trusted managed practice starts."""
    paths = tuple(Path(path) for path in paths)
    if len(paths) != SAVED_PAIRS:
        raise ValueError(f"Choose exactly {SAVED_PAIRS} saved practice positions, not {len(paths)}")
    if evaluation_suite is None:
        raise ValueError("Choose the evaluation suite so its positions can be excluded")
    starts, games = [], []
    positions, origins = set(), set()
    for path in paths:
        # The managed reader rejects retired, review-only and linked paths.
        practice_position_metadata(path, root=practice_root)
        before = _file_sha256(path)
        game, _ = load_practice_position(path, root=practice_root)
        if _file_sha256(path) != before:
            raise ValueError(f"{path.name}: save changed while checking it")
        if game.game_end or game.turn_phase is not TurnPhase.ACTIONS:
            raise ValueError(f"{path.name}: choose an active normal-action position")
        # Preserve the identity of the original saved board, but validate
        # the decisions it will actually expose under current training rules.
        key = message_neutral_position_key(game)
        try:
            configure_simulation_rules(
                game, explicit_bonus_end_turn=True, britannia_rules_version=1
            )
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error
        legal = tuple(i for i, enabled in enumerate(game.ai_action_mask()) if enabled)
        if len(unmasked_action_groups(game, legal)) < len(SAVED_RANKS):
            raise ValueError(f"{path.name}: two distinct legal choices are required")
        if key in positions:
            raise ValueError(f"{path.name}: the same board was selected twice")
        if type(game.seed) is not int:
            raise ValueError(f"{path.name}: no verifiable original setup seed")
        origin = (game.map_num, len(game.players), game.seed)
        if origin in origins:
            raise ValueError(f"{path.name}: choose only one position from each starting setup")
        starts.append(SavedStart(path.absolute(), before, key, *origin))
        positions.add(key)
        origins.add(origin)
        games.append(game)
    missing = set(CONFIGURATIONS) - {(slot.map_num, slot.player_count) for slot in starts}
    if missing:
        labels = ", ".join(f"map {board}/{seats} players" for board, seats in sorted(missing))
        raise ValueError(f"Saved positions must cover all maps and player counts; missing {labels}")
    held_out, holdout_id = verified_holdout((evaluation_suite,), pin_assets=True)
    verify_practice_disjoint(games, held_out=held_out)
    return MixedBatchPlan(seed, tuple(starts), holdout_id, held_out)


def verify_mixed_plan_resume(plan, saved_identity):
    """Do not drop, change, or reorder a plan once recorded in a checkpoint."""
    if saved_identity is not None and (plan is None or plan.identity != saved_identity):
        raise ValueError("The mixed batch requires the same saved positions in the same order")
