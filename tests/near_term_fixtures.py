"""Shared immutable witnesses for tests that inspect or replay generated positions."""

from functools import cache
import pickle

from training.balanced_state_generator import EndingCondition
from training.near_term_win import generate_near_term_win


@cache
def _witness_bytes(seed, capacity, player_count, map_num, max_attempts, ending_condition):
    witness = generate_near_term_win(
        seed,
        capacity=capacity,
        player_count=player_count,
        map_num=map_num,
        max_attempts=max_attempts,
        ending_condition=ending_condition,
    )
    return pickle.dumps(witness, protocol=pickle.HIGHEST_PROTOCOL)


def shared_near_term_win(
    seed,
    *,
    capacity=4,
    player_count=3,
    map_num=1,
    max_attempts=60,
    ending_condition=EndingCondition.NEAR_SCORE,
):
    """Restore a fresh witness; generation/determinism tests should call the generator."""
    return pickle.loads(
        _witness_bytes(
            seed, capacity, player_count, map_num, max_attempts, EndingCondition(ending_condition)
        )
    )
