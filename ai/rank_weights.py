"""Rank-based choice weights shared by desktop play and training."""

from functools import cache
import math


@cache
def inverse_sqrt_rank_weights(count):
    """Return unnormalized 1/sqrt(rank) weights for one-indexed ranks."""
    if count < 1:
        raise ValueError("Rank weight count must be positive")
    return tuple(1.0 / math.sqrt(rank) for rank in range(1, count + 1))


@cache
def normalized_rank_weights(count):
    """Return normalized inverse-square-root probabilities for ranked choices."""
    weights = inverse_sqrt_rank_weights(count)
    total = sum(weights)
    return tuple(weight / total for weight in weights)
