"""Stable map/player rotation shared by generated training plans."""

import random

CONFIGURATIONS = tuple(
    (map_num, player_count) for map_num in (1, 2, 3) for player_count in (3, 4, 5)
)


def configuration_at(seed, index):
    block, offset = divmod(index, len(CONFIGURATIONS))
    configurations = list(CONFIGURATIONS)
    random.Random(seed + block * 1_000_003).shuffle(configurations)
    return configurations[offset]
