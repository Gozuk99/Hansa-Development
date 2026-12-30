"""Public game progress and local ability-development learning rewards."""

from game.game_info import GAME_END_SCORE
from map_data.constants import (
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    PRIVILEGE_COLORS,
)

INTERMEDIATE_REWARDED_ABILITIES = ("privilege", "book", "actions", "bank")
ABILITY_UPGRADE_PIECE_REWARD = 25.0
FIRST_ACTIONS_OPENING_REWARD = 600.0
OTHER_ABILITY_OPENING_REWARD = 450.0

_ABILITY_TRACKS = (
    tuple(PRIVILEGE_COLORS),
    tuple(BOOK_OF_KNOWLEDGE_MAX_VALUES),
    tuple(range(len(ACTIONS_MAX_VALUES))),
    tuple(BANK_MAX_VALUES),
)


def remaining_development_fraction(game):
    """Remaining share of the closest of three public game-ending conditions."""
    if game.game_end or game.game_end_pending_immediate_resolution:
        return 0.0
    board = game.selected_map
    original_pool = sum(board.STANDARD_BONUS_MARKER_SUPPLY.values())
    return max(
        0.0,
        min(
            1.0,
            (GAME_END_SCORE - max(player.score for player in game.players)) / GAME_END_SCORE,
            len(board.bonus_marker_pool) / original_pool,
            (board.max_full_cities - game.current_full_cities_count) / board.max_full_cities,
        ),
    )


def ability_upgrade_reward(values_before, values_after, *, fraction):
    """Keep actual piece receipts fixed; scale future value for non-final steps."""
    if values_before == values_after:
        return 0.0
    scale = max(0.0, min(1.0, float(fraction)))
    total = 0.0
    for ability, track, before, after in zip(
        INTERMEDIATE_REWARDED_ABILITIES, _ABILITY_TRACKS, values_before, values_after
    ):
        start, end = track.index(before), track.index(after)
        for i in range(start + 1, end + 1):
            # Player.perform_upgrade releases one piece on every successful advance.
            total += ABILITY_UPGRADE_PIECE_REWARD
            if i == len(track) - 1:
                continue  # Final ability steps retain only the actual piece receipt.
            maximum = (
                FIRST_ACTIONS_OPENING_REWARD
                if ability == "actions" and i == 1
                else OTHER_ABILITY_OPENING_REWARD
            )
            # Preserve the established early-game preference through midpoint.
            # Then reduce the future-use increment smoothly to zero.
            halfway = maximum - 50.0
            if scale >= 0.5:
                total += maximum - 100.0 * (1.0 - scale) - ABILITY_UPGRADE_PIECE_REWARD
            else:
                total += (halfway - ABILITY_UPGRADE_PIECE_REWARD) * (2.0 * scale)
    return float(total)
