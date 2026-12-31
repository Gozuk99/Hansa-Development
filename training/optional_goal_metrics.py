"""Completed-game diagnostics, independent of policy and reward calculation."""

from collections import Counter


def optional_goal_snapshot(game):
    prestige = game.selected_map.specialprestigepoints
    return tuple(
        (
            prestige.get_special_prestige_points_for_player(player) if prestige is not None else 0,
            tuple(player.tiles),
            game.get_mission_card_points(player) if game.use_mission_cards else None,
        )
        for player in game.players
    )


def optional_goal_delta(start, game):
    """Count acquired prestige and tiles, not already generated starting gains."""
    end = optional_goal_snapshot(game)
    prestige = tuple(after[0] - before[0] for before, after in zip(start, end, strict=True))
    tiles = tuple(
        tuple(sorted((Counter(after[1]) - Counter(before[1])).elements()))
        for before, after in zip(start, end, strict=True)
    )
    missions = tuple(
        after[2] - before[2] if after[2] is not None and before[2] is not None else None
        for before, after in zip(start, end, strict=True)
    )
    return {
        "prestige_points_by_seat": prestige,
        "tiles_by_seat": tiles,
        "mission_points_change_by_seat": missions,
    }
