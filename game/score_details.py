"""Read-only scoring details for the map panel."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreDetails:
    total: int
    categories: dict[str, int]


def score_details(game) -> tuple[ScoreDetails, ...]:
    """Return scores in seat order without exposing live mission points."""
    if game.game_end:
        return tuple(
            ScoreDetails(player.final_score, dict(player.final_score_breakdown))
            for player in game.players
        )

    regions = game.calculate_britannia_region_points() if game.map_num == 3 else {}
    breakdowns = (
        game.projected_score_breakdown(player, regions, include_missions=False)
        for player in game.players
    )
    return tuple(ScoreDetails(sum(scores.values()), scores) for scores in breakdowns)
