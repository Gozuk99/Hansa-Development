"""Compare the last displayed pre-finish outlook with actual standings."""

from dataclasses import dataclass

import pygame

from map_data.constants import COLOR_NAMES


@dataclass(frozen=True)
class DisplayedOutlook:
    heading: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class OutlookReviewRow:
    seat: int
    color: tuple[int, int, int]
    prior: str
    final_score: int
    won: bool


@dataclass(frozen=True)
class OutlookReview:
    prior_heading: str
    rows: tuple[OutlookReviewRow, ...]


def capture_outlook(game, result, *, revision):
    """Call after presenting a current in-game result; skip openings and gaps."""
    if game.game_end or result is None or result.revision != revision:
        return None
    if result.finish is not None:
        return DisplayedOutlook(
            "If line played", tuple(str(score) for score in result.finish.final_scores)
        )
    if result.shares is not None:
        return DisplayedOutlook(
            "Outlook shares", tuple(f"{len(game.players) * share:.2f}" for share in result.shares)
        )
    return None


def compare_outlook(game, snapshot):
    """Build the review only after the game has finalized its official scores."""
    if not game.game_end:
        return None
    winners = {player.order for player in game.end_the_game()}
    values = snapshot.values if snapshot is not None else ("—",) * len(game.players)
    rows = [
        OutlookReviewRow(
            player.order, player.color, prior, player.final_score, player.order in winners
        )
        for player, prior in zip(game.players, values, strict=True)
    ]
    rows.sort(key=lambda row: (not row.won, -row.final_score, row.seat))
    heading = snapshot.heading if snapshot is not None else "No prior outlook"
    return OutlookReview(heading, tuple(rows))


def draw_outlook_review(canvas, font, comparison, *, left, top):
    """Draw a 136 px wide scoreboard inside the caller's expanded panel."""
    ink = (30, 25, 20)

    def label(text, x, y):
        canvas.blit(font.render(text, True, ink), (left + x, top + y))

    label("Last vs. final", 9, 0)
    label(comparison.prior_heading, 9, 20)
    label("Last", 53, 40)
    label("Final", 91, 40)
    for index, row in enumerate(comparison.rows):
        y = 62 + index * 23
        if row.won:
            pygame.draw.rect(canvas, (223, 215, 185), (left + 5, top + y, 125, 21))
        pygame.draw.rect(canvas, row.color, (left + 9, top + y + 3, 11, 13))
        color = COLOR_NAMES.get(row.color, f"P{row.seat}")
        label(color[:3].title(), 24, y)
        label(row.prior, 53, y)
        label(str(row.final_score), 91, y)
