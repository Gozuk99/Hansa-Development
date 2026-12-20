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
    """Draw the paired review and return its selectable rows."""
    ink = (30, 25, 20)

    def label(text, x, y):
        canvas.blit(font.render(text, True, ink), (left + x, top + y))

    label("Previous outlook vs. final points", 9, 0)
    label(comparison.prior_heading, 9, 20)
    label("Previous", 157, 40)
    label("Final", 226, 40)
    targets = []
    for index, row in enumerate(comparison.rows):
        y = 62 + index * 23
        rect = pygame.Rect(left + 5, top + y, 270, 21)
        targets.append((rect, row.seat - 1))
        if row.won:
            pygame.draw.rect(canvas, (223, 215, 185), rect)
        pygame.draw.rect(canvas, row.color, (left + 9, top + y + 3, 11, 13))
        color = COLOR_NAMES[row.color].title()
        label(f"Player {row.seat} · {color}", 24, y)
        label(row.prior, 157, y)
        label(str(row.final_score), 226, y)
    return targets
