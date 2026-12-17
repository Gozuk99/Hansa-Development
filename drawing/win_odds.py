"""Render an even opening and clearly labeled rule-based win outlook."""

import pygame

from map_data.constants import COLOR_NAMES

WIN_ODDS_WIDTH = 136


def draw_win_odds(canvas, font, game, *, opening, status="unavailable", result=None):
    panel = pygame.Rect(0, 0, WIN_ODDS_WIDTH, canvas.get_height())
    pygame.draw.rect(canvas, (245, 238, 218), panel)
    pygame.draw.line(
        canvas, (45, 38, 30), (panel.right - 1, 0), (panel.right - 1, panel.bottom - 1), 1
    )

    def label(text, x, y):
        canvas.blit(font.render(text, True, (30, 25, 20)), (x, y))

    first_row = 62
    finish = None if opening or game.game_end or result is None else result.finish
    if game.game_end:
        label("Final scores", 9, 12)
        values = [(player, player.final_score) for player in game.players]
    elif opening:
        label("Win outlook", 9, 12)
        label("Even = 1.0", 9, 33)
        values = [(player, 1.0) for player in game.players]
    elif finish is not None:
        label("Win this turn", 9, 12)
        label("If line is played", 9, 33)
        label("Final points", 9, 54)
        first_row = 81
        values = list(zip(game.players, finish.final_scores, strict=True))
    elif result is not None:
        label("Win outlook", 9, 12)
        label(f"{result.completed} rule games", 9, 33)
        leaders = sorted(result.shares, reverse=True)
        close = leaders[0] - leaders[1] <= 2 / result.completed
        label("Close lead" if close else "Rough estimate", 9, 54)
        label("– = no wins seen", 9, 75)
        first_row = 100
        values = [
            (player, len(game.players) * share)
            for player, share in zip(game.players, result.shares, strict=True)
        ]
    else:
        label("Win outlook", 9, 12)
        label("Estimating…" if status == "running" else "Unavailable", 9, 33)
        values = [(player, None) for player in game.players]

    values.sort(
        key=lambda row: (
            finish is not None and row[0].order != finish.winner_seat,
            -(row[1] or 0),
            row[0].order,
        )
    )
    for index, (player, value) in enumerate(values):
        y = first_row + index * 25
        if finish is not None and player.order == finish.winner_seat:
            pygame.draw.rect(canvas, (223, 215, 185), (5, y - 3, WIN_ODDS_WIDTH - 11, 21))
        pygame.draw.rect(canvas, player.color, (9, y, 10, 13))
        color = COLOR_NAMES.get(player.color, f"P{player.order}")
        label(color.title(), 24, y)
        if value is not None:
            if game.game_end or finish is not None:
                value_text = str(value)
            elif opening:
                value_text = f"{value:.1f}"
            else:
                value_text = f"~{value:.1f}" if value else "–"
            label(value_text, 90, y)
