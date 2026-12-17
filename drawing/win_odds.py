"""Render the opening estimate without implying a live win prediction."""

import pygame

from map_data.constants import COLOR_NAMES

WIN_ODDS_WIDTH = 136


def draw_win_odds(canvas, font, game, *, opening):
    panel = pygame.Rect(0, 0, WIN_ODDS_WIDTH, canvas.get_height())
    pygame.draw.rect(canvas, (245, 238, 218), panel)
    pygame.draw.line(
        canvas, (45, 38, 30), (panel.right - 1, 0), (panel.right - 1, panel.bottom - 1), 1
    )

    def label(text, x, y):
        canvas.blit(font.render(text, True, (30, 25, 20)), (x, y))

    if game.game_end:
        label("Final scores", 9, 12)
        values = [(player, player.final_score) for player in game.players]
    elif opening:
        label("Win outlook", 9, 12)
        label("Even = 1.0", 9, 33)
        values = [(player, 1.0) for player in game.players]
    else:
        label("Win outlook", 9, 12)
        label("Unavailable", 9, 33)
        values = [(player, None) for player in game.players]

    values.sort(key=lambda row: (-(row[1] or 0), row[0].order))
    for index, (player, value) in enumerate(values):
        y = 62 + index * 25
        pygame.draw.rect(canvas, player.color, (9, y, 10, 13))
        color = COLOR_NAMES.get(player.color, f"P{player.order}")
        label(color.title(), 24, y)
        if value is not None:
            value_text = str(value) if game.game_end else f"{value:.1f}"
            label(value_text, 90, y)
