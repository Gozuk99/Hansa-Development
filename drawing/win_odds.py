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
        suffix = ""
    elif opening:
        label("Win odds", 9, 12)
        label("Equal opening", 9, 33)
        values = [(player, 100 / len(game.players)) for player in game.players]
        suffix = "%"
    else:
        label("Win odds", 9, 12)
        label("Unavailable", 9, 33)
        values = [(player, None) for player in game.players]
        suffix = ""

    values.sort(key=lambda row: (-(row[1] or 0), row[0].order))
    for index, (player, value) in enumerate(values):
        y = 62 + index * 25
        pygame.draw.rect(canvas, player.color, (9, y, 10, 13))
        color = COLOR_NAMES.get(player.color, f"P{player.order}")
        label(color.title(), 24, y)
        if value is not None:
            label(f"{value:.1f}".removesuffix(".0") + suffix, 90, y)
