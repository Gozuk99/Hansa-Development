"""Inspect a fixed saved board without the live game controller."""

import pygame

from drawing.drawing_utils import redraw_window
from drawing.scaled_display import ScaledDisplay
from map_data.constants import TAN


def show_saved_board(game):
    board = game.selected_map
    display = ScaledDisplay(
        (board.map_width + 1100, board.map_height + 36), "Hansa Teutonica | Saved board (read only)"
    )
    display.canvas.fill(TAN)
    redraw_window(display.canvas, game)
    font = pygame.font.Font(None, 28)
    phase = game.turn_phase.value.replace("_", " ")
    text = f"READ ONLY | Turn {game.turn_number} | Seat {game.active_player + 1} | {phase}"
    if game.legacy_britannia_result:
        text += " | Historical scores (old Britannia scoring)"
    display.canvas.blit(font.render(text, True, (30, 25, 20)), (14, board.map_height + 7))
    display.present()

    while True:
        event = pygame.event.wait()
        if event.type == pygame.QUIT or (
            event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
        ):
            return
        if event.type == pygame.VIDEORESIZE:
            display.resize(event.size)
            display.present()
