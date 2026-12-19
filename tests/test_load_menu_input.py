"""Native load dialogs do not pass stale input back to the menu."""

from pathlib import Path
import unittest
from unittest.mock import patch

import pygame

from drawing.new_game_menu import FreshGame, NewGameMenu, NewGameMenuState


class LoadMenuInputTests(unittest.TestCase):
    def setUp(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)

    def menu(self):
        menu = NewGameMenu(NewGameMenuState(seed=124))
        menu.display.resize(menu.display.logical_size)
        return menu

    def click(self, menu, handler):
        button = next(rect for rect, action in menu.buttons if action == handler)
        width, height = menu.display.logical_size
        target = menu.display.presentation_rect()
        position = (
            target.x + round(button.centerx * target.width / width),
            target.y + round(button.centery * target.height / height),
        )
        return pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=position)

    def test_load_cancel_or_failure_ignores_queued_start_then_accepts_fresh_click(self):
        for filename in (None, Path("synthetic.hansa")):
            with self.subTest(filename=filename):
                menu = self.menu()
                rendered_errors = []
                size = (1024, 500)

                def events():
                    rendered_errors.append(menu.error)
                    if len(rendered_errors) == 1:
                        return [
                            self.click(menu, menu._load_saved_game),
                            self.click(menu, menu._start),
                            pygame.event.Event(pygame.VIDEORESIZE, size=size),
                        ]
                    self.assertEqual(menu.display.window.get_size(), size)
                    return [self.click(menu, menu._start)]

                with (
                    patch("drawing.new_game_menu.choose_load_file", return_value=filename),
                    patch.object(Path, "read_text", return_value="{invalid JSON"),
                    patch("pygame.event.get", side_effect=events),
                ):
                    result = menu.run()
                self.assertIsInstance(result, FreshGame)
                self.assertEqual(len(rendered_errors), 2)
                self.assertEqual(
                    "Could not read saved game" in rendered_errors[1], filename is not None
                )

    def test_native_close_still_wins_in_the_load_dialog_batch(self):
        menu = self.menu()

        def events():
            return [
                self.click(menu, menu._load_saved_game),
                self.click(menu, menu._start),
                pygame.event.Event(pygame.QUIT),
            ]

        with (
            patch("drawing.new_game_menu.choose_load_file", return_value=None),
            patch("pygame.event.get", side_effect=events) as get,
        ):
            self.assertIsNone(menu.run())
        get.assert_called_once()
        self.assertIsNone(menu.result)
