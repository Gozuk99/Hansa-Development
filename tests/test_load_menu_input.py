"""Native load dialogs do not pass stale input back to the menu."""

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import pygame

from drawing.new_game_menu import FreshGame, NewGameMenu, NewGameMenuState
from game.game_config import EMPERORS_FAVOUR_TILES


class LoadMenuInputTests(unittest.TestCase):
    def setUp(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)

    def menu(self):
        menu = NewGameMenu(NewGameMenuState(seed=124))
        menu.clock = Mock()
        menu.display.resize(menu.display.logical_size)
        return menu

    def click(self, menu, handler):
        button = next(rect for rect, action in menu.buttons if action == handler)
        return self.click_at(menu, button.center)

    def click_at(self, menu, center, button=1):
        width, height = menu.display.logical_size
        target = menu.display.presentation_rect()
        position = (
            target.x + round(center[0] * target.width / width),
            target.y + round(center[1] * target.height / height),
        )
        return pygame.event.Event(pygame.MOUSEBUTTONUP, button=button, pos=position)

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

    def test_cancelled_archive_and_question_pickers_ignore_queued_clicks(self):
        for action, picker_name in (
            ("_import_htn", "drawing.htn_review.import_dialog"),
            ("_open_game_analysis", "drawing.new_game_menu.choose_analysis_folder"),
            ("_ask_about_games", "drawing.game_questions.start_question"),
        ):
            with self.subTest(action=action):
                menu = self.menu()
                handler = getattr(menu, action)
                size = (1024, 500)
                with patch(picker_name, return_value=None) as picker:

                    def first_batch():
                        click = self.click(menu, handler)
                        return [
                            click,
                            click,
                            self.click(menu, menu._start),
                            pygame.event.Event(pygame.VIDEORESIZE, size=size),
                        ]

                    def next_batch():
                        picker.assert_called_once()
                        self.assertEqual(menu.display.window.get_size(), size)
                        return [
                            self.click(menu, handler),
                            pygame.event.Event(pygame.QUIT),
                        ]

                    batches = iter((first_batch, next_batch))
                    with patch("pygame.event.get", side_effect=lambda: next(batches)()) as get:
                        self.assertIsNone(menu.run())
                    self.assertEqual(get.call_count, 2)
                    self.assertEqual(picker.call_count, 2)
                    self.assertIsNone(menu.analysis_process)

    def run_one_batch(self, menu, clicks):
        def events():
            return [
                *clicks(),
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN),
            ]

        batches = iter((events, lambda: [pygame.event.Event(pygame.QUIT)]))
        with patch("pygame.event.get", side_effect=lambda: next(batches)()) as get:
            result = menu.run()
        self.assertIsInstance(result, FreshGame)
        get.assert_called_once()
        return result

    def test_queued_mission_click_is_ignored_after_leaving_map_one(self):
        for target_map in (2, 3):
            for initially_enabled in (False, True):
                with self.subTest(target_map=target_map, enabled=initially_enabled):
                    menu = self.menu()
                    menu.state.use_mission_cards = initially_enabled
                    result = self.run_one_batch(
                        menu,
                        lambda: [
                            self.click_at(menu, (609 + (target_map - 1) * 68, 111)),
                            self.click(menu, menu._toggle_missions),
                        ],
                    )
                    self.assertEqual(result.game.map_num, target_map)
                    self.assertFalse(result.game.use_mission_cards)

    def test_queued_manual_choice_is_ignored_after_module_layout_changes(self):
        for module in ("emperor", "promo"):
            for disable in (False, True):
                with self.subTest(module=module, disable=disable):
                    menu = self.menu()
                    if module == "emperor":
                        menu.state.use_emperors_favour = True
                        menu.state.emperor_tile_mode = "manual"
                        toggle = menu._toggle_emperor
                        random_position, old_choice = (437, 466), (205, 539)
                    else:
                        menu.state.use_promo_markers = True
                        menu.state.promo_marker_mode = "manual"
                        toggle = menu._toggle_promos
                        random_position, old_choice = (517, 514), (205, 588)
                    self.run_one_batch(
                        menu,
                        lambda: [
                            self.click(menu, toggle)
                            if disable
                            else self.click_at(menu, random_position),
                            self.click_at(menu, old_choice),
                        ],
                    )
                    self.assertEqual(menu.state.emperor_tiles, [])
                    self.assertEqual(menu.state.promo_markers, [])

    def test_multiple_visible_tile_choices_still_work_in_one_batch(self):
        menu = self.menu()
        menu.state.use_emperors_favour = True
        menu.state.emperor_tile_mode = "manual"
        menu.state.emperor_tiles.append(EMPERORS_FAVOUR_TILES[0])
        self.run_one_batch(
            menu,
            lambda: [
                self.click_at(menu, (490, 539)),
                self.click_at(menu, (775, 539)),
            ],
        )
        self.assertEqual(menu.state.emperor_tiles, list(EMPERORS_FAVOUR_TILES[:3]))
