"""The mouse picker commits only a confirmed, legal whole Income action."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pygame

from drawing.game_window import GameWindow
from drawing.win_odds import WIN_ODDS_WIDTH
from game.game_config import GameConfiguration
from game.persistence import load_game


class DesktopIncomePickerTests(unittest.TestCase):
    def make_window(self, map_num=2):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        game = GameConfiguration(map_num=map_num, player_count=3, seed=124).create_game()
        window = GameWindow(game, record_htn=True)
        self.addCleanup(window.live_rollouts.close)
        window.clock = Mock()
        window.display.resize(window.display.logical_size)
        return window

    def click_sequence(self, window, keys):
        keys = iter(keys)

        def events():
            key = next(keys, None)
            if key is None:
                return [pygame.event.Event(pygame.QUIT)]
            button = window.income_picker.buttons[key]
            return [
                pygame.event.Event(
                    pygame.MOUSEBUTTONUP,
                    button=1,
                    pos=(button.centerx + WIN_ODDS_WIDTH, button.centery),
                )
            ]

        with patch("pygame.event.get", side_effect=events):
            window.run()

    def test_mouse_selects_one_trader_and_records_exact_amount(self):
        window = self.make_window()
        self.click_sequence(window, ("open", (1, 0), "take"))
        player = window.game.current_player
        self.assertEqual((player.general_stock_squares, player.personal_supply_squares), (5, 6))
        self.assertEqual(player.paid_actions_spent_this_turn, 1)
        self.assertEqual(window._htn_actions, [("income", 1, 0)])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "income.hansa"
            with patch("drawing.game_window.choose_save_file", return_value=path):
                window.save_current_game()
            game = load_game(path, restore_ai_model=False, restore_desktop_htn=True)
            resumed = GameWindow(game)
            self.addCleanup(resumed.live_rollouts.close)
            self.assertEqual(resumed._htn_actions, [("income", 1, 0)])
            self.assertEqual(resumed.game.current_player.general_stock_squares, 5)

    def test_cancel_leaves_position_and_history_untouched(self):
        window = self.make_window()
        self.click_sequence(window, ("open", (1, 0), "cancel"))
        player = window.game.current_player
        self.assertEqual((player.general_stock_squares, player.personal_supply_squares), (6, 5))
        self.assertEqual(player.paid_actions_spent_this_turn, 0)
        self.assertEqual(window._htn_actions, [])

    def test_maximum_choice_keeps_the_existing_ai_index(self):
        window = self.make_window()
        self.click_sequence(window, ("open", (1, 0), (2, 0), (3, 0), "take"))
        self.assertEqual(window.game.current_player.general_stock_squares, 3)
        self.assertEqual(window.game.current_player.paid_actions_spent_this_turn, 1)
        self.assertEqual(window._htn_actions, [576])

    def test_custom_income_does_not_cover_heading_or_suggestions_on_any_map(self):
        for map_num in (1, 2, 3):
            with self.subTest(map=map_num):
                window = self.make_window(map_num)
                window.suggestion = ("Model preference", "First", "Second", "Third")
                window.draw_turn_panel(window.legal_actions())

                button = window.income_picker.buttons["open"]
                panel_x = window.game.selected_map.map_width + 810
                panel = pygame.Rect(panel_x, 10, 280, 488)
                heading_width = window.font.size("Player 1: Human")[0]
                heading = pygame.Rect(panel_x + 10, 20, heading_width, window.font.get_height())
                suggestions = pygame.Rect(panel_x + 10, 336, 260, 54 + window.font.get_height())

                self.assertTrue(panel.contains(button))
                self.assertFalse(button.colliderect(heading))
                self.assertFalse(button.colliderect(suggestions))

                window.display.resize((1024, 500))
                target = window.display.presentation_rect()
                width, height = window.display.logical_size
                scaled_center = (
                    target.x + round((button.centerx + WIN_ODDS_WIDTH) * target.width / width),
                    target.y + round(button.centery * target.height / height),
                )
                self.assertTrue(button.collidepoint(window.map_position(scaled_center)))
