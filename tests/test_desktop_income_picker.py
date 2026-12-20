"""The mouse picker commits only a confirmed, legal whole Income action."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pygame

from drawing.game_window import GameWindow
from drawing.win_odds import WIN_ODDS_WIDTH
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE, CONTROL
from game.game_config import GameConfiguration
from game.persistence import load_game
from game.action_codec import DEFAULT_ACTION_CODEC
from game.structured_actions import BonusMarkerInteraction
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker
from tests.test_htn_export_base import play_supported_match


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
            button = (
                window.layout.action_rects[key]
                if type(key) is int
                else window.income_picker.buttons[key]
            )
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

    def test_final_income_keeps_move_three_and_end_turn_available(self):
        marker = DEFAULT_ACTION_CODEC.encode(
            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["Move3"])
        )
        for clicks, expected in (([576], (3, 0)), (["open", (1, 0), "take"], (1, 0)), (None, None)):
            with self.subTest(clicks=clicks):
                window = self.make_window()
                game = window.game
                actor = game.current_player
                game.apply_action(576)
                post = next(
                    post
                    for route in game.selected_map.routes
                    for post in route.posts
                    if post.required_shape in (None, "square")
                )
                opponent = game.players[1]
                post.claim(opponent, "square")
                opponent.personal_supply_squares -= 1
                actor.bonus_markers.append(BonusMarker("Move3"))

                if clicks is None:
                    window._apply_action(576)
                    self.assertIs(game.current_player, opponent)
                    self.assertEqual(window._htn_actions, [576])
                    continue

                self.click_sequence(window, clicks)

                self.assertIs(game.current_player, actor)
                self.assertIs(game.turn_phase, TurnPhase.TURN_COMPLETE)
                self.assertIn(marker, window.legal_actions())
                self.assertIn(CONTROL.start + 1, window.legal_actions())
                self.assertEqual(window._htn_actions, [("income-hold", *expected)])
                self.click_sequence(window, [CONTROL.start + 1])
                self.assertIs(game.current_player, opponent)

    def test_save_reload_preserves_held_income_and_legacy_keeps_advancing(self):
        record, _ = play_supported_match()
        marker = DEFAULT_ACTION_CODEC.encode(
            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["Move3"])
        )
        window = self.make_window(map_num=1)
        for action in record.action_trace[:43]:
            window.game.apply_action(action)
            window._htn_actions.append(action)
        actor = window.game.active_player
        income = record.action_trace[43]
        self.assertEqual(window.game.ordinary_income_action_index(2, 1), income)

        with TemporaryDirectory() as directory:
            held = Path(directory) / "held.hansa"
            legacy = Path(directory) / "legacy.hansa"
            legacy_window = self.make_window(map_num=1)
            for action in record.action_trace[:44]:
                legacy_window._apply_action(action)
            with patch("drawing.game_window.choose_save_file", return_value=legacy):
                legacy_window.save_current_game()
            advanced = load_game(legacy, restore_ai_model=False, restore_desktop_htn=True)
            self.assertNotEqual(advanced.active_player, actor)
            self.assertEqual(advanced._saved_desktop_htn["version"], 1)
            self.assertEqual(advanced._saved_desktop_htn["action_trace"][-1], income)

            self.click_sequence(window, [income])
            with patch("drawing.game_window.choose_save_file", return_value=held):
                window.save_current_game()
            for restore_history in (False, True):
                with self.subTest(restore_history=restore_history):
                    game = load_game(
                        held, restore_ai_model=False, restore_desktop_htn=restore_history
                    )
                    saved_history = getattr(game, "_saved_desktop_htn", None)
                    resumed = GameWindow(game)
                    self.addCleanup(resumed.live_rollouts.close)
                    self.assertEqual(game.active_player, actor)
                    self.assertIs(game.turn_phase, TurnPhase.TURN_COMPLETE)
                    self.assertIn(marker, resumed.legal_actions())
                    self.assertIn(CONTROL.start + 1, resumed.legal_actions())
                    if restore_history:
                        self.assertEqual(saved_history["version"], 2)
                        self.assertEqual(resumed._htn_actions[-1], ("income-hold", 2, 1))
                    else:
                        self.assertIsNone(resumed._htn_actions)

    def test_final_income_with_an_actual_favour_response_is_not_tagged_as_held(self):
        window = self.make_window()
        game = window.game
        actor, opponent = game.players[:2]
        game.apply_action(576)
        post = next(
            post
            for route in game.selected_map.routes
            for post in route.posts
            if post.required_shape in (None, "square")
        )
        post.claim(opponent, "square")
        opponent.personal_supply_squares -= 1
        actor.bonus_markers.append(BonusMarker("Move3"))
        game.OneIncomeIfOthersIncomeOwner = opponent

        self.click_sequence(window, ["open", (1, 0), "take"])

        self.assertIs(game.pending_income_favour_owner, opponent)
        self.assertEqual(window._htn_actions, [("income", 1, 0)])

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
