from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import pygame

from drawing import game_window
from drawing.game_window import GameWindow
from game.game_config import GameConfiguration
from tests.htn_fixtures import base_seed_124_record


class DesktopExportControlsTests(unittest.TestCase):
    def setUp(self):
        pygame.font.init()

    def window(self, game, actions):
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.screen = pygame.Surface(
            (game.selected_map.map_width + 1100, game.selected_map.map_height)
        )
        window.font = Mock(wraps=pygame.font.Font(None, 22))
        window._htn_actions = actions
        window._htn_favours = None
        window.htn_status = window.save_status = window.practice_status = ""
        window.draw_suggestions = Mock()
        window.draw_context_choices = Mock()
        return window

    def test_save_stays_available_when_export_is_known_unavailable(self):
        for settings, expected in (
            ({}, "No verified move history to export"),
            ({"use_mission_cards": True}, "HTN unavailable: Mission Cards"),
            ({"use_promo_markers": True}, "HTN unavailable: promo markers"),
            (
                {"randomize_starting_bonus_marker_locations": True},
                "HTN unavailable: random starters",
            ),
        ):
            with self.subTest(settings=settings):
                game = GameConfiguration(seed=124, **settings).create_game()
                window = self.window(game, None)
                window.draw_turn_panel(())
                self.assertTrue(window.save_rect.width)
                self.assertFalse(window.htn_rect.width)
                self.assertNotIn(
                    expected, [call.args[0] for call in window.font.render.call_args_list]
                )
                game.game_end = True
                window.draw_turn_panel(())
                self.assertTrue(window.save_rect.width)
                self.assertEqual(window.htn_rect.width, 0)
                self.assertEqual(window.learning_rect.width, 0)
                labels = [call.args[0] for call in window.font.render.call_args_list]
                self.assertIn(expected, labels)
                self.assertNotIn("Export HTN…", labels)
                with patch.object(game_window, "choose_htn_file") as picker:
                    window.export_completed_htn()
                picker.assert_not_called()
                self.assertEqual(window.htn_status, expected)

    def test_completed_verified_recording_still_has_export_and_native_save(self):
        record = base_seed_124_record()
        window = self.window(record.replay(), list(record.action_trace))
        window.draw_turn_panel(())
        self.assertTrue(window.save_rect.width)
        self.assertTrue(window.htn_rect.width)
        with (
            patch.object(game_window, "choose_htn_file", return_value=Path("chosen.htn")) as picker,
            patch("notation.export_file.write_htn") as write,
        ):
            window.export_completed_htn()
        picker.assert_called_once()
        write.assert_called_once()
        self.assertEqual(write.call_args.args[0], Path("chosen.htn"))
        self.assertEqual(window.htn_status, "HTN saved: chosen.htn")

    def test_save_export_and_learning_ignore_queued_clicks_but_process_resize_and_close(self):
        game = GameConfiguration(seed=124).create_game()
        game.game_end = True
        for action, rect in (
            ("save_current_game", "save_rect"),
            ("export_completed_htn", "htn_rect"),
            ("save_completed_for_learning", "learning_rect"),
        ):
            with self.subTest(action=action):
                window = self.window(game, [])
                window.legal_actions = Mock(return_value=[])
                window.display = Mock()
                window.live_rollouts = Mock()
                window.clock = Mock()
                window.draw_evaluation = Mock(return_value=None)
                window.draw_score_panel = Mock()
                window.select_score_row = Mock(return_value=False)
                window.map_position = lambda pos: pos
                handlers = (
                    "save_current_game",
                    "export_completed_htn",
                    "save_completed_for_learning",
                )
                for handler in handlers:
                    setattr(window, handler, Mock())
                window.draw_turn_panel(())
                self.assertTrue(getattr(window, rect).width)
                points = (
                    getattr(window, rect).center,
                    window.save_rect.center,
                    window.htn_rect.center,
                    window.learning_rect.center,
                )
                clicks = [
                    pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=pos)
                    for pos in (points[0], *points)
                ]
                batches = (
                    [*clicks, pygame.event.Event(pygame.VIDEORESIZE, size=(1024, 600))],
                    [clicks[0], pygame.event.Event(pygame.QUIT)],
                )
                with (
                    patch.object(pygame.event, "get", side_effect=batches) as get,
                    patch.object(game_window, "redraw_window"),
                    patch.object(game_window, "draw_end_game"),
                    patch.object(game_window, "capture_outlook", return_value=None),
                ):
                    window._run()
                self.assertEqual(
                    [getattr(window, handler).call_count for handler in handlers],
                    [2 * int(handler == action) for handler in handlers],
                )
                window.display.resize.assert_called_once_with((1024, 600))
                self.assertEqual(get.call_count, 2)
