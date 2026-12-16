import unittest
from unittest.mock import Mock, patch

import pygame

import hansa_game
from ai.ai_model import HansaNN
from drawing.htn_review import HTNReview, ReviewWindow
from drawing.new_game_menu import NewGameMenu
from game.action_validation import state_fingerprint
from tests.test_htn import HEADER


class HTNReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.font.init()
        cls.model = HansaNN()

    def window(self, text, through=None, *, available=True):
        review = HTNReview.open(HEADER + text, through)
        display = Mock()
        display.canvas = pygame.Surface((3180, 1255))
        display.to_logical.side_effect = lambda point: point
        with (
            patch("drawing.htn_review.ScaledDisplay", return_value=display),
            patch("drawing.htn_review.MODEL_PATH") as path,
            patch("ai.ai_model.HansaNN", return_value=self.model) as loader,
        ):
            path.is_file.return_value = available
            window = ReviewWindow(review)
            if not available:
                loader.assert_not_called()
        return window

    def test_import_and_cancel(self):
        menu = object.__new__(NewGameMenu)
        menu.result = None
        menu.running = True
        review = HTNReview.open(HEADER)
        with patch("drawing.htn_review.import_dialog", side_effect=[None, review]):
            menu._import_htn()
            self.assertTrue(menu.running)
            self.assertIsNone(menu.result)
            menu._import_htn()
            self.assertFalse(menu.running)
            self.assertIs(menu.result, review)

    def test_launcher_returns_to_menu_without_entering_play_loop(self):
        review = HTNReview.open(HEADER)
        with (
            patch("pygame.init"),
            patch("pygame.quit"),
            patch("drawing.new_game_menu.run_new_game_menu", side_effect=[review, None]),
            patch("drawing.game_window.GameWindow") as play,
            patch("drawing.htn_review.ReviewWindow") as viewer,
        ):
            viewer.return_value.run.return_value = True
            self.assertEqual(hansa_game.main(), 0)
            play.assert_not_called()
            viewer.assert_called_once_with(review)
            viewer.return_value.run.assert_called_once()

    def test_clicks_and_game_keys_never_apply_suggestions(self):
        window = self.window("1. 3: Pt GOT-QUE.1")
        game = window.review.result.game
        before = state_fingerprint(game)
        self.assertEqual(len(window.choices), 5)
        window.draw()

        def click(point):
            return pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=point)

        def key(code):
            return pygame.event.Event(pygame.KEYDOWN, key=code)

        with (
            patch(
                "pygame.event.wait",
                side_effect=[
                    click(window.buttons[1].center),
                    click(game.post_context(0)[1].pos),
                    key(pygame.K_RETURN),
                    key(pygame.K_e),
                    key(pygame.K_ESCAPE),
                ],
            ),
            patch("drawing.htn_review.suggestions") as rank,
        ):
            self.assertTrue(window.run())
            rank.assert_not_called()
        self.assertEqual(window.selected, 1)
        self.assertEqual(before, state_fingerprint(game))

    def test_seek_rebuilds_position_and_preserves_it_on_replay_error(self):
        window = self.window("1. 3: Pt GOT-QUE.1 Pt GOT-QUE.2\n2. 1: Pt GOT-QUE.1", 0)
        window.seek(1)
        position = window.review.result
        choices = window.choices
        self.assertEqual(position.seat(position.game.active_player), 1)
        window.seek(2)
        self.assertIn("turn 2", window.error)
        self.assertEqual(window.review.through, 1)
        self.assertIs(window.review.result, position)
        self.assertIs(window.choices, choices)
        window.seek(0)
        self.assertFalse(window.error)
        self.assertEqual(window.review.result.game.turn_number, 1)
        self.assertIsNot(window.choices, choices)

    def test_response_is_ranked_for_displaced_seat(self):
        window = self.window("1. 3: Pt GOT-QUE.1 Pt GOT-QUE.2\n2. 1: Pt GOT-QUE.3 Dt GOT-QUE.1 -t")
        result = window.review.result
        self.assertEqual(result.seat(result.game.active_player), 3)
        self.assertEqual(result.seat(result.game.current_player_index), 1)
        self.assertTrue(window.choices)
        window.draw()

    def test_missing_model_still_draws_board_without_random_suggestions(self):
        window = self.window("", available=False)
        window.draw()
        self.assertFalse(window.choices)
        self.assertIn("AI unavailable", window.error)
