import unittest
from unittest.mock import Mock, patch

import pygame

import hansa_game
from ai.ai_model import HansaNN
from drawing.htn_review import HTNReview, ReviewWindow
from drawing.new_game_menu import NewGameMenu
from game.action_validation import state_fingerprint
from tests.htn_fixtures import base_seed_124_htn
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
            patch.object(self.model, "load_model") as load,
        ):
            path.is_file.return_value = available
            window = ReviewWindow(review)
            if not available:
                loader.assert_not_called()
            else:
                load.assert_called_once_with(path)
        return window

    def test_model_disappearing_during_load_does_not_offer_random_suggestions(self):
        review = HTNReview.open(HEADER)
        display = Mock()
        display.canvas = pygame.Surface((3180, 1255))
        with (
            patch("drawing.htn_review.ScaledDisplay", return_value=display),
            patch("drawing.htn_review.MODEL_PATH") as path,
            patch("ai.ai_model.HansaNN", return_value=self.model),
            patch.object(self.model, "load_model", side_effect=FileNotFoundError("gone")),
        ):
            path.is_file.return_value = True
            window = ReviewWindow(review)
        self.assertIsNone(window.model)
        self.assertEqual(window.choices, [])
        self.assertIn("gone", window.error)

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

    def test_item_zero_applies_the_selected_turn_header_without_any_actions(self):
        review = HTNReview.open(HEADER + "1. 3: Pt GOT-QUE.1\n2. 1: I1t")
        record = review.record
        review.seek(2, item=0)
        game = review.result.game
        self.assertEqual(game.turn_number, 2)
        self.assertEqual(review.result.seat(game.active_player), 1)
        self.assertEqual(game.current_player.actions_remaining, 2)
        self.assertIs(review.record, record)
        self.assertEqual(review.items_shown, 0)
        review.seek(2, item=1)
        self.assertEqual(review.result.game.current_player.actions_remaining, 1)

    def test_item_keys_from_completed_game_review_dont_play_the_game(self):
        review = HTNReview.open(base_seed_124_htn())
        original = review.result.game
        display = Mock()
        display.canvas = pygame.Surface((3180, 1255))
        keys = iter((pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET, pygame.K_ESCAPE))
        states = []

        def next_event():
            states.append((review.items_shown, review.result.game.game_end))
            return pygame.event.Event(pygame.KEYDOWN, key=next(keys))

        with (
            patch("drawing.htn_review.ScaledDisplay", return_value=display),
            patch("drawing.htn_review.MODEL_PATH") as path,
            patch("pygame.event.wait", side_effect=next_event),
            patch("drawing.game_window.GameWindow") as play,
        ):
            path.is_file.return_value = False
            window = ReviewWindow(review)
            with patch.object(window, "text", wraps=window.text) as labels:
                self.assertTrue(window.run())
                self.assertTrue(
                    any(call.args[0].startswith("Item ") for call in labels.call_args_list)
                )
            play.assert_not_called()
        count = len(review.items)
        self.assertEqual(states, [(count, True), (count - 1, False), (count, True)])
        self.assertTrue(original.game_end)
        self.assertEqual([p.final_score for p in original.players], [22, 9, 3])

    def test_latest_click_restores_the_last_action_in_the_final_turn(self):
        review = HTNReview.open(base_seed_124_htn())
        final_turn = review.through
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        with patch("drawing.htn_review.MODEL_PATH") as path:
            path.is_file.return_value = False
            window = ReviewWindow(review)
            window.seek(final_turn - 1)
            window.draw()
            x, y = window.buttons["last"].center
            target = window.display.presentation_rect()
            width, height = window.display.logical_size
            position = (
                target.x + round(x * target.width / width),
                target.y + round(y * target.height / height),
            )

            window.seek(final_turn, item=len(review.record.turns[-1].items) - 1)
            self.assertFalse(review.result.game.game_end)
            window.draw()
            self.assertNotIn("next", window.buttons)
            pygame.event.clear()
            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=position))
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            self.assertFalse(window.run())

        self.assertEqual(review.through, final_turn)
        self.assertEqual(review.items_shown, len(review.items))
        self.assertTrue(review.result.game.game_end)
        self.assertNotIn("last", window.buttons)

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
