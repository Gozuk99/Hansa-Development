"""Exercise manual training capture through the same click loop as normal play."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pygame

from drawing.game_window import GameWindow
from drawing.win_odds import WIN_ODDS_WIDTH
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_validation import state_fingerprint
from game.game_config import GameConfiguration, PlayerControl
from game.persistence import load_game, save_game
from game.structured_actions import PostInteraction
from training.practice_positions import PRACTICE_STAGES, save_practice_position


class PracticeCaptureTests(unittest.TestCase):
    def setUp(self):
        pygame.font.init()
        pygame.display.init()
        self.addCleanup(pygame.display.quit)

    def window(self, **kwargs):
        game = GameConfiguration(seed=124, **kwargs).create_game()
        window = GameWindow(game)
        window.clock = Mock()
        window.display.resize(window.display.logical_size)
        window.draw_turn_panel(window.legal_actions())
        return window

    def click(self, rect):
        x, y = rect.center
        return pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(x + WIN_ODDS_WIDTH, y))

    def test_capture_preserves_live_and_restored_board_and_both_rngs(self):
        window = self.window(map_num=2, player_count=4, player_controls=(PlayerControl.HUMAN,) * 4)
        game = window.game
        post = next(
            index
            for index in window.legal_actions()
            if isinstance(DEFAULT_ACTION_CODEC.decode(index), PostInteraction)
        )
        window._apply_action(post)
        before = state_fingerprint(game)
        game_rng = game.rng.getstate()
        window.rng.random()  # Desktop controller's state is independent of game randomness.
        controller_rng = window.rng.getstate()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = save_game(game, root / "baseline.hansa", controller_rng_state=controller_rng)
            expected = load_game(baseline, restore_ai_model=False)
            pygame.event.clear()
            pygame.event.post(self.click(window.practice_rect))
            pygame.event.post(self.click(window.practice_rect))
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            with (
                patch("drawing.game_window.choose_practice_stage", return_value="early") as choose,
                patch(
                    "drawing.game_window.save_practice_position",
                    side_effect=partial(save_practice_position, root=root),
                ) as persist,
            ):
                window.run()
            choose.assert_called_once_with(PRACTICE_STAGES)
            persist.assert_called_once_with(
                game, stage="early", controller_rng_state=controller_rng
            )
            (captured,) = (root / "manual" / "map2" / "4p").glob("early*.hansa")
            restored = load_game(captured, restore_ai_model=False)
            self.assertEqual(state_fingerprint(restored), state_fingerprint(expected))
            self.assertEqual(restored.rng.getstate(), game_rng)
            self.assertEqual(restored._saved_controller_rng_state, controller_rng)
        self.assertEqual(state_fingerprint(game), before)
        self.assertEqual(game.rng.getstate(), game_rng)
        self.assertEqual(window.rng.getstate(), controller_rng)

    def test_cancel_and_quit_never_write_a_training_position(self):
        for quit_before_click in (False, True):
            with self.subTest(quit_before_click=quit_before_click):
                window = self.window()
                click = self.click(window.practice_rect)
                quit_event = pygame.event.Event(pygame.QUIT)
                pygame.event.clear()
                for event in (quit_event, click) if quit_before_click else (click, quit_event):
                    pygame.event.post(event)
                with (
                    patch("drawing.game_window.choose_practice_stage", return_value=None) as choose,
                    patch("drawing.game_window.save_practice_position") as persist,
                ):
                    window.run()
                self.assertEqual(choose.call_count, int(not quit_before_click))
                persist.assert_not_called()

    def test_ai_and_finished_boards_hide_the_capture_button(self):
        window = self.window()
        window.acting_player.control = PlayerControl.HARD
        window.draw_turn_panel(window.legal_actions())
        self.assertFalse(window.practice_rect.width)
        finished = self.window()
        finished.game.game_end = True
        finished.draw_turn_panel(finished.legal_actions())
        self.assertFalse(finished.practice_rect.width)
