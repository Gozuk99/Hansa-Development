from unittest import TestCase
from unittest.mock import patch

import pygame

from drawing.game_window import GameWindow
from drawing.win_odds import WIN_ODDS_WIDTH
from game.game_config import GameConfiguration


class EvaluationModesTests(TestCase):
    def setUp(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)

    def test_scores_and_outlook_stay_visible_when_old_shortcuts_are_pressed(self):
        game = GameConfiguration(seed=124).create_game()
        window = GameWindow(game, fresh_game=True)
        before = (tuple(window.legal_actions()), game.rng.getstate())
        key = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v)
        old_score_key = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p)
        quit_event = pygame.event.Event(pygame.QUIT)
        with (
            patch(
                "pygame.event.get",
                side_effect=[[old_score_key], [key], [old_score_key], [key], [quit_event]],
            ),
            patch("drawing.game_window.draw_win_odds") as draw_outlook,
            patch.object(window, "score_panel_lines", wraps=window.score_panel_lines) as details,
        ):
            window.run()
        self.assertEqual(draw_outlook.call_count, 5)
        self.assertEqual(details.call_count, 5)
        self.assertEqual(before, (tuple(window.legal_actions()), game.rng.getstate()))
        self.assertEqual(window.screen.get_offset(), (WIN_ODDS_WIDTH, 0))

    def test_desktop_preserves_last_shown_value_through_game_end(self):
        from game.win_rollout import RolloutResult

        game = GameConfiguration(seed=124).create_game()
        window = GameWindow(game)

        def advance_game():
            if not game.game_end:
                game.players[0].score = 20
                game.check_for_game_end()
                window.live_rollouts.changed()
                return []
            return [pygame.event.Event(pygame.QUIT)]

        with (
            patch("pygame.event.get", side_effect=advance_game),
            patch.object(
                window.live_rollouts,
                "poll",
                return_value=("ready", RolloutResult(0, 0, 0, (0.5, 0.25, 0.25))),
            ),
            patch("drawing.game_window.draw_outlook_review") as review,
        ):
            window.run()
        self.assertEqual(window.last_outlook.values, ("1.50", "0.75", "0.75"))
        self.assertEqual(review.call_count, 1)
        rows = review.call_args.args[2].rows
        self.assertEqual((rows[0].prior, rows[0].final_score, rows[0].won), ("1.50", 20, True))
