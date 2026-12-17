from unittest import TestCase
from unittest.mock import Mock

import pygame

from drawing.game_window import GameWindow
from drawing.win_odds import WIN_ODDS_WIDTH, draw_win_odds
from game.game_config import GameConfiguration, PlayerControl
from game.tactical_finish import TacticalFinish
from game.win_rollout import RolloutResult


class WinOddsTests(TestCase):
    def setUp(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)

    def test_equal_opening_for_each_player_without_mutating_game(self):
        for count in (3, 4, 5):
            with self.subTest(count=count):
                game = GameConfiguration(
                    player_count=count, player_controls=(PlayerControl.HUMAN,) * count, seed=101
                ).create_game()
                window = GameWindow(game, fresh_game=True)
                before = (game.rng.getstate(), tuple(game.ai_action_mask()))
                font = Mock(wraps=window.font)
                draw_win_odds(window.display.canvas, font, game, opening=window.opening_odds)
                text = [call.args[0] for call in font.render.call_args_list]
                self.assertEqual(text.count("1.0"), count)
                self.assertIn("Even = 1.0", text)
                self.assertFalse(any("%" in label for label in text))
                self.assertEqual(before, (game.rng.getstate(), tuple(game.ai_action_mask())))
                for index, player in enumerate(game.players):
                    swatch = window.display.canvas.get_at((10, 63 + index * 25))
                    self.assertEqual(tuple(swatch)[:3], player.color)

    def test_odds_unavailable_after_a_move_or_when_opening_a_save(self):
        game = GameConfiguration(seed=101).create_game()
        window = GameWindow(game, fresh_game=True)
        window._apply_action(window.legal_actions()[0])
        for value in (window.opening_odds, GameWindow(game).opening_odds):
            self.assertFalse(value)
            font = Mock(wraps=window.font)
            draw_win_odds(window.display.canvas, font, game, opening=value)
            text = [call.args[0] for call in font.render.call_args_list]
            self.assertIn("Unavailable", text)
            self.assertFalse(any("%" in label for label in text))

    def test_rough_estimate_ranks_players_on_the_one_share_scale(self):
        game = GameConfiguration(seed=101).create_game()
        window = GameWindow(game)
        font = Mock(wraps=window.font)
        sample = RolloutResult(1, 8, 8, (0.25, 0.75, 0.0))
        draw_win_odds(window.display.canvas, font, game, opening=False, result=sample)
        labels = [call.args[0] for call in font.render.call_args_list]
        self.assertIn("8 rule games", labels)
        self.assertIn("Rough estimate", labels)
        self.assertLess(labels.index("~2.2"), labels.index("~0.8"))
        self.assertIn("– = no wins seen", labels)
        self.assertIn("–", labels)
        self.assertFalse(any("%" in label for label in labels))

    def test_verified_finish_shows_actual_scores_from_the_line(self):
        game = GameConfiguration(seed=101).create_game()
        window = GameWindow(game)
        font = Mock(wraps=window.font)
        finish = TacticalFinish(2, (27, 32, 28), (1, 2))
        result = RolloutResult(1, 0, 0, None, finish)
        draw_win_odds(window.display.canvas, font, game, opening=False, result=result)
        labels = [call.args[0] for call in font.render.call_args_list]
        self.assertEqual(labels[:3], ["Win this turn", "If line is played", "Final points"])
        self.assertEqual(labels[4::2], ["32", "28", "27"])
        self.assertFalse(game.game_end)

    def test_resize_keeps_board_offset_and_strip_outside_click_targets(self):
        game = GameConfiguration(seed=101).create_game()
        window = GameWindow(game, fresh_game=True)
        self.assertEqual(window.screen.get_offset(), (WIN_ODDS_WIDTH, 0))
        self.assertEqual(window.screen.get_width(), game.selected_map.map_width + 1100)
        window.display.resize((950, 680))
        rect = window.display.presentation_rect()
        width, height = window.display.logical_size
        logical_x, logical_y = WIN_ODDS_WIDTH + 400, 250
        position = (
            rect.x + round(logical_x * rect.width / width),
            rect.y + round(logical_y * rect.height / height),
        )
        x, y = window.map_position(position)
        self.assertLessEqual(abs(x - 400), 2)
        self.assertLessEqual(abs(y - 250), 2)
        self.assertLess(window.map_position(rect.topleft)[0], 0)
