from unittest import TestCase
from unittest.mock import Mock, patch

import pygame

from drawing.game_window import GameWindow
from drawing.win_odds import WIN_ODDS_WIDTH, _text_color, draw_win_odds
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
                self.assertEqual(text, ["1.0"] * count)
                self.assertLessEqual(WIN_ODDS_WIDTH, 36)
                self.assertEqual(before, (game.rng.getstate(), tuple(game.ai_action_mask())))
                for index, player in enumerate(game.players):
                    y = round(index * window.display.canvas.get_height() / count)
                    swatch = window.display.canvas.get_at((1, y))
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
            self.assertEqual(text, ["—"])

    def test_score_outlook_ranks_players_on_the_one_share_scale(self):
        game = GameConfiguration(seed=101).create_game()
        window = GameWindow(game)
        font = Mock(wraps=window.font)
        sample = RolloutResult(1, 0, 0, (0.25, 0.5, 0.25))
        draw_win_odds(window.display.canvas, font, game, opening=False, result=sample)
        labels = [call.args[0] for call in font.render.call_args_list]
        self.assertEqual(labels, ["1.5", "0.75", "0.75"])
        canvas = window.display.canvas
        height = canvas.get_height()
        self.assertEqual(
            tuple(canvas.get_at((1, round(height * 0.5) - 1)))[:3], game.players[1].color
        )
        self.assertEqual(tuple(canvas.get_at((1, round(height * 0.5))))[:3], game.players[0].color)
        self.assertEqual(tuple(canvas.get_at((1, round(height * 0.75))))[:3], game.players[2].color)
        self.assertEqual(tuple(canvas.get_at((1, height - 1)))[:3], game.players[2].color)

    def test_zero_share_does_not_get_fake_height(self):
        game = GameConfiguration(seed=101).create_game()
        window = GameWindow(game)
        canvas = window.display.canvas
        font = Mock(wraps=window.font)
        sample = RolloutResult(1, 0, 0, (1.0, 0.0, 0.0))
        draw_win_odds(canvas, font, game, opening=False, result=sample)
        self.assertEqual([call.args[0] for call in font.render.call_args_list], ["3"])
        self.assertEqual(tuple(canvas.get_at((1, 0)))[:3], game.players[0].color)
        self.assertEqual(
            tuple(canvas.get_at((1, canvas.get_height() - 1)))[:3], game.players[0].color
        )

    def test_verified_finish_shows_actual_scores_from_the_line(self):
        game = GameConfiguration(seed=101).create_game()
        window = GameWindow(game)
        font = Mock(wraps=window.font)
        finish = TacticalFinish(2, (27, 32, 28), (1, 2))
        result = RolloutResult(1, 0, 0, None, finish)
        draw_win_odds(window.display.canvas, font, game, opening=False, result=result)
        labels = [call.args[0] for call in font.render.call_args_list]
        self.assertEqual(labels, ["32", "28", "27"])
        self.assertFalse(game.game_end)

    def test_number_chooses_dark_ink_on_lime_and_light_ink_on_blue(self):
        self.assertEqual(_text_color((0, 255, 0)), (0, 0, 0))
        self.assertEqual(_text_color((0, 0, 255)), (255, 255, 255))

    def test_final_winner_breaks_ties_without_changing_segment_sizes(self):
        game = GameConfiguration(seed=101).create_game()
        window = GameWindow(game)
        canvas = window.display.canvas
        for player, points in zip(game.players, (25, 25, 0), strict=True):
            player.final_score = points
        game.game_end = True
        with patch.object(game, "end_the_game", return_value=[game.players[1]]):
            draw_win_odds(canvas, window.font, game, opening=False)
        half = round(canvas.get_height() * 0.5)
        self.assertEqual(tuple(canvas.get_at((1, half - 1)))[:3], game.players[1].color)
        self.assertEqual(tuple(canvas.get_at((1, half)))[:3], game.players[0].color)

    def test_score_only_does_not_render_postgame_outlook(self):
        game = GameConfiguration(seed=101).create_game()
        window = GameWindow(game)
        game.game_end = True
        window.show_score_panel = True
        with patch("drawing.game_window.draw_outlook_review") as review:
            window.show_outlook = False
            window.draw_score_panel()
            review.assert_not_called()
            window.show_outlook = True
            window.draw_score_panel()
            review.assert_called_once()
            self.assertIs(review.call_args.args[0], window.screen)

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
