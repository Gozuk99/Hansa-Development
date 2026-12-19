import unittest
from unittest.mock import patch

import pygame

from drawing import drawing_utils
from game.game_runner import create_headless_game
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction
from map_data.constants import COLOR_NAMES


class TurnBannerTests(unittest.TestCase):
    def banner(self, game):
        board = game.selected_map
        canvas = pygame.Surface((board.map_width, board.map_height))
        with patch.object(drawing_utils, "FONT_LARGE", wraps=drawing_utils.FONT_LARGE) as font:
            drawing_utils.draw_actions_remaining(canvas, game)
        text, _, color = font.render.call_args.args
        return text, pygame.Color(color)[:3]

    def test_tribute_banner_identifies_the_other_seat_until_the_response_finishes(self):
        game = create_headless_game(1, 3, seed=124)
        claimant, responder = game.players[:2]
        self.assertEqual(self.banner(game), ("Actions: 2", claimant.color))

        game.begin_tribute_income_responses([responder])
        self.assertEqual(game.active_player, 1)
        self.assertEqual(
            self.banner(game),
            (f"{COLOR_NAMES[responder.color]}: Choose Tribute income", responder.color),
        )

        game.apply_structured_action(IncomeInteraction(0))
        self.assertEqual(game.active_player, 0)
        self.assertEqual(self.banner(game), ("Actions: 2", claimant.color))

    def test_displacement_banner_still_describes_both_players(self):
        game = create_headless_game(1, 3, seed=124)
        claimant, responder = game.players[:2]
        responder.personal_supply_squares -= 1
        game.selected_map.routes[0].posts[0].claim(responder, "square")
        game.apply_structured_action(PostInteraction(0, PieceShape.TRADER))

        text, color = self.banner(game)
        self.assertIn(
            f"{COLOR_NAMES[claimant.color]} displaced {COLOR_NAMES[responder.color]}", text
        )
        self.assertIn(f"waiting for {COLOR_NAMES[responder.color]}", text)
        self.assertEqual(color, claimant.color)
