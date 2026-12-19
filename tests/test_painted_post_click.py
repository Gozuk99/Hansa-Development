"""Overlapping route posts must behave like they are drawn."""

import unittest

import pygame

from drawing.drawing_utils import draw_route_post
from drawing.game_window import GameWindow
from game.game_runner import create_headless_game
from game.invariants import validate_game


class PaintedPostClickTests(unittest.TestCase):
    def test_bristol_salisbury_click_hits_the_topmost_painted_post(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        point = (575, 1400)
        for players, lower, upper in ((3, 92, 93), (4, 102, 103), (5, 102, 103)):
            with self.subTest(players=players):
                game = create_headless_game(3, players, seed=124)
                window = GameWindow(game)
                self.addCleanup(window.live_rollouts.close)
                player, opponent = game.players[:2]
                route, lower_post = game.post_context(lower)
                upper_route, upper_post = game.post_context(upper)
                self.assertEqual({city.name for city in route.cities}, {"Bristol", "Salisbury"})
                self.assertIs(route, upper_route)

                for post, owner in ((lower_post, player), (upper_post, opponent)):
                    owner.personal_supply_squares -= 1
                    post.claim(owner, "square")
                    surface = pygame.Surface(window.screen.get_size(), pygame.SRCALPHA)
                    draw_route_post(surface, post)
                    self.assertEqual(surface.get_at(point).a, 255)
                validate_game(game)

                legal = window.legal_actions()
                self.assertIn(lower, legal)
                self.assertIn(upper, legal)
                self.assertEqual(window.action_for_click(point, 1, legal), upper)
                self.assertIsNone(
                    window.action_for_click(point, 1, [i for i in legal if i != upper])
                )

                game.apply_action(upper)
                self.assertIs(lower_post.owner, player)
                self.assertIs(upper_post.owner, player)
                self.assertTrue(game.waiting_for_displaced_player)
                self.assertIs(window.acting_player, opponent)
                self.assertFalse(player.holding_pieces)
                validate_game(game)
