"""Overlapping route posts must behave like they are drawn."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pygame

from drawing.drawing_utils import draw_route_post
from drawing.game_window import GameWindow
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.persistence import load_game, save_game
from map_data.constants import TAN, WHITE
from training.balanced_state_generator import (
    BalancedGenerationRequest,
    EndingCondition,
    generate_balanced_state,
)


class PaintedPostClickTests(unittest.TestCase):
    def test_generated_and_reloaded_route_posts_draw_actual_owner_colors(self):
        for players in (3, 4, 5):
            with self.subTest(players=players):
                request = BalancedGenerationRequest(
                    seed=124,
                    map_num=3,
                    player_count=players,
                    ending_condition=EndingCondition.NEAR_SCORE,
                    development_range=(4, 6),
                )
                generated = generate_balanced_state(request).game
                with TemporaryDirectory() as directory:
                    game = load_game(
                        save_game(generated, Path(directory) / "generated.hansa"),
                        restore_ai_model=False,
                    )
                occupied = [
                    post
                    for route in game.selected_map.routes
                    for post in route.posts
                    if post.owner is not None and not post.blocked_bm
                ]
                self.assertTrue(occupied)
                for post in occupied:
                    # A generated or old saved post may contain stale drawing colors.
                    self.assertIsNotNone(post.owner_piece_shape)
                    cached = (post.circle_color, post.square_color)
                    surface = pygame.Surface((int(post.pos[0]) + 30, int(post.pos[1]) + 30))
                    draw_route_post(surface, post)
                    self.assertEqual(
                        tuple(surface.get_at(tuple(map(int, post.pos)))[:3]), post.owner.color
                    )
                    self.assertEqual((post.circle_color, post.square_color), cached)

    def test_live_and_stale_post_colors_preserve_shapes_and_displacement_highlight(self):
        for map_num in (1, 2, 3):
            game = create_headless_game(map_num, 3, seed=124)
            player, opponent = game.players[:2]
            post = next(
                post
                for route in game.selected_map.routes
                for post in route.posts
                if post.required_shape is None
            )
            point = tuple(map(int, post.pos))
            surface = pygame.Surface((point[0] + 30, point[1] + 30))

            def painted():
                draw_route_post(surface, post)
                return tuple(surface.get_at(point)[:3])

            with self.subTest(map=map_num):
                self.assertEqual(painted(), TAN)
                post.valid_post_to_displace_to()
                self.assertEqual(painted(), WHITE)
                post.claim(player, "square")
                self.assertEqual(painted(), player.color)
                post.circle_color = post.square_color = WHITE  # stale highlight
                self.assertEqual(painted(), player.color)
                self.assertEqual(tuple(surface.get_at((point[0] + 16, point[1]))[:3]), TAN)
                post.claim(opponent, "circle")
                self.assertEqual(painted(), opponent.color)
                post.circle_color = post.square_color = TAN  # stale generated colors
                self.assertEqual(painted(), opponent.color)
                self.assertEqual(
                    tuple(surface.get_at((point[0] + 16, point[1]))[:3]), opponent.color
                )
                post.reset_post()
                post.square_color = player.color  # stale color on an empty post
                self.assertEqual(painted(), TAN)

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
