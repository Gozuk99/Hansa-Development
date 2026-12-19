import unittest

import pygame

from drawing.drawing_utils import draw_circle_office, draw_square_office
from game.game_runner import create_headless_game
from game.persistence import _deserialize_snapshot, _serialize_snapshot
from map_data.map_attributes import Office


class OfficeOwnerColorTests(unittest.TestCase):
    def test_drawing_uses_current_owner_even_after_reloading_stale_colors(self):
        for map_num, player_count in ((1, 3), (2, 4), (3, 5)):
            with self.subTest(map=map_num, players=player_count):
                game = create_headless_game(map_num, player_count, seed=124)
                city = next(city for city in game.selected_map.cities if len(city.offices) > 1)
                left, right = city.offices[:2]
                former, current = game.players[-1], game.players[-2]
                for office, player, shape in ((left, former, "circle"), (right, current, "square")):
                    office.controller = player
                    office.color = player.color
                    office.owner_piece_shape = shape
                self.assertTrue(city.swap_office_pair(former, (0, 1), game))
                loaded = _deserialize_snapshot(_serialize_snapshot(game, None))["game"]
                city = next(
                    candidate
                    for candidate in loaded.selected_map.cities
                    if candidate.name == city.name
                )
                left, right = city.offices[:2]
                self.assertEqual(
                    (left.owner_piece_shape, right.owner_piece_shape), ("square", "circle")
                )
                for draw in (draw_square_office, draw_circle_office):
                    for office in (left, right):
                        self.assertNotEqual(office.color, office.controller.color)
                        colors = self.rendered_colors(draw, office)
                        self.assertIn(office.controller.color, colors)
                        self.assertNotIn(office.color, colors)
                    empty = Office("square", "WHITE")
                    self.assertIn((255, 255, 255), self.rendered_colors(draw, empty))

    @staticmethod
    def rendered_colors(draw, office):
        surface = pygame.Surface((64, 64))
        draw(surface, office, 5, 5)
        return {tuple(surface.get_at((x, y)))[:3] for x in range(64) for y in range(64)}
