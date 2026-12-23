"""Nearest displacement search must preserve legal destination ordering."""

import unittest
from collections import deque
from unittest.mock import patch

from game import game_actions as ga
from game.game_info import Game


def _reference_targets(start, shapes, unavailable=(), *, vacated_post=None):
    """Original ordered breadth-first search, including duplicate queue visits."""
    visited = {start}
    queue = deque(ga.get_adjacent_routes(start, start.region))
    while queue:
        empty = []
        next_level = []
        for _ in range(len(queue)):
            route = queue.popleft()
            if route in visited:
                continue
            visited.add(route)
            for adjacent in ga.get_adjacent_routes(route, start.region):
                if adjacent not in visited and adjacent not in next_level:
                    next_level.append(adjacent)
            for post in route.posts:
                if ga._post_accepts_any_shape(post, shapes, unavailable, vacated_post=vacated_post):
                    empty.append(post)
        if empty:
            return empty
        queue.extend(next_level)
    return []


class TestDisplacementSearchOrder(unittest.TestCase):
    def test_nearest_destinations_do_not_expand_deeper_neighbors(self):
        for map_num in (1, 2, 3):
            game = Game(map_num, 3, seed=1, interactive_errors=False)
            for start in game.selected_map.routes:
                expected = _reference_targets(start, ("square", "circle"))
                if not expected:
                    continue
                with self.subTest(map_num=map_num, route=game.selected_map.routes.index(start)):
                    with patch.object(
                        ga, "get_adjacent_routes", wraps=ga.get_adjacent_routes
                    ) as neighbors:
                        actual = ga.gather_empty_adjacent_posts(start)
                    self.assertEqual(expected, actual)
                    neighbors.assert_called_once_with(start, start.region)

    def test_deeper_destinations_preserve_order_shapes_and_regions(self):
        for map_num in (1, 2, 3):
            for players in (3, 4, 5):
                game = Game(map_num, players, seed=1, interactive_errors=False)
                for start in game.selected_map.routes:
                    first = ga.get_adjacent_routes(start, start.region)
                    unavailable = {post for route in first for post in route.posts}
                    for shapes in (("square",), ("circle",), ("square", "circle")):
                        expected = _reference_targets(start, shapes, unavailable)
                        actual = ga.gather_empty_adjacent_posts(start, shapes, unavailable)
                        self.assertEqual(expected, actual)
                        # Test vacancy override after an actual piece occupies
                        # an otherwise compatible target.
                        if expected:
                            vacated = expected[0]
                            old_owner = vacated.owner
                            old_shape = vacated.owner_piece_shape
                            try:
                                vacated.owner = game.current_player
                                vacated.owner_piece_shape = vacated.required_shape or shapes[0]
                                self.assertEqual(
                                    _reference_targets(
                                        start, shapes, unavailable, vacated_post=vacated
                                    ),
                                    ga.gather_empty_adjacent_posts(
                                        start, shapes, unavailable, vacated_post=vacated
                                    ),
                                )
                            finally:
                                vacated.owner = old_owner
                                vacated.owner_piece_shape = old_shape
