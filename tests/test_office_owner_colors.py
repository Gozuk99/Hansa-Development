import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pygame

from drawing.drawing_utils import draw_circle_office, draw_square_office
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE, city_pair_catalogue
from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.persistence import _deserialize_snapshot, _serialize_snapshot, load_game, save_game
from game.structured_actions import BonusMarkerInteraction, CityInteraction
from map_data.map_attributes import BonusMarker, Office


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

    def test_swap_preserves_physical_shapes_from_legacy_occupied_offices(self):
        game = create_headless_game(2, 3, seed=124)
        city = next(city for city in game.selected_map.cities if city.name == "Mismar")
        left, right = city.offices[:2]
        actor, opponent = game.players[:2]
        for office, owner in ((left, actor), (right, opponent)):
            source = "general_stock" if owner.has_general_stock(office.shape) else "personal_supply"
            field = f"{source}_{office.shape}s"
            setattr(owner, field, getattr(owner, field) - 1)
            office.controller = owner
            self.assertIsNone(office.owner_piece_shape)
        marker = BonusMarker("SwapOffice", owner=actor)
        actor.bonus_markers.append(marker)
        game.selected_map.bonus_marker_pool.remove(marker.type)
        game.current_full_cities_count = sum(
            city.city_is_full() for city in game.selected_map.cities
        )
        validate_loaded_game(game)
        with TemporaryDirectory() as directory:
            path = save_game(game, Path(directory) / "old-offices.hansa")
            loaded = load_game(path, restore_ai_model=False)

        city = next(city for city in loaded.selected_map.cities if city.name == "Mismar")
        left, right = city.offices[:2]
        actor, opponent = loaded.players[:2]
        self.assertEqual((left.owner_piece_shape, right.owner_piece_shape), (None, None))
        self.assertEqual((left.shape, right.shape), ("square", "circle"))
        self.assertIs(city.determine_controller(), opponent)
        before = [loaded.projected_score_breakdown(p) for p in (actor, opponent)]
        raw = [p.score for p in (actor, opponent)]

        loaded.apply_structured_action(
            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"])
        )
        swap = CityInteraction(
            city_pair_catalogue(loaded.selected_map.cities).index((city, (0, 1)))
        )
        self.assertIn(swap, loaded.get_legal_actions())
        self.assertTrue(loaded.ai_action_mask()[DEFAULT_ACTION_CODEC.encode(swap)])
        loaded.apply_structured_action(swap)
        validate_loaded_game(loaded)

        self.assertEqual((left.shape, right.shape), ("square", "circle"))
        self.assertEqual((left.owner_piece_shape, right.owner_piece_shape), ("circle", "square"))
        self.assertIs(left.controller, opponent)
        self.assertIs(right.controller, actor)
        self.assertIs(city.determine_controller(), actor)
        self.assertEqual([p.score for p in (actor, opponent)], raw)
        for player, previous, change in zip((actor, opponent), before, (2, -2), strict=True):
            after = loaded.projected_score_breakdown(player)
            self.assertEqual(after["Largest Network Points"], previous["Largest Network Points"])
            self.assertEqual(after["City Control Points"], previous["City Control Points"] + change)

    @staticmethod
    def rendered_colors(draw, office):
        surface = pygame.Surface((64, 64))
        draw(surface, office, 5, 5)
        return {tuple(surface.get_at((x, y)))[:3] for x in range(64) for y in range(64)}
