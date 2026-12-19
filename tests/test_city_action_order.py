import unittest

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import GREEN_CITY_SLOT_START, city_pair_catalogue, green_city_catalogue
from game.game_runner import create_headless_game
from game.structured_actions import CityInteraction, PlayerInteraction, RouteInteraction
from map_data.map_attributes import BonusMarker


class CityActionOrderTests(unittest.TestCase):
    def test_swap_keeps_original_slots_when_only_distant_pairs_can_swap(self):
        for map_num in (1, 2, 3):
            with self.subTest(map_num=map_num):
                game = create_headless_game(map_num, 4, seed=124)
                pairs = city_pair_catalogue(game.selected_map.cities)
                first_city, first_pair = pairs[3]
                last_city, last_pair = pairs[-3]
                self.assertIsNot(first_city, last_city)
                for city, pair in ((first_city, first_pair), (last_city, last_pair)):
                    left, right = pair
                    city.offices[left].controller = game.players[1]
                    city.offices[right].controller = game.current_player
                game.waiting_for_bm_swap_office = True
                expected = [CityInteraction(3), CityInteraction(len(pairs) - 3)]
                self.assertEqual(game.get_legal_actions(), expected)
                mask_ids = [i for i, legal in enumerate(game.ai_action_mask()) if legal]
                self.assertEqual(mask_ids, [DEFAULT_ACTION_CODEC.encode(a) for a in expected])

    def test_green_city_keeps_merchant_slots_when_only_merchants_are_available(self):
        game = create_headless_game(2, 3, seed=124)
        game.waiting_for_bm_green_city = True
        game.current_player.personal_supply_squares = 0
        game.current_player.personal_supply_circles = 1
        green = green_city_catalogue(game.selected_map.cities)
        expected = [CityInteraction(GREEN_CITY_SLOT_START + i) for i in range(1, len(green), 2)]
        self.assertTrue(expected)
        self.assertEqual(game.get_legal_actions(), expected)

    def test_exchange_keeps_original_opponent_seats(self):
        game = create_headless_game(1, 5, seed=124)
        for seat in (0, 1, 4):
            game.players[seat].used_bonus_markers.append(
                BonusMarker("UpgradeAbility", owner=game.players[seat])
            )
        game.waiting_for_bm_exchange_bm = True
        actions = [a for a in game.get_legal_actions() if isinstance(a, PlayerInteraction)]
        self.assertEqual(actions, [PlayerInteraction(1), PlayerInteraction(4)])

    def test_special_prestige_keeps_its_ranked_route_outcome_slots(self):
        game = create_headless_game(1, 3, seed=124)
        city = next(
            city
            for city in game.selected_map.cities
            if "SpecialPrestigePoints" in city.upgrade_city_type
        )
        route = city.routes[0]
        slot = game.selected_map.routes.index(route)
        for index, post in enumerate(route.posts):
            post.claim(game.current_player, "circle" if index == 0 else "square")
        actions = [
            a.interaction_slot
            for a in game.get_legal_actions()
            if isinstance(a, RouteInteraction) and a.route_slot == slot and a.interaction_slot >= 3
        ]
        self.assertEqual(actions, [3])
