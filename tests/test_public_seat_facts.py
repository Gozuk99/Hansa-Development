import unittest
from unittest.mock import patch

from game.game_info import Game
from game.public_seat_facts import public_seat_facts
from map_data.constants import CITY_KEYS_MAX_VALUES


class PublicSeatFactsTests(unittest.TestCase):
    def test_office_count_and_next_keys_points_use_the_actual_track(self):
        game = Game(1, 3, seed=0)
        player = game.players[0]
        first, second = game.selected_map.routes[0].cities
        first.offices[0].controller = player
        first.offices[1].controller = player
        second.offices[0].controller = player

        for keys_index, delta in enumerate((3, 0, 3, 3, 0)):
            with self.subTest(keys_index=keys_index):
                player.keys_index = keys_index
                player.keys = CITY_KEYS_MAX_VALUES[keys_index]
                with (
                    patch.object(
                        game, "_largest_network_sizes", wraps=game._largest_network_sizes
                    ) as bulk,
                    patch.object(
                        game, "calculate_largest_network", wraps=game.calculate_largest_network
                    ) as individual,
                ):
                    facts = public_seat_facts(game)
                bulk.assert_called_once_with()
                individual.assert_not_called()
                self.assertEqual(facts[0][:3], (3, 3 * player.keys, delta))
                self.assertEqual(facts[1][:3], (0, 0, 0))

    def test_public_totals_and_city_points_match_official_scoring_on_all_maps(self):
        for map_num in (1, 2, 3):
            with self.subTest(map_num=map_num):
                game = Game(map_num, 3, seed=0)
                player, opponent, _ = game.players
                first, second = game.selected_map.routes[0].cities
                first.offices[0].controller = player
                second.offices[0].controller = opponent
                player.score = 5
                game.FourPtsPerOwnedCityOwner = player
                game.finalize_end_of_game_points()
                totals = tuple(seat.final_score for seat in game.players)

                game.use_mission_cards = True
                for seat in game.players:
                    seat.mission_card = (first.name, second.name, first.name)
                with patch.object(game, "get_mission_card_points") as mission_points:
                    facts = public_seat_facts(game)
                mission_points.assert_not_called()
                self.assertEqual(tuple(row[4] for row in facts), totals)
                self.assertEqual(tuple(row[3] for row in facts), (4, 2, 0))
                self.assertEqual(tuple(seat.final_score for seat in game.players), totals)

    def test_city_control_is_recomputed_after_ownership_changes(self):
        game = Game(1, 3, seed=0)
        first, second, _ = game.players
        city = next(city for city in game.selected_map.cities if len(city.offices) >= 3)
        city.offices[0].controller = first
        city.offices[1].controller = second
        for player in (first, second):
            with self.subTest(majority=player.order):
                city.offices[2].controller = player
                rows = public_seat_facts(game)
                expected = tuple(
                    game.projected_score_breakdown(seat)["City Control Points"]
                    for seat in game.players
                )
                self.assertEqual(tuple(row[3] for row in rows), expected)
