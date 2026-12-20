import unittest

from game.game_info import Game
from game.public_seat_facts import public_seat_facts


class ProjectedNetworkTests(unittest.TestCase):
    def test_shared_network_counts_match_individual_scoring(self):
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                game = Game(map_num, player_count, seed=42, use_mission_cards=map_num == 1)
                for density in (0, 4, 10):
                    with self.subTest(map=map_num, players=player_count, density=density):
                        for i, city in enumerate(game.selected_map.cities):
                            for j, office in enumerate(city.offices):
                                office.controller = (
                                    game.players[(i + 4 * j) % player_count]
                                    if (i + 3 * j) % 10 < density
                                    else None
                                )
                        expected = {
                            player: game.calculate_largest_network(player)
                            for player in game.players
                        }
                        self.assertEqual(game._largest_network_sizes(), expected)
                        self.assertEqual(
                            tuple(row[0] for row in public_seat_facts(game)),
                            tuple(expected[player] for player in game.players),
                        )
                        self.assertEqual(
                            game.projected_scores(),
                            tuple(
                                sum(game.projected_score_breakdown(player).values())
                                for player in game.players
                            ),
                        )
