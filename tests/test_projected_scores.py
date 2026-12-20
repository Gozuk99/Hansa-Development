import unittest

from game.game_info import Game


class ProjectedScoresTests(unittest.TestCase):
    def test_projected_scores_match_individual_breakdowns_with_contested_cities(self):
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                game = Game(map_num, player_count, seed=42, use_mission_cards=map_num == 1)
                first, second = game.players[:2]
                city = next(city for city in game.selected_map.cities if len(city.offices) >= 2)
                for left, right in ((first, second), (second, first)):
                    with self.subTest(map=map_num, players=player_count, controller=right.color):
                        city.offices[0].controller = left
                        city.offices[1].controller = right
                        self.assertIs(city.determine_controller(), right)
                        britannia = game.calculate_britannia_region_points() if map_num == 3 else {}
                        expected = tuple(
                            sum(game.projected_score_breakdown(player, britannia).values())
                            for player in game.players
                        )
                        self.assertEqual(game.projected_scores(), expected)
