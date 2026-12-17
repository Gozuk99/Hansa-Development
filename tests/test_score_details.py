import unittest
from unittest.mock import patch

from game.game_runner import create_headless_game
from game.score_details import score_details
from map_data.constants import UPGRADE_MAX_VALUES
from map_data.map_attributes import BonusMarker


class ScoreDetailsTests(unittest.TestCase):
    def test_public_details_match_engine_and_leave_board_unchanged(self):
        for map_num in (1, 2, 3):
            with self.subTest(map_num=map_num):
                game = create_headless_game(map_num)
                player = game.current_player
                route = next(
                    route
                    for route in game.selected_map.routes
                    if map_num != 3 or route.region == "Wales"
                )
                for city in route.cities:
                    city.offices[0].controller = player
                player.keys = 3
                player.score = 7
                player.bonus_markers.append(BonusMarker("Move3"))

                controllers = tuple(city.controller for city in game.selected_map.cities)
                rng_state = game.rng.getstate()
                details = score_details(game)

                self.assertEqual(tuple(row.total for row in details), game.projected_scores())
                points = details[0].categories
                self.assertEqual(points["Initial Points"], 7)
                self.assertEqual(points["City Control Points"], 4)
                self.assertEqual(points["Largest Network Points"], 6)
                self.assertEqual(points["Bonus Marker Points"], 1)
                self.assertEqual(points["Britannia Region Points"], 7 if map_num == 3 else 0)
                for row in details:
                    self.assertEqual(row.total, sum(row.categories.values()))
                self.assertEqual(
                    tuple(city.controller for city in game.selected_map.cities), controllers
                )
                self.assertEqual(game.rng.getstate(), rng_state)
                self.assertFalse(game.game_end)

    def test_partial_upgrades_do_not_change_official_score_breakdown(self):
        game = create_headless_game()
        player = game.current_player
        player.perform_upgrade("Actions")
        self.assertEqual(player.actions, 3)
        self.assertEqual(score_details(game)[0].categories["Ability Points"], 0)
        player.actions = UPGRADE_MAX_VALUES["actions"]
        self.assertEqual(score_details(game)[0].categories["Ability Points"], 4)
        game.SevenPtsPerCompletedAbilityOwner = player
        self.assertEqual(score_details(game)[0].categories["Ability Points"], 7)

    def test_live_data_does_not_read_missions_and_final_data_uses_official_snapshot(self):
        game = create_headless_game(map_num=1, use_mission_cards=True)
        player = game.current_player
        city = next(city for city in game.selected_map.cities if city.name in player.mission_card)
        city.offices[0].controller = player
        with patch.object(game, "get_mission_card_points", side_effect=AssertionError):
            live = score_details(game)
        self.assertTrue(all("Mission City Points" not in row.categories for row in live))

        player.score = 20
        game.check_for_game_end()
        self.assertTrue(game.game_end)
        with patch.object(game, "projected_score_breakdown", side_effect=AssertionError):
            final = score_details(game)
        self.assertEqual(
            tuple(row.total for row in final), tuple(p.final_score for p in game.players)
        )
        for row, p in zip(final, game.players, strict=True):
            self.assertEqual(row.categories, p.final_score_breakdown)
            self.assertEqual(row.total, sum(row.categories.values()))
        self.assertEqual(final[0].categories["Mission City Points"], 1)
        final[0].categories.clear()
        self.assertTrue(player.final_score_breakdown)
