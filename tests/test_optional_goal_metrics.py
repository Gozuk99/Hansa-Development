"""Optional strategic receipts are measured from the actual start and finish."""

import unittest
from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import PRESTIGE_VALUES
from game.game_runner import create_headless_game
from game.structured_actions import RouteInteraction
from game.invariants import validate_game
from training.optional_goal_metrics import optional_goal_snapshot, optional_goal_delta
from tests.test_marker_resolution import spend_fixture_piece
from tests import test_earned_upgrade_reporting as fixtures
from tests.test_strategic_coach import apply, legal


class OptionalGoalTelemetryTests(unittest.TestCase):
    def test_real_completed_prestige_claim_is_recorded(self):
        for m in (1, 2, 3):
            game = create_headless_game(m, 3, seed=712)
            player = game.current_player
            idx, route = next(
                (i, r)
                for i, r in enumerate(game.selected_map.routes)
                if any("SpecialPrestigePoints" in c.upgrade_city_type for c in r.cities)
            )
            for j, post in enumerate(route.posts):
                shape = post.required_shape or ("circle" if j == 0 else "square")
                spend_fixture_piece(player, shape)
                post.claim(player, shape)
            city = next(
                c for c in route.cities if c.has_empty_office() and c.offices[0].shape == "square"
            )
            spend_fixture_piece(player, "square")
            city.offices[0].controller = player
            game.current_full_cities_count = sum(c.city_is_full() for c in game.selected_map.cities)
            player.score = 19
            validate_game(game)
            index = CODEC.encode(RouteInteraction(idx, 3 + PRESTIGE_VALUES.index(7)))
            self.assertIn(index, legal(game))
            start = optional_goal_snapshot(game)
            result = fixtures.EarnedUpgradeReportingTests().collect(game, prefix=(index,))
            self.assertTrue(result.completed)
            self.assertEqual(result.optional_goal_stats["prestige_points_by_seat"], (7, 0, 0))
            self.assertEqual(
                result.optional_goal_stats["mission_points_change_by_seat"], (None, None, None)
            )
            apply(game, index)
            self.assertEqual(optional_goal_delta(start, game), result.optional_goal_stats)
            # A prestige award in a saved starting position is not earned again.
            self.assertEqual(
                optional_goal_delta(optional_goal_snapshot(game), game)["prestige_points_by_seat"],
                (0, 0, 0),
            )
