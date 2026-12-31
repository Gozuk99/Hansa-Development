"""The coach must account for the merchant released by Book."""

from unittest import TestCase

from game.adaptive_goals import adaptive_goal_candidates
from game.game_runner import create_headless_game
from game.invariants import validate_game
from tests.test_strategic_coach import legal, apply
from tests.test_marker_resolution import spend_fixture_piece


class BookCoachTests(TestCase):
    def test_fresh_book_options_and_maritime_value(self):
        for n in (3, 4, 5):
            values = []
            for m in (1, 2, 3):
                game = create_headless_game(m, n, seed=712)
                book = [c for c in adaptive_goal_candidates(game, legal(game)) if c.kind == "Book"]
                self.assertEqual(len(book), 1 if m == 1 else 2)
                values.append(max(c.estimated_gain for c in book))
                self.assertTrue(all(c.action_index in legal(game) for c in book))
            self.assertGreater(values[1], values[0])
            self.assertGreater(values[2], values[0])

    def test_ready_book_claim_releases_a_real_merchant(self):
        for m in (1, 2, 3):
            game = create_headless_game(m, 3, seed=712)
            player = game.current_player
            route = next(
                r
                for r in game.selected_map.routes
                if any("Book" in c.upgrade_city_type for c in r.cities)
            )
            for post in route.posts:
                spend_fixture_piece(player, "square")
                post.claim(player, "square")
            validate_game(game)
            prior = player.personal_supply_circles
            selected = next(
                c
                for c in adaptive_goal_candidates(game, legal(game))
                if c.kind == "Book" and c.ready
            )
            apply(game, selected.action_index)
            self.assertEqual(player.book, 3)
            self.assertEqual(player.personal_supply_circles, prior + 1)
