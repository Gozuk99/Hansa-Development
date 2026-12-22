import unittest
from unittest.mock import patch

import pygame

from drawing import game_analysis
from notation.game_archive import CompletedGame, GameArchive, GameFilter
from tests.htn_fixtures import base_seed_124_htn, favour_htn
from tests.test_game_analysis_setup_filters import completed


class FavourAcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.bought = completed(favour_htn(185, True))
        cls.not_bought = completed(favour_htn(193, False))
        cls.disabled = completed(base_seed_124_htn())

    def test_offered_denominator_and_actual_purchases(self):
        unknown = CompletedGame(1, 3, True, ())
        archive = GameArchive((self.bought, self.not_bought, self.disabled, unknown), 0, 0, 0)
        matching, unavailable, rows = archive.favour_acquisition_counts(
            GameFilter(map_num=1, player_count=3)
        )
        self.assertEqual((matching, unavailable), (4, 1))
        counts = {
            tile: (offered, bought, first, winners)
            for tile, offered, bought, first, winners in rows
        }
        self.assertEqual(counts["IT"], (2, 1, 1, 1))
        self.assertEqual(counts["DA"], (2, 0, 0, 0))
        self.assertEqual(counts["CS"], (1, 0, 0, 0))
        self.assertEqual(counts["DC"], (1, 0, 0, 0))
        self.assertEqual(counts["XA"], (0, 0, 0, 0))
        self.assertEqual(counts["AS"], (0, 0, 0, 0))
        matching, unavailable, rows = archive.favour_acquisition_counts(
            GameFilter(tiles=True, purchased_tile="none")
        )
        self.assertEqual((matching, unavailable), (1, 0))
        self.assertIn(("IT", 1, 0, 0, 0), rows)
        self.assertEqual(archive.favour_acquisition_counts(GameFilter(map_num=2))[:2], (0, 0))

    def test_first_purchase_and_co_winners_count_once(self):
        game = CompletedGame(
            1,
            4,
            True,
            (),
            winner_seats=(1, 3),
            offered_tiles=("DA", "XA", "IT", "CS"),
            purchased_tiles=((3, "XA"), (2, "IT"), (1, "CS")),
        )
        archive = GameArchive((game,), 0, 0, 0)
        matching, unknown, rows = archive.favour_acquisition_counts(GameFilter())
        self.assertEqual((matching, unknown), (1, 0))
        self.assertIn(("XA", 1, 1, 1, 1), rows)
        self.assertIn(("IT", 1, 1, 0, 0), rows)
        self.assertIn(("CS", 1, 1, 0, 1), rows)
        self.assertIn(("DA", 1, 0, 0, 0), rows)

    def test_displayed_board_and_offered_percent_labels(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        other = CompletedGame(
            2, 3, True, (), winner_seats=(1,), offered_tiles=("DA",), purchased_tiles=((1, "DA"),)
        )
        unknown = CompletedGame(1, 3, True, ())
        archive = GameArchive((self.bought, self.not_bought, other, unknown), 0, 0, 0)
        with (
            patch.object(game_analysis, "_draw_analysis_table") as table,
            patch.object(game_analysis, "draw_routes", wraps=game_analysis.draw_routes) as routes,
        ):
            game_analysis.render_heat_board(
                archive, GameFilter(), view_map=1, view_seats=3, metric="favour_acquisition"
            )
        routes.assert_not_called()
        upper, lower = table.call_args_list
        _, title, subtitle, columns, rows = upper.args
        self.assertEqual(title, "Favour tile acquisition")
        self.assertIn("1 unavailable", subtitle)
        self.assertEqual(
            tuple(label for label, _ in columns),
            ("Tile", "Offered", "Bought", "Buy %", "First", "Winners"),
        )
        self.assertIn(("Income on others' Income", "2", "1", "50.0%", "1", "1"), rows)
        self.assertIn(("Displace anywhere", "2", "0", "0.0%", "0", "0"), rows)
        self.assertIn(("+1 action", "0", "0", "n/a", "0", "0"), rows)
        self.assertEqual(lower.args[1], "Tiles bought by player")
        self.assertEqual(
            lower.args[-1],
            [("Player 1", "0.0 (2/3)"), ("Player 2", "0.0 (2/3)"), ("Player 3", "0.5 (2/3)")],
        )

    def test_lower_table_shows_recorded_purchase_order_not_seat_order(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        game = CompletedGame(
            1,
            4,
            True,
            (),
            winner_seats=(1,),
            offered_tiles=("DA", "XA", "IT", "CS"),
            purchased_tiles=((3, "XA"), (2, "IT"), (1, "CS")),
            human_seats=(1, 2, 3, 4),
        )
        mixed = CompletedGame(
            1, 4, True, (), offered_tiles=("DA",), purchased_tiles=(), human_seats=(1,)
        )
        with patch.object(game_analysis, "_draw_analysis_table") as table:
            game_analysis.render_heat_board(
                GameArchive((game, mixed), 0, 0, 0),
                GameFilter(tiles=True, recorded_controller="human-only"),
                view_map=1,
                view_seats=4,
                metric="favour_acquisition",
            )
        self.assertEqual(table.call_args.args[1], "Tile purchase order")
        self.assertEqual(
            table.call_args.args[-1],
            [
                ("1", "Player 3", "+1 action"),
                ("2", "Player 2", "Income on others' Income"),
                ("3", "Player 1", "4 pts per owned city"),
            ],
        )

    def test_single_game_without_verified_order_is_not_zero_purchases(self):
        known = CompletedGame(1, 3, True, (), purchased_tiles=())
        unknown = CompletedGame(1, 3, True, ())
        with patch.object(game_analysis, "_draw_analysis_table") as table:
            game_analysis._draw_player_tile_purchases(None, [known])
            game_analysis._draw_player_tile_purchases(None, [unknown])
        self.assertEqual(
            [call.args[2] for call in table.call_args_list],
            ["No tiles were bought in this game.", "Tile purchase order is unverified."],
        )
        self.assertTrue(all(call.args[-1] == [] for call in table.call_args_list))


if __name__ == "__main__":
    unittest.main()
