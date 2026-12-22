import unittest
from unittest.mock import patch

import pygame

from drawing import game_analysis
from notation.game_archive import CompletedGame, GameArchive, GameFilter


class MarkerAcquisitionViewTests(unittest.TestCase):
    def test_table_counts_verified_acquisitions_and_winner_subset_by_type(self):
        archive = GameArchive(
            (
                CompletedGame(
                    2,
                    3,
                    True,
                    (),
                    winner_seats=(2, 3),
                    marker_acquisitions=(
                        (1, 4, "BRA-STT", "Move3"),
                        (2, 5, "BRA-STT", "Move3"),
                        (3, 6, "BRA-TAN", "SwapOffice"),
                    ),
                ),
                CompletedGame(2, 3, True, ()),
                CompletedGame(1, 3, True, (), marker_acquisitions=()),
                CompletedGame(2, 3, False, (), marker_acquisitions=()),
            ),
            0,
            0,
            0,
        )
        stats = archive.marker_acquisition_counts(GameFilter(map_num=2, tiles=True))
        with patch.object(game_analysis, "_draw_analysis_table") as table:
            game_analysis._draw_marker_acquisition(None, stats)
        _, heading, subtitle, columns, rows = table.call_args.args
        self.assertEqual(heading, "Bonus-marker acquisition")
        self.assertIn("1 matching games with verified marker facts; 1 unavailable", subtitle)
        self.assertEqual(columns[-1][0], "By winners")
        self.assertIn(("Move 3", "2", "1"), rows)
        self.assertIn(("Swap office", "1", "1"), rows)
        self.assertIn(("Develop ability", "0", "0"), rows)

    def test_unknown_is_not_a_verified_zero(self):
        archive = GameArchive((CompletedGame(2, 3, False, ()),), 0, 0, 0)
        stats = archive.marker_acquisition_counts(GameFilter())
        with patch.object(game_analysis, "_draw_analysis_table") as table:
            game_analysis._draw_marker_acquisition(None, stats)
        self.assertTrue(all(row[1:] == ("n/a", "n/a") for row in table.call_args.args[-1]))

    def test_marker_view_uses_displayed_board_and_restores_heat_map(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        archive = GameArchive(
            (
                CompletedGame(2, 3, False, (), marker_acquisitions=()),
                CompletedGame(1, 3, False, ()),
            ),
            0,
            0,
            0,
        )
        with (
            patch.object(game_analysis, "_draw_marker_acquisition") as table,
            patch.object(game_analysis, "draw_routes", wraps=game_analysis.draw_routes) as routes,
        ):
            display = game_analysis.render_heat_board(
                archive,
                GameFilter(),
                view_map=2,
                view_seats=3,
                metric="marker_acquisition",
            )
            stats = table.call_args.args[1]
            self.assertEqual((stats.matching_games, stats.unknown_games), (1, 0))
            routes.assert_not_called()
            restored = game_analysis.render_heat_board(
                archive, GameFilter(), view_map=2, view_seats=3
            )
            self.assertEqual(display.logical_size, restored.logical_size)
            routes.assert_called_once()

    def test_player_marker_counts_use_same_filters_and_keep_unknowns_distinct(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        verified = CompletedGame(
            2,
            3,
            True,
            (),
            winner_seats=(1,),
            marker_acquisitions=((1, 4, "BRA-STT", "Move3"),),
            marker_uses_by_seat=((0, 1), (0, 0), (0, 0)),
            purchased_tiles=((1, "IT"),),
            human_seats=(1,),
        )
        unknown = CompletedGame(2, 3, True, (), human_seats=(1,))
        other_source = CompletedGame(2, 3, True, (), human_seats=(1, 2, 3))
        other_favour = CompletedGame(2, 3, False, (), human_seats=(1,))
        other_map = CompletedGame(1, 3, True, (), human_seats=(1,))
        other_seats = CompletedGame(2, 4, True, (), human_seats=(1,))
        cases = (
            ((verified,), ("Player 1", "1", "0", "1", "2")),
            (
                (verified, unknown, other_source, other_favour, other_map, other_seats),
                ("Player 1", "1.0 (1/2)", "0.0 (1/2)", "1.0 (1/2)", "2.0 (1/2)"),
            ),
            ((unknown,), ("Player 1", "n/a", "n/a", "n/a", "n/a")),
            ((other_map,), None),
        )
        for games, first_row in cases:
            with (
                self.subTest(games=games),
                patch.object(game_analysis, "_draw_analysis_table") as table,
            ):
                game_analysis.render_heat_board(
                    GameArchive(games, 0, 0, 0),
                    GameFilter(tiles=True, recorded_controller="mixed"),
                    view_map=2,
                    view_seats=3,
                    metric="marker_acquisition",
                )
                upper, lower = table.call_args_list
                self.assertEqual(upper.args[1], "Bonus-marker acquisition")
                self.assertEqual(lower.args[1], "Markers by player")
                if first_row is None:
                    self.assertEqual(lower.args[-1], [])
                else:
                    self.assertEqual(lower.args[-1][0], first_row)


if __name__ == "__main__":
    unittest.main()
