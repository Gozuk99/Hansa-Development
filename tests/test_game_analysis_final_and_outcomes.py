import unittest
from unittest.mock import patch

import pygame

from drawing import game_analysis
from notation.game_archive import CompletedGame, GameArchive, GameFilter, PlayerActionCounts


class FinalScoresAndOutcomeViewTests(unittest.TestCase):
    def setUp(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)

    def render_tables(self, games, metric):
        with patch.object(game_analysis, "_draw_analysis_table") as table:
            game_analysis.render_heat_board(
                GameArchive(games, 0, 0, 0),
                GameFilter(tiles=True, recorded_controller="mixed"),
                view_map=2,
                view_seats=3,
                metric=metric,
            )
        return table.call_args_list

    def test_final_scores_include_components_and_keep_unknown_network_separate(self):
        complete = CompletedGame(
            2,
            3,
            True,
            (),
            human_seats=(2,),
            final_scores=(28, 12, 19),
            final_score_breakdowns_by_seat=(
                (("Initial Points", 20), ("Largest Network Points", 8)),
                (),
                (),
            ),
            largest_network_sizes_by_seat=(4, None, 0),
            final_keys_by_seat=(2, 2, 1),
            final_ability_steps_by_seat=((1, 3, 2, 1, 3), (2, 0, 1, 2, 1), (0, 0, 0, 0, 0)),
        )
        other = CompletedGame(2, 3, True, (), human_seats=(1, 2, 3), final_scores=(60, 3, 4))
        upper, lower = self.render_tables((complete, other), "final_scores_players")
        self.assertEqual(upper.args[1], "Final scores by player")
        self.assertEqual(
            upper.args[-1][0], ("Player 1", "28", "20", "n/a", "n/a", "n/a", "n/a", "8", "n/a")
        )
        self.assertEqual(
            lower.args[-1],
            [
                ("Player 1", "4", "2", "3 (lvl 2)", "All", "4", "2", "Black"),
                ("Player 2", "n/a", "2", "3 (lvl 3)", "3", "3", "3", "Orange"),
                ("Player 3", "0", "1", "2", "3", "2", "1", "White"),
            ],
        )
        unknown = CompletedGame(2, 3, True, (), human_seats=(2,), final_scores=(20, 10, 5))
        upper, lower = self.render_tables((complete, unknown), "final_scores_players")
        self.assertEqual(upper.args[-1][0][1:3], ("24.0", "20.0 (1/2)"))
        self.assertEqual(
            lower.args[-1][0],
            (
                "Player 1",
                "4.0 (1/2)",
                "2.0 (1/2)",
                "2.0 (1/2)",
                "4.0 (1/2)",
                "3.0 (1/2)",
                "2.0 (1/2)",
                "4.0 (1/2)",
            ),
        )
        self.assertIn(("Privilege level", 1510), lower.args[3])
        _, lower = self.render_tables((unknown,), "final_scores_players")
        self.assertEqual(lower.args[-1][0], ("Player 1", *("n/a",) * 7))

    def test_winners_comparison_uses_official_ties_and_verified_seat_counts(self):
        game = CompletedGame(
            2,
            3,
            True,
            (),
            human_seats=(1,),
            final_scores=(24, 24, 18),
            winner_seats=(1, 2),
            largest_network_sizes_by_seat=(5, None, 0),
            recorded_actions_by_seat=(
                PlayerActionCounts(income=0, placements=8, moves=0),
                PlayerActionCounts(income=2, placements=4),
                PlayerActionCounts(income=4, placements=3, moves=6),
            ),
        )
        unknown = CompletedGame(2, 3, True, (), human_seats=(1,), final_scores=(30, 15, 10))
        wrong_favour = CompletedGame(
            2, 3, False, (), human_seats=(1,), winner_seats=(1,), final_scores=(99, 1, 0)
        )
        (table,) = self.render_tables((game, unknown, wrong_favour), "winner_comparison")
        self.assertEqual(
            tuple(label for label, _ in table.args[3]),
            ("Metric", "Winners (seats: 2)", "Other players (seats: 1)"),
        )
        self.assertEqual(
            [
                row
                for row in table.args[-1]
                if row[0]
                in (
                    "Final VP",
                    "Largest network",
                    "Income actions",
                    "Place actions",
                    "Move actions (paid)",
                )
            ],
            [
                ("Final VP", "24.0 (2)", "18.0 (1)"),
                ("Largest network", "5.0 (1)", "0.0 (1)"),
                ("Income actions", "1.0 (2)", "4.0 (1)"),
                ("Place actions", "6.0 (2)", "3.0 (1)"),
                ("Move actions (paid)", "0.0 (1)", "6.0 (1)"),
            ],
        )
        self.assertEqual(len(table.args[-1]), 16)
        self.assertIn(("Markers used for effects", "n/a (0)", "n/a (0)"), table.args[-1])

    def test_winner_table_fits_above_footer_on_every_board(self):
        draw = game_analysis._draw_analysis_table

        def check(canvas, heading, subtitle, columns, rows, **layout):
            ink = pygame.Surface(canvas.get_size(), pygame.SRCALPHA)
            draw(ink, heading, subtitle, columns, rows, **layout)
            bounds = ink.get_bounding_rect()
            self.assertEqual(len(rows), 16)
            self.assertLess(bounds.bottom, canvas.get_height() - game_analysis._FOOTER_HEIGHT)
            self.assertLess(bounds.right, canvas.get_width() - game_analysis._SIDEBAR_WIDTH)

        for map_num in (1, 2, 3):
            for seats in (3, 4, 5):
                with self.subTest(map_num=map_num, seats=seats):
                    game = CompletedGame(map_num, seats, False, (), winner_seats=(1,))
                    with patch.object(
                        game_analysis, "_draw_analysis_table", side_effect=check
                    ) as table:
                        game_analysis.render_heat_board(
                            GameArchive((game,), 0, 0, 0),
                            GameFilter(),
                            view_map=map_num,
                            view_seats=seats,
                            metric="winner_comparison",
                        )
                    table.assert_called_once()

    def test_final_track_table_fits_all_boards(self):
        draw = game_analysis._draw_analysis_table

        def check(canvas, heading, subtitle, columns, rows, **layout):
            if heading != "Final tracks and network by player":
                return
            ink = pygame.Surface(canvas.get_size(), pygame.SRCALPHA)
            draw(ink, heading, subtitle, columns, rows, **layout)
            bounds = ink.get_bounding_rect()
            self.assertEqual(len(rows[0]), 8)
            self.assertLess(bounds.bottom, canvas.get_height() - game_analysis._FOOTER_HEIGHT)
            self.assertLess(bounds.right, canvas.get_width() - game_analysis._SIDEBAR_WIDTH)

        for map_num in (1, 2, 3):
            for seats in (3, 4, 5):
                with self.subTest(map_num=map_num, seats=seats):
                    game = CompletedGame(
                        map_num,
                        seats,
                        False,
                        (),
                        final_keys_by_seat=(2,) * seats,
                        largest_network_sizes_by_seat=(12,) * seats,
                        final_ability_steps_by_seat=((2, 3, 3, 2, 3),) * seats,
                    )
                    missing = CompletedGame(map_num, seats, False, ())
                    with patch.object(
                        game_analysis, "_draw_analysis_table", side_effect=check
                    ) as table:
                        for games in ((game,), (game, missing)):
                            game_analysis.render_heat_board(
                                GameArchive(games, 0, 0, 0),
                                GameFilter(),
                                view_map=map_num,
                                view_seats=seats,
                                metric="final_scores_players",
                            )
                    self.assertEqual(table.call_count, 4)
