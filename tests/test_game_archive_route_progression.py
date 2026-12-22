import unittest
from pathlib import Path
from unittest.mock import patch

from game.game_runner import create_headless_game
from notation.game_archive import (
    CompletedGame,
    GameArchive,
    GameFilter,
    _observe_upgrade_steps,
    read_game_archive,
)
from notation.htn import Item
from notation.replay import replay


class RouteProgressionTests(unittest.TestCase):
    def test_verified_archive_observes_both_metrics_in_one_replay(self):
        folder = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games/map2/3p"
        with patch("notation.game_archive.replay", wraps=replay) as scan:
            archive = read_game_archive(folder)
        scan.assert_called_once()
        game = archive.games[0]
        self.assertEqual(game.winner_seats, (2, 3))
        self.assertEqual(len(game.route_arrivals), 50)
        self.assertEqual(game.route_arrivals[0], (1, 1, "BRS-FRA.1", 1))
        self.assertEqual(
            game.upgrade_steps,
            ((1, 4, 8, "Book", 1), (1, 37, 85, "Bank", 1)),
        )
        unknown, heat = archive.route_arrival_activity(GameFilter(map_num=2))
        self.assertEqual((unknown, heat.matching_games, heat.total_events), (0, 1, 50))
        self.assertIn((2, "MAL-VIS", 6), heat.counts)
        self.assertIn((2, "MAL-VIS", 6 / 50), heat.rates)
        matching, unknown, rows = archive.upgrade_progression_counts(GameFilter(map_num=2))
        self.assertEqual((matching, unknown), (1, 0))
        self.assertIn(("Book", 1, 4.0, 0, None), rows)
        self.assertIn(("Bank", 1, 37.0, 0, None), rows)

    def test_filters_keep_unknown_distinct_from_zero_and_use_winner_steps(self):
        archive = GameArchive(
            (
                CompletedGame(
                    2,
                    3,
                    True,
                    (),
                    winner_seats=(2, 3),
                    route_arrivals=((5, 2, "BRA-STT.1", 1), (7, 1, "BRA-TAN.1", 1)),
                    upgrade_steps=(
                        (2, 5, 9, "Keys", 1),
                        (2, 7, 12, "Keys", 2),
                        (1, 9, 15, "Keys", 1),
                    ),
                ),
                CompletedGame(2, 3, True, (), route_arrivals=(), upgrade_steps=()),
                CompletedGame(2, 3, True, ()),
                CompletedGame(1, 3, True, (), route_arrivals=(), upgrade_steps=()),
                CompletedGame(2, 3, False, (), route_arrivals=(), upgrade_steps=()),
            ),
            0,
            0,
            0,
        )
        scope = GameFilter(map_num=2, player_count=3, tiles=True)
        unknown, heat = archive.route_arrival_activity(scope)
        self.assertEqual((heat.matching_games, unknown, heat.total_events), (3, 1, 2))
        self.assertEqual(heat.rates, ((2, "BRA-STT", 0.5), (2, "BRA-TAN", 0.5)))
        matching, unknown, rows = archive.upgrade_progression_counts(scope)
        self.assertEqual((matching, unknown), (3, 1))
        self.assertIn(("Keys", 3, 7.0, 2, 6.0), rows)
        self.assertIn(("Book", 0, None, 0, None), rows)

    def test_simultaneous_advances_share_same_item_and_do_not_invent_first_order(self):
        game = create_headless_game(2, 3, seed=124)
        player = game.current_player
        previous, first, steps = {}, {}, []
        player.perform_upgrade("Actions")
        player.perform_upgrade("Privilege")
        item = Item(1, 1, 0, 0, "")
        _observe_upgrade_steps(game, item, 1, 1, previous, first, steps)
        self.assertEqual(first[0], "Unknown")
        self.assertEqual(set(steps), {(1, 1, 1, "Actions", 1), (1, 1, 1, "Privilege", 1)})

    def test_progression_readout_and_route_heat_use_displayed_scope(self):
        import pygame

        from drawing import game_analysis

        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        archive = GameArchive(
            (
                CompletedGame(
                    2,
                    3,
                    False,
                    (),
                    winner_seats=(2,),
                    route_arrivals=((5, 2, "BRA-STT.1", 1),),
                    upgrade_steps=((2, 5, 9, "Keys", 1),),
                ),
                CompletedGame(1, 3, False, ()),
            ),
            0,
            0,
            0,
        )
        with patch.object(game_analysis, "_draw_analysis_table") as table:
            game_analysis.render_heat_board(
                archive,
                GameFilter(),
                view_map=2,
                view_seats=3,
                metric="upgrade_progression",
            )
        upper, lower = table.call_args_list
        _, title, subtitle, _, rows = upper.args
        self.assertEqual(title, "Completed upgrade progression")
        self.assertIn("1 matching games with verified upgrade facts; 0 unavailable", subtitle)
        self.assertIn(("Keys", "1", "5.0", "1", "5.0"), rows)
        self.assertEqual(lower.args[1], "Upgrade steps by player")
        self.assertEqual(lower.args[-1][1], ("Player 2", "0", "0", "0", "1", "0"))
        with patch.object(pygame.draw, "circle", wraps=pygame.draw.circle) as circles:
            game_analysis.render_heat_board(
                archive,
                GameFilter(),
                view_map=2,
                view_seats=3,
                metric="route_arrivals",
            )
        self.assertTrue(any(call.args[1] == (215, 48, 66) for call in circles.call_args_list))

    def test_board_activity_filters_and_distinguishes_trigger_from_last_turn_seat(self):
        import pygame

        from drawing import game_analysis

        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        verified = CompletedGame(
            2,
            3,
            True,
            (),
            ending_seat=1,
            end_trigger_seat=2,
            pieces_relocated_by_seat=(3, 1, 0),
            bonus_pieces_relocated_by_seat=(1, 2, 0),
            offices_established_by_seat=(2, 3, 1),
            city_controls_acquired_by_seat=(3, 4, 0),
            final_offices_by_seat=(2, 2, 2),
            final_controlled_cities_by_seat=(1, 2, 0),
            human_seats=(1,),
        )
        unknown = CompletedGame(2, 3, True, (), ending_seat=1, human_seats=(1,))
        excluded = (
            CompletedGame(2, 3, True, (), end_trigger_seat=1, human_seats=(1, 2, 3)),
            CompletedGame(2, 3, False, (), end_trigger_seat=1, human_seats=(1,)),
            CompletedGame(2, 4, True, (), end_trigger_seat=1, human_seats=(1,)),
            CompletedGame(1, 3, True, (), end_trigger_seat=1, human_seats=(1,)),
        )
        cases = (
            (
                (verified,),
                ("Player 1", "2", "3", "2", "1"),
                ("Player 1", "3", "1", "No"),
                "Yes",
            ),
            (
                (verified, unknown, *excluded),
                ("Player 1", "2.0 (1/2)", "3.0 (1/2)", "2.0 (1/2)", "1.0 (1/2)"),
                ("Player 1", "3.0 (1/2)", "1.0 (1/2)", "0.0% (1/2)"),
                "100.0% (1/2)",
            ),
            (
                (unknown,),
                ("Player 1", "n/a", "n/a", "n/a", "n/a"),
                ("Player 1", "n/a", "n/a", "n/a"),
                "n/a",
            ),
            (excluded, None, None, None),
        )
        for games, control_row, move_row, player_two_trigger in cases:
            with (
                self.subTest(count=len(games)),
                patch.object(game_analysis, "_draw_analysis_table") as table,
                patch.object(game_analysis, "draw_routes") as routes,
            ):
                game_analysis.render_heat_board(
                    GameArchive(games, 0, 0, 0),
                    GameFilter(tiles=True, recorded_controller="mixed"),
                    view_map=2,
                    view_seats=3,
                    metric="board_players",
                )
                routes.assert_not_called()
                upper, lower = table.call_args_list
                self.assertEqual(upper.args[1], "Offices and city control by player")
                self.assertEqual(lower.args[1], "Movement and game end by player")
                if control_row is None:
                    self.assertEqual(upper.args[-1], [])
                    self.assertEqual(lower.args[-1], [])
                else:
                    self.assertEqual(upper.args[-1][0], control_row)
                    self.assertEqual(lower.args[-1][0], move_row)
                    self.assertEqual(lower.args[-1][1][-1], player_two_trigger)

    def test_upgrade_steps_by_player_preserve_partial_denominator(self):
        from drawing import game_analysis

        verified = CompletedGame(
            2, 3, True, (), upgrade_steps=((1, 4, 6, "Bank", 1), (1, 6, 8, "Bank", 2))
        )
        unknown = CompletedGame(2, 3, True, ())
        with patch.object(game_analysis, "_draw_analysis_table") as table:
            game_analysis._draw_player_upgrades(None, [verified, unknown])
        self.assertEqual(
            table.call_args.args[-1][0],
            ("Player 1", "0.0 (1/2)", "2.0 (1/2)", "0.0 (1/2)", "0.0 (1/2)", "0.0 (1/2)"),
        )


if __name__ == "__main__":
    unittest.main()
