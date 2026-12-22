import unittest
from unittest.mock import Mock, patch

import pygame

from drawing import game_analysis
from game.game_runner import create_headless_game
from notation.game_archive import CompletedGame, GameArchive, GameFilter
from notation.setup import city_code


class FinalCityViewTests(unittest.TestCase):
    def setUp(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)

    def test_names_office_multiplicity_control_empty_and_unknown_are_distinct(self):
        board = create_headless_game(2, 3, seed=0).selected_map
        first, second = sorted(board.cities, key=lambda city: city.name)[:2]
        game = CompletedGame(
            2,
            3,
            False,
            (),
            final_office_cities_by_seat=(((city_code(first), 2), (city_code(second), 1)), (), ()),
            final_controlled_city_codes_by_seat=((city_code(second),), (city_code(first),), ()),
        )
        self.assertEqual(
            game_analysis._final_city_rows(board, game),
            [
                ("Player 1", (f"{first.name} ×2", second.name), (second.name,)),
                ("Player 2", ("None",), (first.name,)),
                ("Player 3", ("None",), ("None",)),
            ],
        )
        unknown = CompletedGame(2, 3, False, ())
        self.assertEqual(
            game_analysis._final_city_rows(board, unknown),
            [(f"Player {seat}", ("n/a",), ("n/a",)) for seat in (1, 2, 3)],
        )

    def test_multiple_matches_never_render_one_games_names_or_a_union(self):
        selected = CompletedGame(2, 3, False, ())
        outside_scope = CompletedGame(1, 3, False, ())
        labels = []
        real_font = pygame.font.Font

        def capture(*args):
            real = real_font(*args)
            font = Mock(wraps=real)

            def render(label, *args):
                labels.append(label)
                return real.render(label, *args)

            font.render.side_effect = render
            return font

        for games, expect_rows in (
            ((selected, outside_scope), True),
            ((selected, selected, outside_scope), False),
        ):
            with self.subTest(games=len(games)):
                labels.clear()
                with (
                    patch.object(pygame.font, "Font", side_effect=capture),
                    patch.object(
                        game_analysis, "_final_city_rows", wraps=game_analysis._final_city_rows
                    ) as rows,
                ):
                    game_analysis.render_heat_board(
                        GameArchive(games, 0, 0, 0),
                        GameFilter(),
                        view_map=2,
                        view_seats=3,
                        metric="final_cities_players",
                    )
                self.assertEqual(rows.call_count, int(expect_rows))
                self.assertEqual(
                    "For totals or averages, choose Board and moves by player." in labels,
                    not expect_rows,
                )

    def test_all_city_names_fit_nine_actual_boards_without_scroll(self):
        draw = game_analysis._draw_final_cities
        drawn = []

        def check(canvas, board, games):
            ink = pygame.Surface(canvas.get_size(), pygame.SRCALPHA)
            draw(ink, board, games)
            bounds = ink.get_bounding_rect()
            self.assertLess(bounds.bottom, board.map_height)
            self.assertLess(bounds.right, board.map_width)
            drawn.append(bounds)

        for map_num in (1, 2, 3):
            for seats in (3, 4, 5):
                with self.subTest(map_num=map_num, seats=seats):
                    board = create_headless_game(map_num, seats, seed=0).selected_map
                    codes = tuple(map(city_code, board.cities))
                    game = CompletedGame(
                        map_num,
                        seats,
                        False,
                        (),
                        final_office_cities_by_seat=(tuple((code, 6) for code in codes),) * seats,
                        final_controlled_city_codes_by_seat=(codes,) * seats,
                    )
                    with patch.object(game_analysis, "_draw_final_cities", side_effect=check):
                        game_analysis.render_heat_board(
                            GameArchive((game,), 0, 0, 0),
                            GameFilter(),
                            view_map=map_num,
                            view_seats=seats,
                            metric="final_cities_players",
                        )
        self.assertEqual(len(drawn), 9)
