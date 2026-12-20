import unittest
from pathlib import Path
from unittest.mock import patch

from notation.game_archive import (
    CompletedGame,
    GameArchive,
    GameFilter,
    _completed_facts,
    read_game_archive,
)
from notation.htn import parse
from notation.replay import replay
from notation.setup import city_code


class WinnerOfficeAnalysisTests(unittest.TestCase):
    def test_real_replay_counts_offices_of_each_official_winner(self):
        folder = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games/map2/3p"
        archive = read_game_archive(folder)
        self.assertEqual(len(archive.games), 1)
        facts = archive.games[0]
        self.assertEqual(facts.winner_seats, (2, 3))
        self.assertEqual(facts.winner_office_cities, ("ALL", "HAV", "KRA", "KUL"))
        self.assertEqual(
            archive.winner_office_rates(GameFilter(map_num=2, player_count=3)),
            (1, 0, ((2, "ALL", 1.0), (2, "HAV", 1.0), (2, "KRA", 1.0), (2, "KUL", 1.0))),
        )

    def test_synthetic_contest_counts_two_winner_offices_even_without_city_control(self):
        folder = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games/map2/3p"
        record = parse(next(folder.glob("*.htn")).read_text(encoding="utf-8"))
        result = replay(record)
        game = result.game
        winners = game.end_the_game()
        by_seat = {result.seat(i): player for i, player in enumerate(game.players)}
        self.assertEqual(set(winners), {by_seat[2], by_seat[3]})
        city = next(city for city in game.selected_map.cities if city_code(city) == "HAV")
        self.assertIs(city.offices[0].controller, by_seat[3])
        # Synthetic contested city: two distinct winners own offices, but the
        # losing player controls the city by the rightmost-office tie-break.
        city.offices[1].controller = by_seat[2]
        city.offices[2].controller = by_seat[1]
        self.assertIs(city.determine_controller(), by_seat[1])
        with patch.object(game, "end_the_game", return_value=winners):
            facts = _completed_facts(record, result)
        self.assertNotIn("HAV", facts.winner_cities)
        self.assertEqual(facts.winner_office_cities.count("HAV"), 1)

    def test_unknown_excluded_from_denominator_but_empty_is_zero(self):
        archive = GameArchive(
            (
                CompletedGame(2, 3, False, (), winner_office_cities=("HAV",)),
                CompletedGame(2, 3, False, (), winner_office_cities=()),
                CompletedGame(2, 3, False, ()),
                CompletedGame(1, 3, False, (), winner_office_cities=("HAV",)),
                CompletedGame(2, 3, True, (), winner_office_cities=("HAV",)),
            ),
            0,
            0,
            0,
        )
        self.assertEqual(
            archive.winner_office_rates(GameFilter(map_num=2, player_count=3, tiles=False)),
            (3, 1, ((2, "HAV", 0.5),)),
        )
        self.assertEqual(archive.winner_office_rates(GameFilter(map_num=3)), (0, 0, ()))

    def test_heat_map_marks_an_owned_but_not_controlled_city(self):
        import pygame

        from drawing import game_analysis

        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        archive = GameArchive(
            (CompletedGame(2, 3, False, (), winner_office_cities=("HAV",)),),
            0,
            0,
            0,
        )
        game = game_analysis.create_headless_game(2, 3, seed=0)
        city = next(city for city in game.selected_map.cities if city_code(city) == "HAV")
        bounds = pygame.Rect(city.x_pos, city.y_pos, city.width, city.height).inflate(8, 8)
        display = game_analysis.render_heat_board(
            archive,
            GameFilter(),
            view_map=2,
            view_seats=3,
            metric="winner_offices",
        )
        self.assertEqual(display.canvas.get_at(bounds.midtop)[:3], (215, 48, 66))
        control = game_analysis.render_heat_board(
            archive,
            GameFilter(),
            view_map=2,
            view_seats=3,
            metric="winner_cities",
        )
        self.assertNotEqual(control.canvas.get_at(bounds.midtop)[:3], (215, 48, 66))


if __name__ == "__main__":
    unittest.main()
