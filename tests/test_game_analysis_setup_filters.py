from functools import cache
from itertools import permutations
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pygame

from drawing import game_analysis
from game.game_runner import create_headless_game
from notation.game_archive import CompletedGame, GameArchive, GameFilter, _completed_facts
from notation.htn import parse
from notation.replay import replay
from notation.setup import board_addresses
from tests.htn_fixtures import base_seed_124_htn, favour_htn


@cache
def completed(text):
    """Share immutable derived facts; callers never share a mutable replay board."""
    parsed = parse(text)
    result = replay(parsed)
    assert result.game.game_end
    return _completed_facts(parsed, result)


class GameAnalysisSetupFilterTests(unittest.TestCase):
    def test_verified_favour_display_and_purchases_are_distinct(self):
        bought = completed(favour_htn(185, True))
        not_bought = completed(favour_htn(193, False))
        disabled = completed(base_seed_124_htn())
        unavailable = CompletedGame(1, 3, True, ())

        self.assertEqual(bought.offered_tiles, ("IT", "DA", "CS"))
        self.assertEqual(bought.purchased_tiles, ((3, "IT"),))
        self.assertEqual(not_bought.purchased_tiles, ())
        self.assertEqual(disabled.offered_tiles, ())
        self.assertEqual(disabled.purchased_tiles, ())
        self.assertIsNone(unavailable.purchased_tiles)

        games = (bought, not_bought, disabled, unavailable)
        for scope, expected in (
            (GameFilter(), games),
            (GameFilter(tiles=False), (disabled,)),
            (GameFilter(offered_tile="DA"), (bought, not_bought)),
            (GameFilter(purchased_tile="IT"), (bought,)),
            (GameFilter(purchased_tile="DA"), ()),
            (GameFilter(purchased_tile="none"), (not_bought,)),
            (GameFilter(offered_tile="IT", purchased_tile="none"), (not_bought,)),
        ):
            self.assertEqual(tuple(game for game in games if scope.matches(game)), expected)

    def test_starter_assignments_match_exact_marker_route_and_map(self):
        text = base_seed_124_htn()
        parsed = parse(text)
        game = completed(text)
        expected = tuple(
            sorted(
                (route, marker[:2])
                for route, marker in (item.split("=") for item in parsed.headers["Markers"].split())
            )
        )
        self.assertEqual(game.starter_markers, expected)
        routes = {marker: route for route, marker in expected}
        scope = GameFilter(
            starter_ap=(1, routes["AP"]),
            starter_m3=(1, routes["M3"]),
            starter_ex=(1, routes["EX"]),
        )
        self.assertTrue(scope.matches(game))
        self.assertFalse(GameFilter(starter_ap=(1, routes["M3"])).matches(game))
        self.assertFalse(GameFilter(starter_ap=(2, routes["AP"])).matches(game))
        self.assertFalse(scope.matches(CompletedGame(1, 3, False, ())))

    def test_starter_selection_switches_only_unfiltered_view_map(self):
        archive = GameArchive(
            (CompletedGame(2, 3, True, (), starter_markers=(("KUL-STT", "M3"),)),), 0, 0, 0
        )
        target = (2, "KUL-STT")
        for initial_map, option, expected_view in (
            (None, target, 2),
            (1, target, 1),
            (None, None, 1),
        ):
            with self.subTest(initial_map=initial_map, option=option):
                scope = GameFilter(
                    map_num=initial_map,
                    offered_tile="DA",
                    starter_m3=target if option is None else None,
                )
                display = Mock()
                display.to_logical.side_effect = lambda pos: pos
                button = pygame.Rect(0, 0, 20, 20)
                row = pygame.Rect(0, 30, 20, 20)
                events = (
                    pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=button.center),
                    pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=row.center),
                    pygame.event.Event(pygame.QUIT),
                )
                controls = (
                    ([(button, "starter_m3")], []),
                    ([(button, "starter_m3")], [(row, "starter_m3", option, "")]),
                    ([], []),
                )
                with (
                    patch.object(
                        game_analysis, "render_heat_board", return_value=display
                    ) as render,
                    patch.object(game_analysis, "_draw_controls", side_effect=controls),
                    patch.object(pygame.event, "wait", side_effect=events),
                    patch.object(
                        game_analysis, "_archive_options", wraps=game_analysis._archive_options
                    ) as options,
                ):
                    game_analysis.play_view(archive, scope, view_map=1, view_seats=3)

                selected_scope = render.call_args.args[1]
                self.assertEqual(selected_scope.map_num, initial_map)
                self.assertEqual(selected_scope.offered_tile, "DA")
                self.assertEqual(selected_scope.starter_m3, option)
                self.assertEqual(render.call_args.kwargs["view_map"], expected_view)
                options.assert_called_once_with(archive)

    def test_source_selection_keeps_other_filters_and_visible_board(self):
        archive = GameArchive((), 0, 0, 0)
        scope = GameFilter(tiles=False, recorded_controller="unknown")
        display = Mock()
        display.to_logical.side_effect = lambda pos: pos
        button = pygame.Rect(0, 0, 20, 20)
        row = pygame.Rect(0, 30, 20, 20)
        # Source dropdown entries can overlap a later filter; the entry wins.
        labels = [(button, "recorded_controller"), (row, "view_map")]
        controls = (
            (labels, []),
            (labels, [(row, "recorded_controller", "human-only", "Human only")]),
            (labels, []),
            (labels, [(row, "recorded_controller", None, "All")]),
            (labels, []),
        )
        events = [
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=rect.center)
            for rect in (button, row, button, row)
        ]
        events.append(pygame.event.Event(pygame.QUIT))
        with (
            patch.object(game_analysis, "render_heat_board", return_value=display) as render,
            patch.object(game_analysis, "_draw_controls", side_effect=controls),
            patch.object(pygame.event, "wait", side_effect=events),
        ):
            game_analysis.play_view(archive, scope, view_map=2, view_seats=4)
        self.assertEqual(
            [call.args[1].recorded_controller for call in render.call_args_list],
            ["unknown", "human-only", None],
        )
        for call in render.call_args_list:
            self.assertIs(call.args[1].tiles, False)
            self.assertEqual(
                call.kwargs, {"view_map": 2, "view_seats": 4, "metric": "displacements"}
            )

    def test_all_dropdown_choices_fit_smallest_logical_board(self):
        pygame.font.init()
        games = []
        for map_num in (1, 2, 3):
            board = create_headless_game(map_num, 3, seed=0)
            route_slots, _ = board_addresses(board)
            routes = [
                route
                for route, slot in route_slots.items()
                if board.selected_map.routes[slot].bonus_marker is not None
            ]
            for markers in permutations(("AP", "M3", "EX")):
                games.append(
                    CompletedGame(
                        map_num, 3, False, (), starter_markers=tuple(zip(routes, markers))
                    )
                )
        archive = GameArchive(tuple(games), 0, 0, 0)
        display = SimpleNamespace(canvas=pygame.Surface((2110, 1449)))
        view = {"view_map": 1, "view_seats": 3, "metric": "displacements"}
        scope = GameFilter()
        for field in (
            "recorded_controller",
            "metric",
            "starter_ap",
            "starter_m3",
            "starter_ex",
            "offered_tile",
            "purchased_tile",
        ):
            labels, choices = game_analysis._draw_controls(display, scope, view, field, archive)
            self.assertTrue(choices)
            self.assertTrue(all(display.canvas.get_rect().contains(rect) for rect, *_ in choices))
            # The menu overlays later controls; play_view resolves choices first.
            if field == "starter_ap":
                self.assertTrue(
                    any(
                        control.collidepoint(row.center)
                        for row, *_ in choices
                        for control, other in labels
                        if other != field
                    )
                )
            for row, *_ in choices:
                self.assertEqual(sum(rect.collidepoint(row.center) for rect, *_ in choices), 1)
            if field != "metric":
                self.assertTrue(any(item[2] is None for item in choices))


if __name__ == "__main__":
    unittest.main()
