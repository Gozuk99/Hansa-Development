from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import pygame

from drawing import game_analysis
from drawing.new_game_menu import WINDOW_SIZE, NewGameMenu
from notation.export_base import export_base_game
from notation.game_archive import (
    CompletedGame,
    GameArchive,
    GameFilter,
    read_game_archive,
)
from notation.setup import board_addresses, city_code
from tests.htn_fixtures import base_seed_124_htn, east_seed_185_htn, favour_htn
from tests.test_htn_rotation_export import completed_rotation_game


class GameAnalysisTests(unittest.TestCase):
    def test_footer_describes_only_a_single_verified_game_sample(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        real_font = pygame.font.Font
        counts = []

        def capture(*args):
            font = real_font(*args)
            wrapper = Mock(wraps=font)

            def render(label, *render_args):
                surface = font.render(label, *render_args)
                if label[:1].isdigit() and "verified games match this view" in label:
                    counts.append((label, surface.get_width()))
                return surface

            wrapper.render.side_effect = render
            return wrapper

        for map_num in (1, 2, 3):
            verified = CompletedGame(map_num, 3, False, (), route_arrivals=())
            missing = CompletedGame(map_num, 3, False, ())
            outside = CompletedGame(map_num, 4, False, ())
            for rows, matching, unknown in (
                ((), 0, 0),
                ((verified,), 1, 0),
                ((verified, verified), 2, 0),
                ((verified, missing), 2, 1),
                ((missing,), 1, 1),
            ):
                with self.subTest(map_num=map_num, matching=matching, unknown=unknown):
                    counts.clear()
                    with patch.object(pygame.font, "Font", side_effect=capture):
                        display = game_analysis.render_heat_board(
                            GameArchive((*rows, outside), 0, 0, 0),
                            GameFilter(),
                            view_map=map_num,
                            view_seats=3,
                            metric="route_arrivals",
                        )
                    ((line, width),) = counts
                    prefix = f"{matching} of {len(rows) + 1} verified games match this view"
                    self.assertTrue(line.startswith(prefix))
                    self.assertEqual(
                        "One-game sample; descriptive only." in line, matching - unknown == 1
                    )
                    if unknown:
                        self.assertIn(f"{unknown} route records unavailable", line)
                    self.assertLessEqual(
                        width + 12, display.canvas.get_width() - game_analysis._SIDEBAR_WIDTH
                    )

    def test_child_reads_real_archive_selects_filter_and_draws_heat(self):
        # Match the real launcher: pygame.quit() must not run in the parent.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from tests.test_game_analysis import GameAnalysisTests as T; T()._check_child_view()",
            ],
            env={**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"},
            capture_output=True,
            text=True,
            timeout=40,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def _check_child_view(self):
        text = base_seed_124_htn()
        with TemporaryDirectory() as directory:
            saved = Path(directory) / "completed.htn"
            saved.write_text(text, encoding="utf-8")
            tied_trace, tied_game = completed_rotation_game()
            self.assertEqual([player.order for player in tied_game.end_the_game()], [2, 3])
            tied = Path(directory) / "tied.htn"
            tied.write_text(export_base_game(tied_trace), encoding="utf-8")
            before = {path: path.read_bytes() for path in (saved, tied)}
            displays = []
            render_board = game_analysis.render_heat_board

            def render(*args, **kwargs):
                display = render_board(*args, **kwargs)
                displays.append((display, args[1]))
                if len(displays) == 1:
                    game = game_analysis.create_headless_game(1, 3, seed=0)
                    route, _ = board_addresses(game)
                    post = game.selected_map.routes[route["LUN-PER"]].posts[0]
                    x, y = map(int, post.pos)
                    radius = 18 + round(12 * 12 / 21)
                    self.assertEqual(display.canvas.get_at((x + radius - 1, y))[:3], (215, 48, 66))
                elif len(displays) == 2:
                    self.assertEqual(kwargs["metric"], "claims")
                    heat = args[0].route_activity(args[1], claims=True)
                    self.assertEqual((heat.matching_games, heat.total_events), (1, 13))
                    self.assertIn((1, "GOS-HIL", 2 / 13), heat.rates)
                    game = game_analysis.create_headless_game(1, 3, seed=0)
                    route, _ = board_addresses(game)
                    post = game.selected_map.routes[route["GOS-HIL"]].posts[0]
                    x, y = map(int, post.pos)
                    radius = 18 + round(12 * 2 / 13)
                    self.assertEqual(display.canvas.get_at((x + radius - 1, y))[:3], (215, 48, 66))
                else:
                    self.assertEqual(kwargs["metric"], "winner_cities")
                    archive, scope = args[:2]
                    map_num = scope.map_num
                    codes = ("GOS", "HIL", "OSN") if map_num == 1 else ("ALL", "HAV", "KRA", "KUL")
                    self.assertEqual(
                        archive.winner_city_rates(scope),
                        (1, tuple((map_num, code, 1.0) for code in codes)),
                    )
                    self.assertEqual(archive.winner_city_rates(GameFilter(player_count=4)), (0, ()))
                    game = game_analysis.create_headless_game(map_num, 3, seed=0)
                    city = next(c for c in game.selected_map.cities if city_code(c) == codes[0])
                    bounds = pygame.Rect(city.x_pos, city.y_pos, city.width, city.height)
                    self.assertEqual(
                        display.canvas.get_at(bounds.inflate(8, 8).midtop)[:3], (215, 48, 66)
                    )
                return display

            events = 0

            def next_event():
                nonlocal events
                events += 1
                display = displays[-1][0]
                if events == 1:
                    return pygame.event.Event(pygame.VIDEORESIZE, size=(850, 660))
                if events == 8:
                    return pygame.event.Event(pygame.QUIT)
                y = {2: 384, 3: 444, 4: 384, 5: 474, 6: 56, 7: 146}[events]
                x = display.logical_size[0] - 290
                rect = display.presentation_rect()
                position = (
                    round(rect.x + x * rect.width / display.logical_size[0]),
                    round(rect.y + y * rect.height / display.logical_size[1]),
                )
                return pygame.event.Event(pygame.MOUSEBUTTONUP, pos=position, button=1)

            play = game_analysis.play_view

            def run_view(*args, **kwargs):
                with (
                    patch.object(game_analysis, "render_heat_board", side_effect=render),
                    patch.object(pygame.event, "wait", side_effect=next_event),
                ):
                    play(*args, **kwargs)

            with (
                patch.object(game_analysis, "play_view", side_effect=run_view),
                patch.object(game_analysis, "read_game_archive", wraps=read_game_archive) as scan,
            ):
                game_analysis.main([directory, "--view-map", "2", "--map", "1", "--players", "3"])
            scan.assert_called_once()
            self.assertEqual([scope.map_num for _, scope in displays], [1, 1, 1, 2])
            self.assertEqual({path: path.read_bytes() for path in (saved, tied)}, before)

    def test_rendered_tiles_and_map_filters_use_only_matching_finished_games(self):
        base = base_seed_124_htn()
        tiles = favour_htn(185, True)
        east = east_seed_185_htn()
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, text in (("base", base), ("tiles", tiles), ("east", east)):
                (root / f"{name}.htn").write_text(text, encoding="utf-8")
            archive = read_game_archive(root)
        make_font = pygame.font.Font
        for map_num, enabled, games, events, rings, score in (
            (1, False, 1, 21, 16, "11.3 points per player"),
            (1, True, 1, 0, 0, "26.0 points per player"),
            (2, None, 1, 11, 12, "10.7 points per player"),
            (2, True, 0, 0, 0, "not available"),
        ):
            with self.subTest(map=map_num, tiles=enabled):
                scope = GameFilter(map_num=map_num, player_count=3, tiles=enabled)
                heat = archive.route_activity(scope)
                self.assertEqual((heat.matching_games, heat.total_events), (games, events))
                fonts = []

                def record_font(*args):
                    font = Mock(wraps=make_font(*args))
                    fonts.append(font)
                    return font

                with (
                    patch.object(pygame.draw, "circle", wraps=pygame.draw.circle) as draw,
                    patch.object(pygame.font, "Font", side_effect=record_font),
                ):
                    game_analysis.render_heat_board(archive, scope, view_map=3, view_seats=5)
                labels = [call.args[0] for font in fonts for call in font.render.call_args_list]
                self.assertIn(f"Average final score: {score}.", labels)
                count = f"{games} of 3 verified games match this view; {events} displacements."
                if games == 1:
                    count += " One-game sample; descriptive only."
                self.assertIn(count, labels)
                self.assertIn(
                    "Skipped in full scan: 0 other exclusions; 0 unfinished; 0 duplicates.",
                    labels,
                )
                self.assertEqual(
                    sum(call.args[1] == (215, 48, 66) for call in draw.call_args_list), rings
                )

    def test_winner_first_route_heat_draws_matching_first_actions(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        archive = GameArchive(
            (
                CompletedGame(
                    2,
                    3,
                    False,
                    (),
                    winner_seats=(2, 3),
                    winner_first_routes=((2, "BRA-TAN", 1), (3, "ALL-BRN", 1)),
                ),
                CompletedGame(
                    2,
                    3,
                    True,
                    (),
                    winner_seats=(1,),
                    winner_first_routes=((1, "BRS-FRA", 1),),
                ),
            ),
            0,
            0,
            0,
        )
        scope = GameFilter(map_num=2, player_count=3, tiles=False)
        with patch.object(pygame.draw, "circle", wraps=pygame.draw.circle) as draw:
            game_analysis.render_heat_board(
                archive, scope, view_map=1, view_seats=5, metric="winner_first_routes"
            )
        game = game_analysis.create_headless_game(2, 3, seed=0)
        routes, _ = board_addresses(game)
        expected = {
            tuple(post.pos)
            for route in ("BRA-TAN", "ALL-BRN")
            for post in game.selected_map.routes[routes[route]].posts
        }
        actual = {
            tuple(call.args[2]) for call in draw.call_args_list if call.args[1] == (215, 48, 66)
        }
        self.assertEqual(actual, expected)

    def test_filters_lock_only_their_view_control_and_keep_the_old_selection(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        archive = GameArchive((), 0, 0, 0)
        scope = GameFilter(map_num=3, player_count=5)
        render_board = game_analysis.render_heat_board
        draw_controls = game_analysis._draw_controls
        frames = []
        renders = []
        display = None
        text = []
        make_font = pygame.font.Font

        def recording_font(*args):
            font = make_font(*args)

            def render_label(label, *options):
                text.append(label)
                return font.render(label, *options)

            return Mock(render=render_label)

        def render(archive, scope, **view):
            nonlocal display
            renders.append(
                (scope.map_num, scope.player_count, view["view_map"], view["view_seats"])
            )
            display = render_board(archive, scope, **view)
            return display

        def controls(*args):
            text.clear()
            with patch.object(pygame.font, "Font", side_effect=recording_font):
                labels, choices = draw_controls(*args)
            frames.append((set(text), {field for _, field in labels}))
            return labels, choices

        y_positions = iter((250, 320, 56, 86, 320, 124, 154, 250, 310, 320, 380))

        def click_or_quit():
            y = next(y_positions, None)
            if y is None:
                return pygame.event.Event(pygame.QUIT)
            width, height = display.logical_size
            rect = display.presentation_rect()
            pos = (
                round(rect.x + (width - 290) * rect.width / width),
                round(rect.y + y * rect.height / height),
            )
            return pygame.event.Event(pygame.MOUSEBUTTONUP, pos=pos, button=1)

        with (
            patch.object(game_analysis, "render_heat_board", side_effect=render),
            patch.object(game_analysis, "_draw_controls", side_effect=controls),
            patch.object(pygame.event, "wait", side_effect=click_or_quit),
        ):
            game_analysis.play_view(archive, scope, view_map=1, view_seats=3)

        self.assertEqual(
            renders,
            [
                (3, 5, 1, 3),
                (None, 5, 1, 3),
                (None, None, 1, 3),
                (None, None, 2, 3),
                (None, None, 2, 4),
            ],
        )
        self.assertTrue({"Britannia (filtered)", "5 (filtered)"} <= frames[0][0])
        self.assertTrue({"view_map", "view_seats"}.isdisjoint(frames[0][1]))
        self.assertIn("5 (filtered)", frames[4][0])
        self.assertIn("Base  ▾", frames[4][0])
        self.assertIn("view_map", frames[4][1])
        self.assertNotIn("view_seats", frames[4][1])
        self.assertIn("3  ▾", frames[7][0])
        self.assertIn("view_seats", frames[7][1])

    def test_britannia_route_exists_only_on_its_own_board_layout(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        three = CompletedGame(3, 3, False, ((1, "CAR-NEW", 2),))
        four = CompletedGame(3, 4, False, ())
        archive = GameArchive((three, four), 0, 0, 0)
        game = game_analysis.create_headless_game(3, 3, seed=0)
        routes, _ = board_addresses(game)
        post = game.selected_map.routes[routes["CAR-NEW"]].posts[0]
        x, y = map(int, post.pos)
        for count, expected in ((3, True), (4, False)):
            display = game_analysis.render_heat_board(
                archive, GameFilter(), view_map=3, view_seats=count
            )
            self.assertEqual(display.canvas.get_at((x + 29, y))[:3] == (215, 48, 66), expected)

    def click_menu_then_quit(self, pick, clicks):
        pygame.font.init()
        display = Mock()
        display.canvas = pygame.Surface(WINDOW_SIZE)
        display.to_logical.side_effect = lambda point: point
        task = Mock()
        task.poll.return_value = None
        click = pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(225, 875), button=1)
        with (
            patch("drawing.new_game_menu.ScaledDisplay", return_value=display),
            patch("drawing.new_game_menu.choose_analysis_folder", return_value=pick) as choose,
            patch("drawing.new_game_menu.subprocess.Popen", return_value=task) as launch,
            patch(
                "pygame.event.get",
                return_value=[*[click] * clicks, pygame.event.Event(pygame.QUIT)],
            ),
            patch.object(game_analysis, "read_game_archive") as scan,
        ):
            self.assertIsNone(NewGameMenu().run())
        choose.assert_called_once()
        scan.assert_not_called()
        return launch, task

    def test_menu_launches_only_selected_archive_reaps_on_quit(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            launch, task = self.click_menu_then_quit(folder, clicks=2)
            launch.assert_called_once()
            self.assertEqual(
                launch.call_args.args[0],
                [sys.executable, "-B", "-m", "drawing.game_analysis", "--choose-scan", str(folder)],
            )
            task.terminate.assert_called_once()
            task.wait.assert_called_once_with(timeout=1)

    def test_picker_cancel_opens_no_process_or_archive(self):
        launch, task = self.click_menu_then_quit(None, clicks=1)
        launch.assert_not_called()
        task.terminate.assert_not_called()
