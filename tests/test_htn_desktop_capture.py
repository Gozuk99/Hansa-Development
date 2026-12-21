import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pygame

import hansa_game
from drawing.game_window import GameWindow
from drawing.new_game_menu import NewGameMenu
from drawing.win_odds import WIN_ODDS_WIDTH
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_actions import InvalidActionError
from game.game_config import GameConfiguration, PlayerControl
from game.game_runner import run_game, select_progress_action
from game.structured_actions import (
    BonusMarkerInteraction,
    ControlInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from map_data.constants import PRIVILEGE_COLORS
from notation.export_base import _public_outcome
from notation.htn import parse
from notation.replay import replay
from tests.htn_fixtures import LEGACY_RULES, base_seed_124_record, rules_of, set_fixture_rules
from tests.test_htn_export_base import play_supported_match


def board_click_for(window, index, indices):
    action = DEFAULT_ACTION_CODEC.decode(index)
    game = window.game
    positions = []
    if isinstance(action, PostInteraction):
        _, post = game.post_context(action.post_slot)
        button = 1 if action.shape == PieceShape.TRADER else 3
        positions.append((post.pos, button))
    if isinstance(action, RouteInteraction):
        route = game.selected_map.routes[action.route_slot]
        positions.extend((post.pos, 1) for post in route.posts)
        for city in route.cities:
            positions.extend(
                ((x, y), button)
                for x in range(int(city.x_pos) + 2, int(city.x_pos + city.width), 5)
                for y in range(int(city.y_pos) + 2, int(city.y_pos + city.height), 5)
                for button in (1, 3)
            )
        upgrades = [*game.selected_map.upgrade_cities, game.selected_map.specialprestigepoints]
        for upgrade in upgrades:
            if upgrade.city_name in {city.name for city in route.cities}:
                positions.extend(
                    ((x, y), 1)
                    for x in range(int(upgrade.x_pos) + 2, int(upgrade.x_pos + upgrade.width), 5)
                    for y in range(int(upgrade.y_pos) + 2, int(upgrade.y_pos + upgrade.height), 5)
                )
    for point, button in positions:
        if window.action_for_click(point, button, indices) == index:
            return point, button
    raise AssertionError(f"No mouse target for {action!r} in {game.turn_phase}")


class DesktopHTNCaptureTests(unittest.TestCase):
    def test_completed_other_maps_export_through_the_desktop(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        for map_num, players, seed, board, scores, winner in (
            (2, 3, 124, "HT-EAST", (1, 35, 28), 2),
            (3, 5, 138, "HT-BRIT-45", (51, 7, 20, 22, 8), 1),
            (3, 3, 138, "HT-BRIT-3", (7, 35, 37), 3),
        ):
            with self.subTest(board=board), tempfile.TemporaryDirectory() as directory:
                record, expected = play_supported_match(map_num, players, seed)
                game = GameConfiguration(
                    map_num=map_num,
                    player_count=players,
                    player_controls=(PlayerControl.HUMAN,) * players,
                    seed=seed,
                ).create_game()
                set_fixture_rules(game, rules_of(record))
                window = GameWindow(game, record_htn=True)
                self.addCleanup(window.live_rollouts.close)
                for index in record.action_trace:
                    window._apply_action(index)
                path = Path(directory) / "game.htn"
                with patch("drawing.game_window.choose_htn_file", return_value=path) as picker:
                    window.export_completed_htn()
                    if map_num == 3:
                        # Historical Britannia results are read-only in the desktop.
                        # The exact underlying trace remains independently verifiable.
                        picker.assert_not_called()
                        self.assertFalse(path.exists())
                        text, _ = window._verified_completed_htn()
                        with patch("notation.played_archive.save_played_game") as archive:
                            window.save_completed_for_learning()
                            archive.assert_not_called()
                    else:
                        self.assertTrue(path.is_file(), window.htn_status)
                        picker.assert_called_once()
                        text = path.read_text(encoding="utf-8")
                result = parse(text)
                self.assertEqual(result.headers["Board"], board)
                if map_num == 2:
                    self.assertIn(" +DP", text)
                else:
                    self.assertTrue(
                        any(
                            post.region == "Wales" and post.owner
                            for route in game.selected_map.routes
                            for post in route.posts
                        )
                    )
                levels = {seat: 0 for seat in range(1, players + 1)}
                upgrades = []

                def check_privilege(position, item):
                    for player in position.players:
                        level = PRIVILEGE_COLORS.index(player.privilege)
                        if " +DP" in item.text and player.order == item.seat:
                            upgrades.append(level - levels[player.order])
                        levels[player.order] = level

                imported = replay(result, after_item=check_privilege, **rules_of(record)).game
                if map_num == 2:
                    self.assertEqual(upgrades, [1])
                self.assertEqual(_public_outcome(imported), _public_outcome(expected))
                self.assertEqual(tuple(p.final_score for p in imported.players), scores)
                self.assertEqual([p.order for p in imported.end_the_game()], [winner])

    def test_current_britannia_games_export_from_desktop_with_explicit_end_turn(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        for players, seed, board, scores in (
            (5, 133, "HT-BRIT-45", (1, 13, 20, 1, 6)),
            (3, 131, "HT-BRIT-3", (12, 9, 14)),
        ):
            with self.subTest(board=board), tempfile.TemporaryDirectory() as directory:
                record = run_game(3, players, seed).replay_record()
                expected = record.replay()
                game = GameConfiguration(
                    map_num=3,
                    player_count=players,
                    player_controls=(PlayerControl.HUMAN,) * players,
                    seed=seed,
                ).create_game()
                self.assertEqual(rules_of(game), rules_of(record))
                window = GameWindow(game, record_htn=True)
                self.addCleanup(window.live_rollouts.close)
                for action in record.action_trace:
                    window._apply_action(action)
                self.assertIn(
                    DEFAULT_ACTION_CODEC.encode(ControlInteraction(1)), window._htn_actions
                )
                self.assertFalse(game.legacy_britannia_result)
                path = Path(directory) / "game.htn"
                with patch("drawing.game_window.choose_htn_file", return_value=path) as picker:
                    window.export_completed_htn()
                self.assertTrue(path.is_file(), window.htn_status)
                picker.assert_called_once()
                text = path.read_text(encoding="utf-8")
                parsed = parse(text)
                self.assertEqual(parsed.headers["Board"], board)
                imported = replay(parsed, **rules_of(record)).game
                self.assertEqual(_public_outcome(imported), _public_outcome(expected))
                self.assertEqual(tuple(p.final_score for p in imported.players), scores)
                self.assertEqual([p.order for p in imported.end_the_game()], [3])

    def test_launcher_assigns_a_seed_only_to_supported_fresh_games(self):
        for configuration, eligible in (
            (GameConfiguration(), True),
            (GameConfiguration(map_num=2), True),
            (GameConfiguration(map_num=3), True),
            (GameConfiguration(use_mission_cards=True), False),
            (GameConfiguration(use_emperors_favour=True), True),
            (GameConfiguration(randomize_starting_bonus_marker_locations=True), False),
        ):
            menu = object.__new__(NewGameMenu)
            menu.state = Mock()
            menu.state.build_configuration.return_value = configuration

            def start():
                menu._start()
                return menu.result

            with (
                self.subTest(configuration=configuration),
                patch("pygame.init"),
                patch("pygame.quit"),
                patch(
                    "drawing.new_game_menu.run_new_game_menu",
                    side_effect=start,
                ),
                patch("drawing.game_window.GameWindow") as window,
                patch("drawing.new_game_menu.randbits", return_value=124) as seed,
            ):
                self.assertEqual(hansa_game.main(), 0)
                game = window.call_args.args[0]
                if eligible:
                    seed.assert_called_once_with(64)
                    self.assertEqual(
                        window.call_args.kwargs, {"record_htn": True, "fresh_game": True}
                    )
                    self.assertEqual(game.seed, 124)
                else:
                    seed.assert_not_called()
                    self.assertEqual(
                        window.call_args.kwargs, {"record_htn": False, "fresh_game": True}
                    )
                    self.assertIsNone(game.seed)

    def test_human_and_ai_events_record_once_and_rejected_action_does_not(self):
        pygame.font.init()
        game = GameConfiguration(seed=124).create_game()
        game.players[1].control = PlayerControl.MAGNUS
        display = Mock()
        display.canvas = pygame.Surface((3300, 1350))
        display.to_logical.side_effect = lambda point: (point[0] + WIN_ODDS_WIDTH, point[1])
        with patch("drawing.game_window.ScaledDisplay", return_value=display):
            window = GameWindow(game, record_htn=True)
        applied = []
        legal = window.legal_actions
        income = DEFAULT_ACTION_CODEC.encode(IncomeInteraction(0))

        def human_income_first():
            return sorted(legal(), key=lambda index: index != income)

        def choose_ai(indices):
            applied.append(indices[0])
            return indices[0]

        frames = iter(("keyboard", "income", "income", "ai", "quit"))

        def events():
            frame = next(frames)
            if frame == "keyboard":
                return [
                    pygame.event.Event(pygame.KEYDOWN, key=key)
                    for key in (
                        pygame.K_UP,
                        pygame.K_DOWN,
                        pygame.K_RETURN,
                        pygame.K_KP_ENTER,
                        pygame.K_e,
                    )
                ]
            if frame == "quit":
                return [pygame.event.Event(pygame.QUIT)]
            if frame == "income":
                point = window.layout.action_rects[income].center
                click = pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=point)
                return [click, click]  # At most one play from the same frame.
            return []

        with (
            patch("pygame.event.get", side_effect=events),
            patch.object(window, "choose_ai_action", side_effect=choose_ai),
            patch.object(window, "legal_actions", side_effect=human_income_first),
            patch.object(game, "apply_action", wraps=game.apply_action) as apply,
        ):
            window.run()
        self.assertEqual(len(applied), 1)
        self.assertEqual(len(window._htn_actions), 3)
        self.assertEqual(window._htn_actions, [call.args[0] for call in apply.call_args_list])
        self.assertEqual(window._htn_actions[-1], applied[0])
        with self.assertRaises(InvalidActionError):
            window._apply_action(-1)
        self.assertEqual(len(window._htn_actions), 3)
        self.assertFalse(hasattr(game, "_htn_actions"))

    def test_completed_desktop_game_exports_from_the_result_screen(self):
        self.assert_completed_desktop_export(124, (22, 9, 3), 161, declined_holds=3)

    def test_completed_desktop_export_includes_both_action_grants(self):
        self.assert_completed_desktop_export(125, (9, 20, 3), 199, prefer_grants=True)

    def assert_completed_desktop_export(
        self, seed, scores, decisions, *, prefer_grants=False, declined_holds=0
    ):
        pygame.font.init()
        game = set_fixture_rules(GameConfiguration(seed=seed).create_game(), LEGACY_RULES)
        game.players[1].control = PlayerControl.MAGNUS
        rng = random.Random(seed)
        display = Mock()
        display.canvas = pygame.Surface((3300, 1350))
        display.to_logical.side_effect = lambda point: (point[0] + WIN_ODDS_WIDTH, point[1])
        with patch("drawing.game_window.ScaledDisplay", return_value=display):
            window = GameWindow(game, record_htn=True)
        window.clock = Mock()
        exported = False

        grants = {
            DEFAULT_ACTION_CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[kind]))
            for kind in ("3Actions", "4Actions")
        }

        def choose_action(indices):
            if prefer_grants:
                for index in indices:
                    if index in grants:
                        return index
            return select_progress_action(game, indices, rng)

        def events():
            nonlocal exported
            if game.game_end:
                if exported:
                    return [pygame.event.Event(pygame.QUIT)]
                exported = True
                self.assertGreater(window.htn_rect.width, 0)
                return [
                    pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=window.htn_rect.center)
                ]
            self.assertEqual(window.htn_rect.width, 0)
            if not window.acting_player.control.is_human:
                return []
            # Mouse choices follow the desktop policy, not historical replay legality.
            indices = window.legal_actions()
            index = choose_action(indices)
            rect = window.layout.action_rects.get(index) or window.choice_rects.get(index)
            if rect:
                point, button = rect.center, 1
            else:
                point, button = board_click_for(window, index, indices)
            self.assertEqual(window.action_for_click(point, button, indices), index)
            return [pygame.event.Event(pygame.MOUSEBUTTONUP, button=button, pos=point)]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "desktop.htn"
            with (
                patch("pygame.event.get", side_effect=events),
                patch.object(window, "choose_ai_action", side_effect=choose_action),
                patch("drawing.game_window.choose_htn_file", return_value=path) as dialog,
            ):
                game.set_interactive_errors(False)
                window.run()
                self.assertEqual(window.htn_status, "HTN saved: desktop.htn")
                self.assertTrue(exported)
                dialog.assert_called_once_with()
                text = path.read_text(encoding="utf-8")
                imported = replay(parse(text)).game
                self.assertEqual(_public_outcome(imported), _public_outcome(game))
                self.assertEqual(imported.projected_scores(), scores)
                # The real mouse path offers a final marker; declining adds an
                # explicit End Turn to the native log but no HTN move.
                end_turn = DEFAULT_ACTION_CODEC.encode(ControlInteraction(1))
                held_incomes = [
                    index
                    for index, event in enumerate(window._htn_actions)
                    if isinstance(event, tuple) and event[0] == "income-hold"
                ]
                self.assertEqual(len(held_incomes), declined_holds)
                for index in held_incomes:
                    self.assertEqual(window._htn_actions[index + 1], end_turn)
                self.assertEqual(len(window._htn_actions), decisions + declined_holds)
                if prefer_grants:
                    self.assertIn(" B A3s", text)
                    self.assertIn(" B A4s", text)
                window.export_completed_htn()
                self.assertIn("won't overwrite", window.htn_status)
                self.assertEqual(path.read_text(encoding="utf-8"), text)
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_finished_export_refuses_a_different_displayed_winner(self):
        record = base_seed_124_record()
        window = GameWindow.__new__(GameWindow)
        window._htn_favours = None
        window.game = record.replay()
        window._htn_actions = list(record.action_trace)
        self.assertEqual([player.order for player in window.game.end_the_game()], [1])
        projected = window.game.projected_scores()

        # Only change the saved final score, leaving board and projections untouched.
        window.game.players[1].final_score = window.game.players[0].final_score + 1
        self.assertEqual(window.game.projected_scores(), projected)
        self.assertEqual([player.order for player in window.game.end_the_game()], [2])
        with patch("drawing.game_window.choose_htn_file", return_value=None) as dialog:
            window.export_completed_htn()
        dialog.assert_not_called()
        self.assertIn("does not match the finished game", window.htn_status)

    def test_desktop_export_refuses_incomplete_unsupported_and_divergent_sessions(self):
        record = base_seed_124_record()
        window = GameWindow.__new__(GameWindow)
        window._htn_favours = None
        with patch("drawing.game_window.choose_htn_file") as dialog:
            window.game = GameConfiguration(seed=124).create_game()
            window._htn_actions = []
            window.export_completed_htn()
            self.assertIn("requires a finished game", window.htn_status)

            window.game = record.replay()
            window._htn_actions = None
            window.export_completed_htn()
            self.assertEqual(window.htn_status, "No verified move history to export")

            marker = DEFAULT_ACTION_CODEC.encode(
                BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"])
            )

            def choose_grant(game, legal, rng):
                return marker if marker in legal else select_progress_action(game, legal, rng)

            with patch("game.game_runner.select_progress_action", side_effect=choose_grant):
                unsupported = run_game(1, 3, 131, **LEGACY_RULES)
            self.assertIn(marker, unsupported.action_trace)
            supported_game = window.game
            window.game = unsupported.replay_record().replay()
            window._htn_actions = list(unsupported.action_trace)
            window.export_completed_htn()
            self.assertRegex(
                window.htn_status,
                r"Unsupported (choice|bonus marker) at decision|Unsupported Move:",
            )
            window.game = supported_game

            window._htn_actions = list(record.action_trace)
            window.game.players[0].general_stock_squares += 1
            window.export_completed_htn()
            self.assertIn("does not match the finished game", window.htn_status)
            dialog.assert_not_called()


if __name__ == "__main__":
    unittest.main()
