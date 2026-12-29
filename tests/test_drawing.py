import random
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.action_helpers import legal_action_mask, occupy_route
from unittest.mock import Mock, patch

import pygame
import torch

from drawing import drawing_utils

from ai.observation_encoder import ObservationEncoder
from ai.observation_schema import ObservationSchemaCompatibilityError
from drawing.action_ui import TILE_LABELS, action_label, fit_text, phase_prompt
from drawing.ai_observation import public_game_state
from drawing.drawing_utils import (
    draw_completed_cities_indicator,
    draw_route_post,
    draw_upgrades,
    draw_used_bm_section,
    player_board_layout,
    redraw_window,
)
from drawing.game_window import GameWindow
from drawing.new_game_menu import FreshGame, NewGameMenu, NewGameMenuState
from drawing.scaled_display import ScaledDisplay
from drawing.win_odds import WIN_ODDS_WIDTH, draw_win_odds
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import (
    ADDITIONAL_TRADING_POST_SLOT,
    ROUTE_OUTCOME_SLOT_START,
    ActionSchemaCompatibilityError,
    BONUS_MARKER_SLOT_BY_TYPE,
)
from game.game_config import EMPERORS_FAVOUR_TILES, GameConfiguration, PlayerControl
from game.game_runner import replay_game
from game.persistence import load_game, save_game
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    ControlInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
    SupplyInteraction,
    TileInteraction,
)
from map_data.constants import COLOR_NAMES
from map_data.map_attributes import BonusMarker, Map
from tests.test_htn_rotation_export import completed_rotation_game

from tests.htn_fixtures import rules_of


class DrawingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.font.init()

    def test_move_marker_control_labels_preserve_board_button_geometry(self):
        finish = DEFAULT_ACTION_CODEC.encode(ControlInteraction(0))
        for map_num in (1, 2):
            with self.subTest(map_num=map_num):
                window = GameWindow.__new__(GameWindow)
                game = window.game = GameConfiguration(map_num=map_num, seed=124).create_game()
                actor, opponent = game.players[:2]
                window.layout = drawing_utils.DrawLayout()
                with (
                    patch("drawing.drawing_utils.draw_shape"),
                    patch("drawing.drawing_utils.draw_text") as draw_text,
                ):
                    regular = drawing_utils.draw_end_turn(Mock(), game)
                    self.assertEqual(regular.size, (75, 70))
                    self.assertEqual(
                        [call.args[1] for call in draw_text.call_args_list], ["End", "Turn"]
                    )
                    if map_num == 1:
                        game.selected_map.bonus_marker_pool.remove("Move3")
                        actor.bonus_markers.append(BonusMarker("Move3", actor))
                        game.apply_structured_action(
                            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["Move3"])
                        )
                    else:
                        idx, route = next(
                            (idx, route)
                            for idx, route in enumerate(game.selected_map.routes)
                            if route.has_permanent_bm_type == "MoveAny2"
                        )
                        for post in route.posts:
                            if post.required_shape == "circle":
                                if actor.personal_supply_circles == 0:
                                    actor.perform_upgrade("book")
                                actor.personal_supply_circles -= 1
                                post.claim(actor, "circle")
                            else:
                                actor.personal_supply_squares -= 1
                                post.claim(actor, "square")
                        game.apply_structured_action(RouteInteraction(idx, 0))
                    _, post = game.post_context(0)
                    opponent.personal_supply_squares -= 1
                    post.claim(opponent, "square")
                    for picked_up, expected in (
                        (False, ["Skip", "Bonus"]),
                        (True, ["Finish", "Pickups"]),
                    ):
                        if picked_up:
                            game.apply_structured_action(PostInteraction(0, PieceShape.TRADER))
                        draw_text.reset_mock()
                        rect = drawing_utils.draw_end_turn(Mock(), game)
                        self.assertEqual(rect, regular)
                        calls = draw_text.call_args_list
                        self.assertEqual([call.args[1] for call in calls], expected)
                        for call in calls:
                            self.assertLess(call.args[4].size(call.args[1])[0], rect.width)
                        window.layout.action_rects[finish] = rect
                        legal = window.legal_actions()
                        self.assertIn(finish, legal)
                        self.assertEqual(window.action_for_click(rect.center, 1, legal), finish)
                    paid_remaining = actor.actions_remaining
                    game.apply_ai_action(finish)
                    self.assertIs(game.current_player, actor)
                    self.assertEqual(actor.actions_remaining, paid_remaining)
                    self.assertEqual(len(actor.holding_pieces), 1)

    def test_overlapping_post_hitboxes_use_nearest_drawn_post(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        for map_num, point, button, intended, neighbor in (
            (1, (948, 632), 3, 182, 170),  # Minden–Brunswick, next to a different route.
            (3, (584, 1403), 1, 93, 92),  # Consecutive Bristol–Salisbury posts.
            (3, (1245, 1566), 1, 107, 104),  # Canterbury–Calais, next to a different route.
            (3, (692, 1006), 3, 170, 171),  # Only post 49 is drawn at this pixel.
            (1, (1390, 980), 1, 88, 89),  # Exact distance tie preserves board order.
        ):
            with self.subTest(map=map_num, point=point, button=button):
                game = GameConfiguration(map_num=map_num, player_count=3, seed=124).create_game()
                window = GameWindow(game, record_htn=True)
                self.addCleanup(window.live_rollouts.close)
                window.clock = Mock()
                window.display.resize(window.display.logical_size)
                legal = window.legal_actions()
                self.assertIn(intended, legal)
                self.assertIn(neighbor, legal)
                if point == (692, 1006):
                    # Compare actual rendering: post 50 is nearer but transparent here.
                    for index, expected in ((49, True), (50, False)):
                        surface = pygame.Surface(window.screen.get_size(), pygame.SRCALPHA)
                        _, post = game.post_context(index)
                        draw_route_post(surface, post)
                        self.assertEqual(bool(surface.get_at(point).a), expected)
                self.assertIsNone(
                    window.action_for_click(point, button, tuple(i for i in legal if i != intended))
                )
                pygame.event.clear()
                pygame.event.post(
                    pygame.event.Event(
                        pygame.MOUSEBUTTONUP,
                        button=button,
                        pos=(point[0] + WIN_ODDS_WIDTH, point[1]),
                    )
                )
                pygame.event.post(pygame.event.Event(pygame.QUIT))
                window.run()
                self.assertEqual(window._htn_actions, [intended])

    def test_present_skips_rescaling_only_when_size_already_matches(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        display = ScaledDisplay((320, 240), "Presentation test")
        display.canvas.fill((220, 80, 60))
        display.canvas.fill((95, 120, 170), (20, 22, 80, 64))
        resize = pygame.transform.smoothscale
        for window_size, calls in (((344, 240), 0), ((650, 480), 1)):
            with self.subTest(window_size=window_size):
                display.resize(window_size)
                target = display.presentation_rect()
                expected = pygame.Surface(window_size)
                expected.fill((20, 20, 20))
                expected.blit(resize(display.canvas, target.size), target)
                with patch("pygame.transform.smoothscale", wraps=resize) as smoothscale:
                    display.present()
                    self.assertEqual(smoothscale.call_count, calls)
                self.assertEqual(
                    pygame.image.tostring(display.window, "RGB"),
                    pygame.image.tostring(expected, "RGB"),
                )

    def test_quit_ignores_later_save_clicks_in_the_same_event_batch(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        for save_before_quit in (False, True):
            with self.subTest(save_before_quit=save_before_quit):
                window = GameWindow(GameConfiguration(seed=124).create_game())
                window.clock = Mock()
                window.display.resize(window.display.logical_size)
                window.draw_turn_panel(window.legal_actions())
                x, y = window.save_rect.center
                click = pygame.event.Event(
                    pygame.MOUSEBUTTONUP, button=1, pos=(x + WIN_ODDS_WIDTH, y)
                )
                pygame.event.clear()
                if save_before_quit:
                    pygame.event.post(click)
                pygame.event.post(pygame.event.Event(pygame.QUIT))
                pygame.event.post(click)
                with patch("drawing.game_window.choose_save_file", return_value=None) as choose:
                    window.run()
                self.assertEqual(choose.call_count, int(save_before_quit))

    def test_manual_setup_error_does_not_draw_over_bonus_buttons(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        state = NewGameMenuState(
            use_emperors_favour=True,
            emperor_tile_mode="manual",
            emperor_tiles=list(EMPERORS_FAVOUR_TILES[:3]),
            use_promo_markers=True,
            promo_marker_mode="manual",
        )
        menu = NewGameMenu(state)
        menu.display.resize((600, 500))
        menu.draw()
        before = menu.screen.copy()
        presented = pygame.image.tostring(menu.display.window, "RGB")
        buttons = [rect for rect, _ in menu.buttons]

        menu._start()
        self.assertIn("Manual bonus-marker supply", menu.error)
        menu.draw()
        self.assertEqual([rect for rect, _ in menu.buttons], buttons)
        for rect in buttons:
            self.assertEqual(
                pygame.image.tostring(menu.screen.subsurface(rect), "RGB"),
                pygame.image.tostring(before.subsurface(rect), "RGB"),
                rect,
            )
        self.assertNotEqual(pygame.image.tostring(menu.display.window, "RGB"), presented)

    def test_new_game_selection_ignores_later_input_except_window_close(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        start = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)
        cancel_key = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)
        load = pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(585, 878))
        quit_window = pygame.event.Event(pygame.QUIT)
        for events, picker_calls, starts_game in (
            ((start, load, cancel_key, start), 0, True),
            ((load, start, quit_window), 1, False),  # Ignore queued activation after the picker.
            ((start, quit_window), 0, False),
        ):
            with self.subTest(events=events):
                menu = NewGameMenu()
                menu.clock = Mock()
                menu.display.resize(menu.display.logical_size)
                pygame.event.clear()
                for event in events:
                    pygame.event.post(event)
                with patch("drawing.new_game_menu.choose_load_file", return_value=None) as choose:
                    result = menu.run()
                self.assertEqual(choose.call_count, picker_calls)
                if starts_game:
                    self.assertIsInstance(result, FreshGame)
                else:
                    self.assertIsNone(result)

    def test_new_game_mouse_buttons_only_run_their_intended_actions(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        state = NewGameMenuState(
            use_promo_markers=True,
            promo_marker_mode="manual",
            promo_markers=["PlaceAdjacent"],
        )
        menu = NewGameMenu(state)
        menu.clock = Mock()
        menu.display.resize(menu.display.logical_size)
        menu.draw()
        load = next(rect.center for rect, action in menu.buttons if action == menu._load_saved_game)
        marker = next(
            rect.center
            for rect, action in menu.buttons
            if action == ("promo_count", "PlaceAdjacent")
        )

        pygame.event.clear()
        for button, point in (
            (3, load),
            (2, load),
            (2, marker),
            (4, marker),
            (5, marker),
            (3, marker),
            (1, marker),
            (1, load),
        ):
            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=button, pos=point))
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        with (
            patch("drawing.new_game_menu.choose_load_file", return_value=None) as choose,
            patch.object(menu, "_change_promo_count", wraps=menu._change_promo_count) as change,
        ):
            self.assertIsNone(menu.run())
        choose.assert_called_once_with()
        self.assertEqual(
            [call.args for call in change.call_args_list],
            [("PlaceAdjacent", -1), ("PlaceAdjacent", 1)],
        )
        self.assertEqual(state.promo_markers, ["PlaceAdjacent"])

    def test_legacy_britannia_review_labels_recorded_and_corrected_scores(self):
        game = GameConfiguration(
            map_num=3,
            player_count=3,
            player_controls=(PlayerControl.HUMAN,) * 3,
            seed=124,
        ).create_game()
        player = game.current_player
        hereford = next(city for city in game.selected_map.cities if city.name == "Hereford")
        hereford.offices[0].controller = player
        hereford.offices[0].owner_piece_shape = "square"
        player.personal_supply_squares -= 1
        player.score = 20
        game.britannia_rules_version = 0
        game.check_for_game_end()
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.score_panel_seat = 0
        lines = window.score_panel_lines()
        self.assertIn("Historical final scores", lines)
        self.assertNotIn("Official final scores", lines)
        self.assertIn("  Britannia Region Points: 7", lines)
        self.assertIn("  Corrected score: 23", lines)
        with (
            patch("drawing.game_window.choose_save_file", side_effect=AssertionError),
            patch("notation.export_file.write_htn", side_effect=AssertionError),
            patch("notation.played_archive.save_played_game", side_effect=AssertionError),
        ):
            window.save_current_game()
            window.export_completed_htn()
            window.save_completed_for_learning()

    def test_score_panel_public_totals_refresh_and_never_read_missions(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        for map_num, count in ((1, 3), (2, 4), (3, 5), (1, 5), (2, 5)):
            with self.subTest(map_num=map_num, count=count):
                game = GameConfiguration(
                    map_num=map_num,
                    player_count=count,
                    player_controls=(PlayerControl.HUMAN,) * count,
                    use_mission_cards=map_num == 1,
                    seed=124,
                ).create_game()
                window = GameWindow(game)
                with patch.object(game, "get_mission_card_points", side_effect=AssertionError):
                    before = window.score_panel_lines()
                    self.assertIn("Mission points excluded", before)
                    self.assertEqual(sum(line.startswith("Player ") for line in before), count)
                    self.assertNotIn("Mission City Points", "\n".join(before))
                    game.players[0].score += 3
                    after = window.score_panel_lines()
                    self.assertNotEqual(before, after)
                    self.assertIn("  Initial Points: 3", after)
                    window.draw_score_panel()
                    with patch("pygame.draw.rect", wraps=pygame.draw.rect) as draw_rect:
                        window.draw_score_panel()
                    panel = draw_rect.call_args_list[0].args[2]
                    self.assertLessEqual(panel.bottom, window.height)
                    window.score_panel_seat = count - 1
                    selected = window.score_panel_lines()
                    self.assertTrue(
                        any(line.startswith(f"Details: Player {count} · ") for line in selected)
                    )
                    self.assertNotIn("  Initial Points: 3", selected)
                    self.assertTrue(
                        any(
                            line.startswith("Player 1 · ") and line.endswith(": 3")
                            for line in selected
                        )
                    )

    def test_turn_panel_shows_unclipped_city_help_and_long_prompt_on_each_map(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        prompt = "Place every pending marker on a legal empty route"
        choice = DEFAULT_ACTION_CODEC.encode(CityInteraction(0))
        for board in (1, 2, 3):
            with self.subTest(board=board):
                game = GameConfiguration(map_num=board, seed=124).create_game()
                window = GameWindow(game)
                self.addCleanup(window.live_rollouts.close)
                window.display.resize((1024, 500))
                font = window.font
                window.font = Mock(wraps=font)
                window.draw_turn_panel(window.legal_actions())
                self.assertFalse(
                    any("click city:" in call.args[0] for call in window.font.render.call_args_list)
                )
                window.font.render.reset_mock()
                route = next(
                    route
                    for route in game.selected_map.routes
                    if not route.region and all(post.required_shape is None for post in route.posts)
                )
                for post in route.posts:
                    post.claim(game.current_player, "square")
                with patch("drawing.game_window.phase_prompt", return_value=prompt):
                    window.draw_turn_panel([*window.legal_actions(), choice])
                window.display.present()
                messages = [call.args[0] for call in window.font.render.call_args_list]
                self.assertGreater(font.size(prompt)[0], 260)
                self.assertEqual(" ".join(messages[1:3]), prompt)
                self.assertEqual(
                    messages[3:5],
                    ["Left-click city: claim an office", "Right-click city: finish, no office"],
                )
                self.assertTrue(all(font.size(message)[0] <= 260 for message in messages[1:5]))
                first_choice = window.choice_rects[choice]
                self.assertLessEqual(
                    10 + 66 + font.get_linesize() + font.get_height() + 1, first_choice.top
                )
                self.assertLess(first_choice.bottom, window.save_rect.top)
                self.assertLess(window.save_rect.bottom, window.practice_rect.top)
                self.assertLessEqual(game.selected_map.map_width + 1090, window.screen.get_width())
                self.assertTrue(
                    window.display.window.get_rect().contains(window.display.presentation_rect())
                )

    def test_score_panel_keyboard_selects_without_hiding_or_spending_actions(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        window = GameWindow(GameConfiguration(seed=124).create_game())
        window.clock = Mock()  # Scripted events do not need real-time frame pacing.

        def key(code):
            return pygame.event.Event(pygame.KEYDOWN, key=code)

        before = window.game.current_player.actions_remaining
        font = Mock(wraps=window.font)
        window.font = font
        with (
            patch(
                "pygame.event.get",
                side_effect=[
                    [key(pygame.K_3), key(pygame.K_p), key(pygame.K_v), key(pygame.K_2)],
                    [key(pygame.K_4), key(pygame.K_p), pygame.event.Event(pygame.QUIT)],
                ],
            ),
            patch("drawing.game_window.draw_win_odds", wraps=draw_win_odds) as outlook,
        ):
            window.run()
        self.assertEqual(window.score_panel_seat, 1)
        self.assertEqual(window.game.current_player.actions_remaining, before)
        labels = [call.args[0] for call in font.render.call_args_list]
        self.assertEqual(labels.count("Click a player for details"), 2)
        self.assertEqual(outlook.call_count, 2)

    def test_score_rows_select_players_with_mouse_at_normal_and_narrow_sizes(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        for finished, size in ((False, (1600, 900)), (True, (640, 480))):
            with self.subTest(finished=finished, size=size):
                if finished:
                    _, game = completed_rotation_game()
                else:
                    game = GameConfiguration(seed=124).create_game()
                window = GameWindow(game)
                window.clock = Mock()
                window.display.resize(size)
                window.draw_score_panel()
                area = window.display.presentation_rect()
                logical_width, logical_height = window.display.logical_size
                # At game end click the paired outlook row, not the seat-ordered row.
                rows = window.score_rows[len(game.players) :] if finished else window.score_rows
                rect, _ = next((rect, seat) for rect, seat in rows if seat == 1)
                point = (
                    area.x + round((rect.centerx + WIN_ODDS_WIDTH) * area.width / logical_width),
                    area.y + round(rect.centery * area.height / logical_height),
                )
                self.assertTrue(rect.collidepoint(window.map_position(point)))
                before = game.current_player.actions_remaining
                font = Mock(wraps=window.font)
                window.font = font
                with patch(
                    "pygame.event.get",
                    side_effect=[
                        [pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=point)],
                        [pygame.event.Event(pygame.QUIT)],
                    ],
                ):
                    window.run()
                self.assertEqual(window.score_panel_seat, 1)
                self.assertEqual(game.current_player.actions_remaining, before)
                self.assertIn(
                    "Details: Player 2 · Blue",
                    [call.args[0] for call in font.render.call_args_list],
                )

    def test_extra_context_choices_page_with_mouse_and_do_not_list_board_posts(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        game = GameConfiguration(seed=124).create_game()
        window = GameWindow(game)
        window.clock = Mock()  # Scripted events do not need real-time frame pacing.
        actions = [DEFAULT_ACTION_CODEC.encode(PostInteraction(0, PieceShape.TRADER))]
        actions.extend(DEFAULT_ACTION_CODEC.encode(CityInteraction(slot)) for slot in range(12))
        observed = []

        def events():
            if not observed:
                self.assertEqual(list(window.choice_rects), actions[1:10])
                point = window.page_rects[1].center
            elif len(observed) == 1:
                self.assertEqual(list(window.choice_rects), actions[10:])
                point = window.choice_rects[actions[-1]].center
            else:
                return [pygame.event.Event(pygame.QUIT)]
            observed.append(point)
            click = pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=point)
            if len(observed) == 1:
                stale = window.choice_rects[actions[1]].center
                return [click, click, pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=stale)]
            return [click]

        with (
            patch.object(window, "legal_actions", return_value=actions),
            patch.object(window, "_apply_action") as apply,
            patch.object(
                window.display,
                "to_logical",
                side_effect=lambda point: (point[0] + WIN_ODDS_WIDTH, point[1]),
            ),
            patch("pygame.event.get", side_effect=events),
        ):
            window.run()
        apply.assert_called_once_with(actions[-1])

    def test_finished_panel_uses_official_scores_and_completed_breakdown(self):
        game = GameConfiguration(map_num=1, use_mission_cards=True, seed=124).create_game()
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.score_panel_seat = 1
        game.game_end = True
        for seat, player in enumerate(game.players, 1):
            player.final_score = 20 + seat
            player.final_score_breakdown = {"Initial Points": 20, "Mission City Points": seat}
        with patch.object(game, "projected_score_breakdown", side_effect=AssertionError):
            lines = window.score_panel_lines()
        self.assertEqual(
            lines[:4],
            [
                "Official final scores",
                "Player 1 · Green: 21",
                "Player 2 · Blue: 22",
                "Player 3 · Purple: 23",
            ],
        )
        self.assertIn("  Mission City Points: 2", lines)

    def test_main_scoreboard_switches_to_final_points_for_co_winners(self):
        record, finished = completed_rotation_game()
        before = replay_game(
            record.action_trace[:-1],
            record.map_num,
            record.num_players,
            record.seed,
            **rules_of(record),
        )
        self.assertFalse(before.game_end)
        self.assertTrue(finished.game_end)
        self.assertEqual([winner.order for winner in finished.end_the_game()], [2, 3])
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        for game, heading, points, winner_text in (
            (before, "Score Board:", [player.score for player in before.players], []),
            (
                finished,
                "Final scores:",
                [3, 12, 12],
                ["Game Over! It's a tie: BLUE (12 points), PURPLE (12 points)"],
            ),
        ):
            with self.subTest(finished=game.game_end):
                window = GameWindow(game)
                pygame.event.clear()
                pygame.event.post(pygame.event.Event(pygame.QUIT))
                with (
                    patch.object(
                        drawing_utils, "FONT_PLAYERBOARD", wraps=drawing_utils.FONT_PLAYERBOARD
                    ) as scoreboard,
                    patch.object(
                        drawing_utils, "FONT_LARGE", wraps=drawing_utils.FONT_LARGE
                    ) as big,
                ):
                    window.run()
                labels = [call.args[0] for call in scoreboard.render.call_args_list]
                self.assertIn(heading, labels)
                start = labels.index(heading)
                self.assertEqual(
                    labels[start + 1 : start + 4],
                    [f"Player {seat}: {score}" for seat, score in enumerate(points, 1)],
                )
                self.assertEqual(
                    [
                        call.args[0]
                        for call in big.render.call_args_list
                        if "Game Over" in call.args[0]
                    ],
                    winner_text,
                )

    def test_post_label_identifies_the_route_and_local_post(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        route = game.selected_map.routes[1]
        first, second = (city.name for city in route.cities)
        post_slot = len(game.selected_map.routes[0].posts)
        address = f"{first}–{second} #1"
        self.assertEqual(action_label(post_slot, game), f"Place trader · {address}")

        post = route.posts[0]
        post.owner = game.players[1]
        post.owner_piece_shape = "circle"
        color = COLOR_NAMES[post.owner.color].title()
        self.assertEqual(
            action_label(post_slot, game), f"Displace {color} with a trader · {address}"
        )

        game.waiting_for_bm_move3 = True
        self.assertEqual(action_label(post_slot, game), f"Pick up merchant · {address}")
        game.waiting_for_bm_move3 = False
        post.owner = game.current_player
        self.assertEqual(action_label(post_slot, game), f"Pick up merchant · {address}")

        post.owner = None
        game.current_player.holding_pieces = [("square", game.current_player, None)]
        self.assertEqual(action_label(post_slot, game), f"Move trader here · {address}")

    def test_human_suggestion_ranks_only_legal_actions_for_active_responder(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        game.active_player = 1
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.observation_encoder = object()
        window.rng = random.Random(124)
        rng_state = window.rng.getstate()
        window.suggestion_model = lambda _state: torch.tensor([[999.0, 999.0, 2.0, 7.0]])
        with (
            patch("drawing.game_window.public_game_state", return_value=torch.zeros(4)) as view,
            patch("drawing.game_window.action_label", return_value="Suggested legal move") as label,
            patch.object(game, "apply_action") as apply,
        ):
            window.suggest_move([2, 3])
        view.assert_called_once_with(window.observation_encoder, game, game.players[1])
        self.assertEqual([call.args[0] for call in label.call_args_list], [3, 2])
        apply.assert_not_called()
        self.assertEqual(
            window.suggestion,
            (
                "Suggested moves (not win odds)",
                "62.2%: Suggested legal move",
                "37.8%: Suggested legal move",
            ),
        )
        self.assertEqual(window.rng.getstate(), rng_state)
        self.assertIsNone(game.ai_model)

    def test_swap_policy_leaves_human_buttons_and_resumes_mandatory_swap(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        game = GameConfiguration(map_num=1, seed=124).create_game()
        actor, rival = game.players[:2]
        city = next(city for city in game.selected_map.cities if len(city.offices) >= 3)
        for office, owner in zip(city.offices, (rival, actor, rival)):
            stock = f"general_stock_{office.shape}s"
            if not getattr(owner, stock):
                stock = f"personal_supply_{office.shape}s"
            setattr(owner, stock, getattr(owner, stock) - 1)
            office.controller = owner
            office.owner_piece_shape = office.shape
        game.current_full_cities_count = sum(
            city.city_is_full() for city in game.selected_map.cities
        )
        actor.bonus_markers.append(BonusMarker("SwapOffice", owner=actor))
        game.selected_map.bonus_marker_pool.remove("SwapOffice")

        window = GameWindow(game)
        self.addCleanup(window.live_rollouts.close)
        panel = pygame.Rect(game.selected_map.map_width + 810, 10, 280, 488)
        legal = window.legal_actions()
        self.assertIn(592, window._model_actions(legal))
        window.draw_context_choices(panel, legal)
        window._apply_action(window.action_for_click(window.choice_rects[592].center, 1, legal))
        legal = window.legal_actions()
        left, right = legal
        self.assertIn("Swap offices 1/2", action_label(left, game))
        self.assertIn("Swap offices 2/3", action_label(right, game))
        window.draw_context_choices(panel, legal)
        self.assertEqual(window.action_for_click(window.choice_rects[left].center, 1, legal), left)
        self.assertEqual(
            window.action_for_click(window.choice_rects[right].center, 1, legal), right
        )

        def rank(_, choices):
            return [(index, 100.0 if index == left else 0.0) for index in choices]

        window.suggestion_model = game.ai_model = object()
        with patch.object(window, "_rank_legal_actions", side_effect=rank):
            window.suggest_move(legal)
            self.assertTrue(any("Swap offices 2/3" in line for line in window.suggestion))
            self.assertFalse(any("Swap offices 1/2" in line for line in window.suggestion))
            actor.control = PlayerControl.HARD
            self.assertEqual(window.choose_ai_action(legal), right)
            actor.control = PlayerControl.HUMAN

        # Reopen a previously committed save where only the leftward option remains.
        last = city.offices[2]
        stock = f"general_stock_{last.owner_piece_shape}s"
        setattr(rival, stock, getattr(rival, stock) + 1)
        last.controller = last.owner_piece_shape = None
        game.current_full_cities_count = sum(
            city.city_is_full() for city in game.selected_map.cities
        )
        game.ai_model = None
        with TemporaryDirectory() as directory:
            restored = load_game(save_game(game, Path(directory) / "pending-swap.hansa"))
        self.assertTrue(restored.waiting_for_bm_swap_office)
        resumed = GameWindow(restored)
        self.addCleanup(resumed.live_rollouts.close)
        legal = resumed.legal_actions()
        self.assertEqual(legal, [left])
        self.assertEqual(resumed._model_actions(legal), legal)
        resumed.game.current_player.control = PlayerControl.HARD
        resumed.game.ai_model = object()
        with patch.object(resumed, "_rank_legal_actions", side_effect=rank):
            self.assertEqual(resumed.choose_ai_action(legal), left)
        resumed.game.current_player.control = PlayerControl.HUMAN
        resumed.draw_context_choices(panel, legal)
        self.assertEqual(
            resumed.action_for_click(resumed.choice_rects[left].center, 1, legal), left
        )
        resumed._apply_action(left)
        self.assertFalse(restored.waiting_for_bm_swap_office)

    def test_suggested_office_names_the_route_only_when_ambiguous(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        player = game.current_player
        # Complete Stralsund–Malmo (+1 Privilege) and Malmo–Danzig (Place 2).
        for _ in range(2):
            player.perform_upgrade("Book")
        for slot in (2, 4):
            route = game.selected_map.routes[slot]
            occupy_route(player, route, [post.required_shape or "square" for post in route.posts])

        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.suggestion_model = object()
        stralsund, danzig, other_city = (
            DEFAULT_ACTION_CODEC.encode(action)
            for action in (RouteInteraction(2, 2), RouteInteraction(4, 1), RouteInteraction(4, 2))
        )
        values = {stralsund: 10.0, danzig: 5.0, other_city: 1.0}

        def suggest():
            legal = tuple(
                DEFAULT_ACTION_CODEC.encode(action) for action in game.get_legal_actions()
            )
            scores = [(index, values[index]) for index in legal if index in values]
            with patch.object(window, "_rank_legal_actions", return_value=scores) as rank:
                window.suggest_move(legal)
            rank.assert_called_once_with(window.suggestion_model, legal)
            return tuple(line.split(": ", 1)[1] for line in window.suggestion[1:])

        self.assertEqual(
            suggest(),
            ("Office in Malmo · via Stralsund", "Office in Malmo · via Danzig", "Office in Danzig"),
        )
        post = game.selected_map.routes[2].posts[0]
        if post.owner_piece_shape == "circle":
            player.general_stock_circles += 1
        else:
            player.general_stock_squares += 1
        post.reset_post()
        self.assertEqual(suggest(), ("Office in Malmo", "Office in Danzig"))

    def test_suggested_upgrade_names_the_route_only_when_ambiguous(self):
        cases = (
            (2, (21, 22), "Breslau", "Book", ("Krackau", "Frankfurt")),
            (3, (18, 19), "York", "Keys", ("Nottingham", "Durham")),
        )
        for map_num, slots, city, ability, other_cities in cases:
            with self.subTest(map_num=map_num):
                game = GameConfiguration(map_num=map_num, seed=124).create_game()
                player = game.current_player
                routes = [game.selected_map.routes[slot] for slot in slots]
                needed = max(
                    0, sum(len(route.posts) for route in routes) - player.personal_supply_squares
                )
                player.general_stock_squares -= needed
                player.personal_supply_squares += needed
                choices = []
                for slot, route in zip(slots, routes, strict=True):
                    occupy_route(player, route)
                    endpoint = next(
                        i for i, target in enumerate(route.cities) if target.name == city
                    )
                    choices.append(RouteInteraction(slot, ROUTE_OUTCOME_SLOT_START + endpoint * 2))
                window = GameWindow.__new__(GameWindow)
                window.game = game
                legal = tuple(
                    DEFAULT_ACTION_CODEC.encode(action) for action in game.get_legal_actions()
                )
                label = f"Upgrade {ability} in {city}"
                for choice, other_city in zip(choices, other_cities, strict=True):
                    index = DEFAULT_ACTION_CODEC.encode(choice)
                    self.assertIn(index, legal)
                    self.assertEqual(
                        window._suggestion_label(index, legal), f"{label} · via {other_city}"
                    )

                game.apply_structured_action(choices[0])
                remaining = tuple(
                    DEFAULT_ACTION_CODEC.encode(action) for action in game.get_legal_actions()
                )
                index = DEFAULT_ACTION_CODEC.encode(choices[1])
                self.assertIn(index, remaining)
                self.assertEqual(window._suggestion_label(index, remaining), label)

    def test_suggestion_preference_includes_undisplayed_moves_and_drops_nonfinite(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        game = GameConfiguration(map_num=1, seed=124).create_game()
        window = GameWindow(game)
        window.clock = Mock()
        window.display.resize(window.display.logical_size)
        window.suggestion_model = object()
        legal = window.legal_actions()
        # Three equivalent Groningen–Emden posts average 10. Three other legal
        # choices include one equal score and one finite score below the display.
        ranked = {0: 9.0, 1: 11.0, 2: 10.0, 3: 10.0, 7: 0.0, 9: 0.0, 12: float("inf")}
        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        rng = window.rng.getstate()
        remaining = game.current_player.actions_remaining
        with patch.object(
            window,
            "_rank_legal_actions",
            return_value=[(i, ranked.get(i, float("nan"))) for i in legal],
        ) as rank:
            window.run()
        rank.assert_called_once_with(window.suggestion_model, legal)
        self.assertEqual(
            window.suggestion[1:],
            (
                "36.6%: Place trader · Groningen–Emden #2",
                "36.6%: Place trader · Emden–Osnabruck #1",
                "13.4%: Place trader · Kampen–Osnabruck #1",
            ),
        )
        self.assertEqual(window.rng.getstate(), rng)
        self.assertEqual(game.current_player.actions_remaining, remaining)
        with patch.object(window, "_rank_legal_actions", return_value=[(0, float("inf"))]):
            window.suggest_move((0,))
        self.assertEqual(window.suggestion, ("Suggested moves: no finite scores",))

    def test_suggestions_refresh_only_after_a_move_in_the_window(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        game = GameConfiguration(seed=124).create_game()
        window = GameWindow(game)
        window.clock = Mock()
        window.suggestion_model = object()
        window.draw_turn_panel(window.legal_actions())
        window.draw_score_panel()
        post = game.selected_map.routes[0].posts[0]

        def click(point):
            return pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=point)

        with (
            patch(
                "pygame.event.get",
                side_effect=[
                    [click(window.score_rows[1][0].center)],
                    [pygame.event.Event(pygame.VIDEORESIZE, size=(800, 600))],
                    [click(window.save_rect.center)],
                    [click(post.pos)],
                    [pygame.event.Event(pygame.QUIT)],
                ],
            ),
            patch.object(window, "save_current_game") as save,
            patch.object(
                window,
                "_rank_legal_actions",
                side_effect=lambda _model, legal: [(action, 0.0) for action in legal],
            ) as rank,
            patch.object(
                window.display,
                "to_logical",
                side_effect=lambda point: (point[0] + WIN_ODDS_WIDTH, point[1]),
            ),
        ):
            window.run()
        save.assert_called_once_with()
        self.assertEqual(rank.call_count, 2)
        self.assertEqual(window.score_panel_seat, 1)
        self.assertIs(post.owner, game.current_player)
        self.assertEqual(game.current_player.actions_remaining, 1)
        self.assertTrue(window.suggestion)

    def test_suggestion_keeps_long_action_and_exact_route_visible(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        window = GameWindow(GameConfiguration(map_num=2, seed=124).create_game())
        self.addCleanup(window.live_rollouts.close)
        panel = pygame.Rect(0, 0, 280, 488)
        verb = "100.0%: Displace Purple with a trader"
        route = "Waren–Havelberg #1"
        window.suggestion = (f"{verb} · {route}",)
        compact = Mock(wraps=window.compact_suggestion_font)
        window.compact_suggestion_font = compact
        window.screen = Mock(wraps=window.screen)
        self.assertGreater(window.font.size(window.suggestion[0])[0], panel.width - 20)
        window.draw_suggestions(panel)
        drawn = [call.args[0] for call in compact.render.call_args_list]
        self.assertIn("100.0%: Displace Purple with a trader", drawn[0])
        self.assertIn("Waren–Havelberg #1", " ".join(drawn))
        self.assertEqual(window.screen.blit.call_args_list[0].args[1][1], panel.y + 326)

        window.screen.reset_mock()
        window.draw_suggestions(
            panel,
            (
                "Suggested moves (not win odds)",
                "33.3%: Place merchant · Brandenburg–BerlinColln #1",
                "33.3%: Place merchant · Braunsberg–Allenstein #1",
                "33.3%: Office in Brandenburg · via Tangermunde",
            ),
        )
        ink = [
            surface.get_bounding_rect().move(*position)
            for (surface, position), _ in window.screen.blit.call_args_list
        ]
        self.assertEqual(len(ink), 7)
        # Pagination occupies y=302..322; Save starts at y=402.
        self.assertGreaterEqual(ink[0].top, panel.y + 322)
        self.assertLessEqual(ink[-1].bottom, panel.y + 402)
        self.assertTrue(all(above.bottom <= below.top for above, below in zip(ink, ink[1:])))
        self.assertEqual(compact.render.call_args_list[-1].args[0], "via Tangermunde")

    def test_suggestions_keep_distinct_points_only_routes_visible(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        panel = pygame.Rect(0, 0, 280, 488)
        for map_num, slots in ((1, (18, 31)), (2, (25, 26)), (3, (17, 20))):
            for player_count in (3, 4, 5):
                with self.subTest(map_num=map_num, player_count=player_count):
                    game = GameConfiguration(
                        map_num=map_num,
                        player_count=player_count,
                        player_controls=(PlayerControl.HUMAN,) * player_count,
                        seed=124,
                    ).create_game()
                    actor = game.current_player
                    routes = [game.selected_map.routes[slot] for slot in slots]
                    needed = (
                        sum(len(route.posts) for route in routes) - actor.personal_supply_squares
                    )
                    actor.general_stock_squares -= needed
                    actor.personal_supply_squares += needed
                    for route in routes:
                        occupy_route(actor, route)
                    window = GameWindow(game)
                    self.addCleanup(window.live_rollouts.close)
                    claims = tuple(
                        DEFAULT_ACTION_CODEC.encode(RouteInteraction(slot, 0)) for slot in slots
                    )
                    legal = window.legal_actions()
                    self.assertTrue(set(claims).issubset(legal))
                    window.suggestion_model = object()
                    with patch.object(
                        window,
                        "_rank_legal_actions",
                        return_value=[(index, 100) for index in claims],
                    ):
                        window.suggest_move(legal)
                    font = Mock(wraps=window.compact_suggestion_font)
                    window.compact_suggestion_font = font
                    window.draw_suggestions(panel)
                    drawn = [call.args[0] for call in font.render.call_args_list]
                    for route in routes:
                        self.assertIn("—".join(city.name for city in route.cities), drawn)
                    self.assertEqual(drawn.count("50.0%: Complete route (no office):"), 2)

    def test_human_suggestion_reuses_loaded_model_without_checking_disk(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        game.ai_model = object()
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.suggestion_model = None
        with (
            patch("drawing.game_window.ai_model_path", side_effect=ValueError) as lookup,
            patch("drawing.game_window.HansaNN") as construct,
            patch.object(window, "_rank_legal_actions", return_value=[(1, 5.0)]) as rank,
        ):
            window.suggest_move([1])
        lookup.assert_not_called()
        construct.assert_not_called()
        rank.assert_called_once_with(game.ai_model, [1])
        self.assertTrue(window.suggestion[1].startswith("100.0%: "))
        self.assertIs(window.suggestion_model, game.ai_model)

    def test_human_suggestion_loads_the_repo_checkpoint_when_needed(self):
        window = GameWindow.__new__(GameWindow)
        window.game = GameConfiguration(map_num=1, seed=124).create_game()
        window.suggestion_model = None
        from ai.current_model import WIDE_PLAYABLE_PATH

        expected = WIDE_PLAYABLE_PATH
        with (
            patch("game.game_config.Path.is_file", autospec=True, return_value=True) as exists,
            patch("game.game_config.verify_default_playable", side_effect=lambda path: path),
            patch("drawing.game_window.HansaNN") as construct,
            patch.object(window, "_rank_legal_actions", return_value=[(1, 5.0)]) as rank,
        ):
            window.suggest_move([1])
        exists.assert_called_once_with(expected)
        model = construct.return_value
        model.load_model.assert_called_once_with(expected)
        rank.assert_called_once_with(model, [1])

    def test_human_suggestion_reports_incompatible_model_formats(self):
        window = GameWindow.__new__(GameWindow)
        window.game = GameConfiguration(map_num=1, seed=124).create_game()
        window.suggestion_model = None
        model_path = Path("hansa_nn_model.pth")

        for error_type, expected in (
            (ActionSchemaCompatibilityError, "AI model: incompatible move format."),
            (ObservationSchemaCompatibilityError, "AI model: incompatible board format."),
            (RuntimeError, "Suggested moves: model could not run"),
        ):
            with (
                self.subTest(error=error_type),
                patch("drawing.game_window.ai_model_path", return_value=model_path),
                patch("drawing.game_window.HansaNN") as construct,
                patch.object(window, "_rank_legal_actions") as rank,
            ):
                model = construct.return_value
                model.load_model.side_effect = error_type("internal model details")
                window.suggest_move([1])
                model.load_model.assert_called_once_with(model_path)
                rank.assert_not_called()
                self.assertIsNone(window.suggestion_model)
                self.assertEqual(window.suggestion[0], expected)
                if error_type is not RuntimeError:
                    self.assertEqual(window.suggestion[1], "Use a compatible playable model.")

    def test_human_suggestion_requires_checkpoint_and_stays_hidden_for_ai_or_finished(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.suggestion_model = None
        with (
            patch("drawing.game_window.ai_model_path", side_effect=ValueError) as available,
            patch("drawing.game_window.HansaNN") as model,
        ):
            window.suggest_move([1])
            self.assertEqual(
                window.suggestion,
                (
                    "Suggested moves unavailable",
                    "Restore the wide model or launch with --model.",
                ),
            )
            game.current_player.control = PlayerControl.EASY
            window.suggest_move([1])
            game.current_player.control = PlayerControl.HUMAN
            game.game_end = True
            window.suggest_move([1])
        available.assert_called_once()
        model.assert_not_called()

    def test_empty_used_bonus_marker_section_is_hidden(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        player = game.current_player
        surface = pygame.Surface((game.selected_map.map_width + 1100, game.selected_map.map_height))
        board = player_board_layout(game.selected_map.map_width, player)

        with patch("drawing.drawing_utils.draw_text") as draw_text:
            draw_used_bm_section(surface, board, player)

        draw_text.assert_not_called()

    def test_favour_tile_labels_stay_inside_their_live_sections(self):
        tile_order = (EMPERORS_FAVOUR_TILES[-1], *EMPERORS_FAVOUR_TILES[:4])
        widest = tile_order[0]

        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                with self.subTest(map_num=map_num, player_count=player_count):
                    game = GameConfiguration(
                        map_num=map_num,
                        player_count=player_count,
                        player_controls=(PlayerControl.HUMAN,) * player_count,
                        seed=124,
                        use_emperors_favour=True,
                        emperor_tile_mode="manual",
                        emperor_tiles=tile_order[:player_count],
                    ).create_game()
                    actor = game.current_player
                    actor.bonus_markers = [BonusMarker("SwapOffice"), BonusMarker("Move3")]
                    width, height = game.selected_map.map_width, game.selected_map.map_height
                    window = GameWindow.__new__(GameWindow)
                    window.game = game
                    window.choice_rects = {}
                    window.screen = pygame.Surface((width + 1100, height))
                    actions = window.legal_actions()
                    old = drawing_utils.draw_tiles(
                        window.screen, game.tile_pool, width + 500, height - 170
                    )[widest]
                    self.assertGreater(old.right, width + 650)

                    window.layout = redraw_window(window.screen, game, actions)
                    visible = window.layout.tile_rects[widest]
                    self.assertLessEqual(visible.right, width + 650)
                    action = DEFAULT_ACTION_CODEC.encode(
                        TileInteraction(EMPERORS_FAVOUR_TILES.index(widest))
                    )
                    for point in (old.center, visible.center):
                        self.assertEqual(window.action_for_click(point, 1, actions), action)

                    if player_count != 5:
                        continue
                    # Draw the crowded owned-tile case with live Income controls.
                    actor.tiles[:] = tile_order
                    game.tile_pool.clear()
                    labels = [TILE_LABELS[tile].removeprefix("Buy ") for tile in tile_order]
                    board = player_board_layout(width, actor)
                    with patch.object(
                        drawing_utils, "draw_text", wraps=drawing_utils.draw_text
                    ) as paint:
                        layout = redraw_window(window.screen, game, window.legal_actions())
                    bounds = []
                    for call in paint.call_args_list:
                        _, label, x, y, font, *_ = call.args
                        if label in labels:
                            bounds.append((label, pygame.Rect((x, y), font.size(label))))
                    self.assertEqual([label for label, _ in bounds], labels)
                    for index, (_, rect) in enumerate(bounds):
                        self.assertLess(rect.bottom, board.y + board.height - 70)
                        self.assertLessEqual(rect.right, drawing_utils._board_right_tracks_x(board))
                        self.assertFalse(
                            any(rect.colliderect(other) for _, other in bounds[index + 1 :])
                        )
                        self.assertFalse(
                            any(rect.colliderect(other) for other in layout.action_rects.values())
                        )

    def test_marker_moves_show_the_owner_of_each_held_piece_in_order(self):
        for kind, shapes, reversed_pickups in (
            ("MoveAny2", ("square", "square"), False),
            ("MoveAny2", ("square", "square"), True),
            ("MoveAny2", ("square", "circle"), True),
            ("Move3", ("square", "circle"), False),
        ):
            with self.subTest(kind=kind, shapes=shapes, reversed_pickups=reversed_pickups):
                game = GameConfiguration(map_num=3, seed=124).create_game()
                actor, blue, purple = game.players
                route = next(
                    route
                    for route in game.selected_map.routes
                    if route.has_permanent_bm_type == "MoveAny2"
                    and route.cities[0].name == "Canterbury"
                )
                posts = [post for road in game.selected_map.routes for post in road.posts]

                def occupy(post, player, shape):
                    if shape == "circle" and not player.has_general_stock(shape):
                        player.perform_upgrade("Book")
                    stock = (
                        "general_stock" if player.has_general_stock(shape) else "personal_supply"
                    )
                    attr = f"{stock}_{shape}s"
                    setattr(player, attr, getattr(player, attr) - 1)
                    post.claim(player, shape)

                if kind == "MoveAny2":
                    for post in route.posts:
                        occupy(post, actor, post.required_shape or "square")
                outside = [
                    post
                    for post in posts
                    if post not in route.posts and post.region is None and not post.required_shape
                ]
                pieces = list(zip(outside[:2], (blue, purple), shapes, strict=True))
                for post, owner, shape in pieces:
                    occupy(post, owner, shape)
                if reversed_pickups:
                    pieces.reverse()
                if kind == "MoveAny2":
                    game.apply_structured_action(
                        RouteInteraction(game.selected_map.routes.index(route), 0)
                    )
                else:
                    game.selected_map.bonus_marker_pool.remove(kind)
                    actor.bonus_markers.append(BonusMarker(kind, owner=actor))
                    game.apply_structured_action(
                        BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[kind])
                    )

                window = GameWindow.__new__(GameWindow)
                window.game = game
                window.choice_rects = {}
                window.suggestion_model = object()
                for post, _, shape in pieces:
                    interaction = PostInteraction(
                        posts.index(post),
                        PieceShape.MERCHANT if shape == "circle" else PieceShape.TRADER,
                    )
                    index = DEFAULT_ACTION_CODEC.encode(interaction)
                    button = 3 if shape == "circle" else 1
                    self.assertEqual(
                        window.action_for_click(post.pos, button, window.legal_actions()), index
                    )
                    game.apply_ai_action(index)
                if kind == "Move3":
                    game.apply_structured_action(ControlInteraction(0))

                for held_count, (_, owner, shape) in zip((2, 1), pieces, strict=True):
                    color = COLOR_NAMES[owner.color].title()
                    piece = "Merchant" if shape == "circle" else "Trader"
                    self.assertIn(
                        f"Next placement: {color} {piece} ({held_count} held)", phase_prompt(game)
                    )
                    legal = window.legal_actions()
                    index = next(
                        i
                        for i in legal
                        if isinstance(DEFAULT_ACTION_CODEC.decode(i), PostInteraction)
                    )
                    self.assertTrue(
                        action_label(index, game).startswith(f"Move {color} {piece.lower()} here")
                    )
                    with patch.object(window, "_rank_legal_actions", return_value=[(index, 1.0)]):
                        window.suggest_move(legal)
                    self.assertIn(f"Move {color} {piece.lower()} here", window.suggestion[1])
                    dest = game.post_context(DEFAULT_ACTION_CODEC.decode(index).post_slot)[1]
                    self.assertEqual(
                        window.action_for_click(dest.pos, 3 if shape == "circle" else 1, legal),
                        index,
                    )
                    game.apply_ai_action(index)
                    self.assertIs(dest.owner, owner)
                self.assertIs(game.current_player, actor)
                self.assertFalse(game.waiting_for_bm_move_any_2)
                self.assertFalse(game.waiting_for_bm_move3)

    def test_tribute_route_posts_map_to_one_canonical_action(self):
        marker = "Tribute4EstablishingTP"
        supply = [
            kind for kind, count in Map.STANDARD_BONUS_MARKER_SUPPLY.items() for _ in range(count)
        ]
        supply.remove("PlaceAdjacent")
        supply.append(marker)
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                with self.subTest(map_num=map_num, player_count=player_count):
                    game = GameConfiguration(
                        map_num=map_num,
                        player_count=player_count,
                        player_controls=(PlayerControl.HUMAN,) * player_count,
                        use_promo_markers=True,
                        promo_marker_mode="manual",
                        promo_markers=tuple(supply),
                        seed=124,
                    ).create_game()
                    actor = game.current_player
                    game.selected_map.bonus_marker_pool.remove(marker)
                    actor.bonus_markers.append(BonusMarker(marker, owner=actor))
                    game.apply_structured_action(
                        BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[marker])
                    )

                    window = GameWindow.__new__(GameWindow)
                    window.game = game
                    window.choice_rects = {}
                    legal = window.legal_actions()
                    self.assertTrue(legal)
                    for index in legal:
                        action = DEFAULT_ACTION_CODEC.decode(index)
                        route, canonical = game.post_context(action.post_slot)
                        self.assertIs(canonical, route.posts[0])
                        for post in route.posts:
                            self.assertEqual(window.action_for_click(post.pos, 1, legal), index)
                            self.assertIsNone(window.action_for_click(post.pos, 3, legal))
                        secondary = route.posts[1]
                        self.assertIsNone(
                            window.action_for_click(
                                secondary.pos, 1, [choice for choice in legal if choice != index]
                            )
                        )
                    index = legal[0]
                    route, _ = game.post_context(DEFAULT_ACTION_CODEC.decode(index).post_slot)
                    posts_before = [(post.owner, post.owner_piece_shape) for post in route.posts]
                    before = actor.personal_supply_squares
                    game.apply_ai_action(window.action_for_click(route.posts[1].pos, 1, legal))
                    self.assertEqual(route.tribute_owners, [actor])
                    self.assertEqual(actor.personal_supply_squares, before - 1)
                    self.assertEqual(
                        [(post.owner, post.owner_piece_shape) for post in route.posts], posts_before
                    )

    def test_additional_trading_post_names_the_route_for_each_choice(self):
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                with self.subTest(map_num=map_num, player_count=player_count):
                    game = GameConfiguration(
                        map_num=map_num,
                        player_count=player_count,
                        player_controls=(PlayerControl.HUMAN,) * player_count,
                        seed=124,
                    ).create_game()
                    actor, rival = game.players[:2]
                    options = {
                        city: [
                            route
                            for route in city.routes
                            if route.permanent_bonus_marker is None
                            and any(post.required_shape is None for post in route.posts)
                        ]
                        for city in game.selected_map.cities
                        if city.offices
                    }
                    city, routes = min(
                        (
                            (city, routes[:2])
                            for city, routes in options.items()
                            if len(routes) >= 2
                        ),
                        key=lambda option: sum(len(route.posts) for route in option[1]),
                    )

                    def stock_piece(player, shape):
                        stock = (
                            "general_stock"
                            if player.has_general_stock(shape)
                            else "personal_supply"
                        )
                        attr = f"{stock}_{shape}s"
                        setattr(player, attr, getattr(player, attr) - 1)

                    office = city.offices[0]
                    stock_piece(rival, office.shape)
                    office.controller = rival
                    office.owner_piece_shape = office.shape
                    actor.perform_upgrade("Book")
                    for route in routes:
                        for post in route.posts:
                            shape = post.required_shape or "square"
                            stock_piece(actor, shape)
                            post.claim(actor, shape)
                    actor.bonus_markers.append(BonusMarker("PlaceAdjacent", owner=actor))
                    game.selected_map.bonus_marker_pool.remove("PlaceAdjacent")
                    game.apply_structured_action(
                        BonusMarkerInteraction(ADDITIONAL_TRADING_POST_SLOT)
                    )

                    window = GameWindow.__new__(GameWindow)
                    window.game = game
                    window.screen = pygame.Surface(
                        (game.selected_map.map_width + 1100, game.selected_map.map_height)
                    )
                    window.font = Mock(wraps=pygame.font.Font(None, 22))
                    window.compact_suggestion_font = Mock(wraps=pygame.font.Font(None, 16))
                    window.choice_rects, window.page_rects = {}, {}
                    window.context_choices, window.context_page = (), 0
                    window.suggestion_model = object()
                    legal = window.legal_actions()
                    panel = pygame.Rect(game.selected_map.map_width + 810, 10, 280, 488)
                    window.draw_context_choices(panel, legal)
                    rendered = {
                        call.args[0]
                        for font in (window.font, window.compact_suggestion_font)
                        for call in font.render.call_args_list
                    }
                    indices, labels = [], []
                    for route in routes:
                        endpoint = route.cities.index(city)
                        route_slot = game.selected_map.routes.index(route)
                        index = DEFAULT_ACTION_CODEC.encode(
                            RouteInteraction(route_slot, ROUTE_OUTCOME_SLOT_START + 2 * endpoint)
                        )
                        label = f"Trader: {city.name} · via {route.cities[1 - endpoint].name}"
                        self.assertIn(label, rendered)
                        self.assertEqual(
                            window.action_for_click(window.choice_rects[index].center, 1, legal),
                            index,
                        )
                        copy = deepcopy(game)
                        copy.apply_ai_action(index)
                        self.assertTrue(
                            all(
                                post.owner is None
                                for post in copy.selected_map.routes[route_slot].posts
                            )
                        )
                        other_route = game.selected_map.routes.index(
                            next(r for r in routes if r is not route)
                        )
                        self.assertTrue(
                            all(
                                post.owner is copy.current_player
                                for post in copy.selected_map.routes[other_route].posts
                            )
                        )
                        indices.append(index)
                        labels.append(label)
                    with patch.object(
                        window, "_rank_legal_actions", return_value=[(i, 1.0) for i in indices]
                    ):
                        window.suggest_move(legal)
                    self.assertEqual(
                        set(window.suggestion[1:]), {f"50.0%: {label}" for label in labels}
                    )

    def test_place_two_prompts_distinguish_route_pieces_and_optional_regional_bonus(self):
        for map_num, blocked in ((2, False), (3, False), (3, True)):
            with self.subTest(map_num=map_num, blocked=blocked):
                game = GameConfiguration(
                    map_num=map_num,
                    player_count=5 if blocked else 3,
                    player_controls=(PlayerControl.HUMAN,) * (5 if blocked else 3),
                    seed=124,
                ).create_game()
                actor = game.current_player
                kind = "Place2TradesmenFromRoute" if map_num == 2 else "Place2ScotlandOrWales"
                routes = game.selected_map.routes
                source = next(route for route in routes if route.has_permanent_bm_type == kind)

                def occupy(player, post):
                    shape = post.required_shape or "square"
                    stock = (
                        "general_stock" if player.has_general_stock(shape) else "personal_supply"
                    )
                    attr = f"{stock}_{shape}s"
                    setattr(player, attr, getattr(player, attr) - 1)
                    post.claim(player, shape)

                for player in game.players:
                    player.perform_upgrade("Book")
                    if blocked:
                        while player.perform_upgrade("Book"):
                            pass
                for post in source.posts:
                    occupy(actor, post)
                if blocked:
                    for route in routes:
                        for post in route.posts:
                            if post.region in ("Scotland", "Wales") and not post.is_owned():
                                shape = post.required_shape or "square"
                                owner = next(
                                    p
                                    for p in game.players
                                    if p.has_general_stock(shape) or p.has_personal_supply(shape)
                                )
                                occupy(owner, post)
                game.apply_structured_action(RouteInteraction(routes.index(source), 0))

                window = GameWindow.__new__(GameWindow)
                window.game = game
                window.choice_rects = {}
                window.screen = pygame.Surface(
                    (game.selected_map.map_width + 1100, game.selected_map.map_height)
                )
                legal = window.legal_actions()
                window.layout = redraw_window(window.screen, game, legal)
                if map_num == 2:
                    self.assertEqual(phase_prompt(game), "Choose two pieces from the claimed route")
                else:
                    self.assertEqual(
                        phase_prompt(game), "Choose two pieces for Wales or Scotland, or skip"
                    )
                if blocked:
                    skip = DEFAULT_ACTION_CODEC.encode(ControlInteraction(0))
                    self.assertEqual(legal, [skip])
                    self.assertEqual(
                        window.action_for_click(window.layout.action_rects[skip].center, 1, legal),
                        skip,
                    )
                    continue

                mix = next(
                    i
                    for i in legal
                    if isinstance(DEFAULT_ACTION_CODEC.decode(i), IncomeInteraction)
                )
                self.assertEqual(
                    window.action_for_click(window.layout.action_rects[mix].center, 1, legal), mix
                )
                game.apply_ai_action(mix)
                prompt = phase_prompt(game)
                self.assertIn("claimed route" if map_num == 2 else "Wales or Scotland", prompt)
                first = "Merchant" if actor.holding_pieces[0][0] == "circle" else "Trader"
                self.assertIn(f"Next placement: {first} (2 held)", prompt)
                legal = window.legal_actions()
                placed = next(
                    i for i in legal if isinstance(DEFAULT_ACTION_CODEC.decode(i), PostInteraction)
                )
                choice = DEFAULT_ACTION_CODEC.decode(placed)
                self.assertTrue(
                    action_label(placed, game).startswith(f"Place {choice.shape.value} here")
                )
                dest = game.post_context(choice.post_slot)[1]
                if map_num == 3:
                    self.assertIn(dest.region, ("Scotland", "Wales"))
                button = 3 if choice.shape is PieceShape.MERCHANT else 1
                self.assertEqual(window.action_for_click(dest.pos, button, legal), placed)
                game.apply_ai_action(placed)
                self.assertIn("(1 held)", phase_prompt(game))

    def test_displacement_labels_fit_and_follow_the_active_victim(self):
        finish = DEFAULT_ACTION_CODEC.encode(ControlInteraction(0))
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                for shape in (PieceShape.TRADER, PieceShape.MERCHANT):
                    with self.subTest(map_num=map_num, player_count=player_count, shape=shape):
                        anywhere = (map_num, player_count) == (1, 3)
                        game = GameConfiguration(
                            map_num=map_num,
                            player_count=player_count,
                            player_controls=(PlayerControl.HUMAN,) * player_count,
                            seed=124,
                            use_emperors_favour=anywhere,
                            emperor_tile_mode="manual" if anywhere else "random",
                            emperor_tiles=EMPERORS_FAVOUR_TILES[:player_count] if anywhere else (),
                        ).create_game()
                        attacker, victim = game.players[:2]
                        if anywhere:
                            game.tile_pool.remove("DisplaceAnywhere")
                            victim.tiles.append("DisplaceAnywhere")
                            game.DisplaceAnywhereOwner = victim
                            victim.used_bonus_markers = [
                                BonusMarker(game.selected_map.bonus_marker_pool.pop(), victim)
                                for _ in range(2)
                            ]
                        posts = [post for route in game.selected_map.routes for post in route.posts]
                        mask = game.ai_action_mask()
                        origin = min(
                            (
                                slot
                                for slot, post in enumerate(posts)
                                if post.required_shape is None
                                and mask[
                                    DEFAULT_ACTION_CODEC.encode(
                                        PostInteraction(slot, PieceShape.TRADER)
                                    )
                                ]
                            ),
                            key=lambda slot: posts[slot].region is not None,
                        )
                        if shape is PieceShape.MERCHANT:
                            victim.perform_upgrade("Book")
                            victim.perform_upgrade("Book")
                            victim.personal_supply_circles -= 2
                            victim.general_stock_circles += 1
                        else:
                            victim.personal_supply_squares -= 1
                        posts[origin].claim(
                            victim, "square" if shape is PieceShape.TRADER else "circle"
                        )
                        game.apply_structured_action(PostInteraction(origin, PieceShape.TRADER))

                        window = GameWindow.__new__(GameWindow)
                        window.game = game
                        window.screen = pygame.Surface(
                            (game.selected_map.map_width + 1100, game.selected_map.map_height)
                        )
                        window.font = Mock(wraps=pygame.font.Font(None, 22))
                        window.compact_suggestion_font = pygame.font.Font(None, 20)
                        window.suggestion_model = object()
                        window.choice_rects = {}
                        self.assertIs(game.current_player, attacker)
                        self.assertIs(window.acting_player, victim)
                        self.assertIn(
                            "any legal route" if anywhere else "nearest legal route",
                            phase_prompt(game),
                        )
                        with patch.object(
                            drawing_utils, "FONT_LARGE", wraps=drawing_utils.FONT_LARGE
                        ) as banner:
                            drawing_utils.draw_actions_remaining(window.screen, game)
                        self.assertEqual(
                            banner.render.call_args.args,
                            (
                                f"{COLOR_NAMES[attacker.color]} displaced "
                                f"{COLOR_NAMES[victim.color]}: Resolve displacement",
                                True,
                                victim.color,
                            ),
                        )
                        actions = window.legal_actions()
                        self.assertNotIn(finish, actions)
                        supply = next(
                            i
                            for i in actions
                            if isinstance(DEFAULT_ACTION_CODEC.decode(i), SupplyInteraction)
                        )
                        mandatory = next(
                            i
                            for i in actions
                            if isinstance(choice := DEFAULT_ACTION_CODEC.decode(i), PostInteraction)
                            and choice.shape is shape
                        )
                        label = action_label(mandatory, game)
                        self.assertTrue(label.startswith(f"Relocate displaced {shape.value}"))
                        panel = pygame.Rect(0, 0, 280, 488)

                        def verify_suggestion(index, legal, label):
                            window._rank_legal_actions = Mock(return_value=[(index, 100.0)])
                            window.font.render.reset_mock()
                            window.suggest_move(legal)
                            window.draw_suggestions(panel)
                            self.assertIn(
                                f"100.0%: {label}",
                                [call.args[0] for call in window.font.render.call_args_list],
                            )

                        verify_suggestion(supply, actions, f"Use extra {shape.value.title()} first")
                        window.layout = redraw_window(window.screen, game, actions)
                        destination = posts[DEFAULT_ACTION_CODEC.decode(mandatory).post_slot]
                        self.assertEqual(
                            window.action_for_click(
                                destination.pos, 3 if shape is PieceShape.MERCHANT else 1, actions
                            ),
                            mandatory,
                        )
                        game.apply_ai_action(mandatory)
                        actions = window.legal_actions()
                        self.assertIn(finish, actions)
                        verify_suggestion(finish, actions, "Finish: skip extra pieces")
                        with patch.object(
                            drawing_utils, "FONT_LARGE", wraps=drawing_utils.FONT_LARGE
                        ) as banner:
                            drawing_utils.draw_actions_remaining(window.screen, game)
                        self.assertEqual(
                            banner.render.call_args.args,
                            (
                                f"{COLOR_NAMES[attacker.color]} displaced "
                                f"{COLOR_NAMES[victim.color]}: Place extra pieces or finish",
                                True,
                                victim.color,
                            ),
                        )

    def test_favour_purchase_hands_desktop_turn_to_next_player(self):
        tile = "+1Action"
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                for extra_marker in (None, "3Actions", "4Actions"):
                    with self.subTest(map=map_num, seats=player_count, remaining=extra_marker):
                        game = GameConfiguration(
                            map_num=map_num,
                            player_count=player_count,
                            player_controls=(PlayerControl.HUMAN,) * player_count,
                            seed=73,
                            use_emperors_favour=True,
                            emperor_tile_mode="manual",
                            emperor_tiles=EMPERORS_FAVOUR_TILES[:player_count],
                        ).create_game()
                        buyer, incoming = game.players[:2]
                        markers = ["SwapOffice", "SwapOffice"]
                        remaining = [extra_marker, "UpgradeAbility"] if extra_marker else []
                        for kind in [*markers, *remaining]:
                            game.selected_map.bonus_marker_pool.remove(kind)
                            marker = BonusMarker(kind)
                            marker.owner = buyer
                            buyer.bonus_markers.append(marker)

                        window = GameWindow.__new__(GameWindow)
                        window.game = game
                        window.screen = pygame.Surface(
                            (game.selected_map.map_width + 1100, game.selected_map.map_height)
                        )
                        window.font = pygame.font.Font(None, 22)
                        window.choice_rects = {}
                        window.page_rects = {}
                        window.context_choices = ()
                        window.context_page = 0
                        window.live_rollouts = Mock()
                        window._htn_actions = None
                        panel = pygame.Rect(game.selected_map.map_width + 810, 10, 280, 488)
                        legal = window.legal_actions()
                        window.layout = redraw_window(window.screen, game, legal)
                        action = window.action_for_click(
                            window.layout.tile_rects[tile].center, 1, legal
                        )
                        self.assertEqual(action, 641)
                        window._apply_action(action)

                        if remaining:
                            for _ in range(2):
                                self.assertIs(window.acting_player, buyer)
                                legal = window.legal_actions()
                                window.layout = redraw_window(window.screen, game, legal)
                                window.draw_context_choices(panel, legal)
                                rect = (
                                    window.choice_rects.get(592) or window.layout.action_rects[592]
                                )
                                action = window.action_for_click(rect.center, 1, legal)
                                self.assertEqual(action, 592)
                                window._apply_action(action)

                        self.assertIs(window.acting_player, incoming)
                        self.assertEqual(buyer.tiles, [tile])
                        self.assertEqual(
                            [marker.type for marker in buyer.used_bonus_markers], markers
                        )
                        self.assertEqual([marker.type for marker in buyer.bonus_markers], remaining)
                        self.assertNotIn(tile, game.tile_pool)
                        self.assertEqual(phase_prompt(game), "Choose an action — 2 remaining")
                        self.assertTrue(
                            all(
                                not isinstance(
                                    DEFAULT_ACTION_CODEC.decode(index), BonusMarkerInteraction
                                )
                                for index in window.legal_actions()
                            )
                        )
                        font = drawing_utils.FONT_LARGE
                        with patch.object(drawing_utils, "FONT_LARGE", wraps=font) as banner:
                            drawing_utils.draw_actions_remaining(window.screen, game)
                        banner.render.assert_called_once_with("Actions: 2", True, incoming.color)

    def test_tile_card_cannot_answer_an_income_favour(self):
        card = EMPERORS_FAVOUR_TILES[0]
        income_favour = "+1IncomeIfOthersIncome"
        trader_choice = DEFAULT_ACTION_CODEC.encode(TileInteraction(0))
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                with self.subTest(map_num=map_num, player_count=player_count):
                    game = GameConfiguration(
                        map_num=map_num,
                        player_count=player_count,
                        player_controls=(PlayerControl.HUMAN,) * player_count,
                        seed=124,
                        use_emperors_favour=True,
                        emperor_tile_mode="manual",
                        emperor_tiles=EMPERORS_FAVOUR_TILES[:player_count],
                    ).create_game()
                    actor, responder = game.players[:2]
                    actor.bonus_markers = [BonusMarker("SwapOffice"), BonusMarker("Move3")]
                    window = GameWindow.__new__(GameWindow)
                    window.game = game
                    window.screen = pygame.Surface(
                        (game.selected_map.map_width + 1100, game.selected_map.map_height)
                    )
                    window.font = pygame.font.Font(None, 22)
                    window.choice_rects = {}
                    window.page_rects = {}
                    window.context_choices = ()
                    window.context_page = 0
                    layout = redraw_window(window.screen, game, window.legal_actions())
                    window.layout = layout
                    self.assertEqual(
                        window.action_for_click(
                            layout.tile_rects[card].center, 1, window.legal_actions()
                        ),
                        trader_choice,
                    )

                    game.tile_pool.remove(income_favour)
                    responder.tiles.append(income_favour)
                    game.OneIncomeIfOthersIncomeOwner = responder
                    game.begin_income_favour_response(actor)
                    self.assertIs(game.pending_income_favour_owner, responder)
                    legal = window.legal_actions()
                    self.assertIn(trader_choice, legal)
                    layout = redraw_window(window.screen, game, legal)
                    window.layout = layout
                    panel = pygame.Rect(game.selected_map.map_width + 790, 20, 290, 485)
                    window.draw_context_choices(panel, legal)
                    self.assertIsNone(
                        window.action_for_click(layout.tile_rects[card].center, 1, legal)
                    )
                    response = window.action_for_click(
                        window.choice_rects[trader_choice].center, 1, legal
                    )
                    self.assertEqual(response, trader_choice)
                    before = responder.general_stock_squares
                    game.apply_action(response)
                    self.assertEqual(responder.general_stock_squares, before - 1)
                    self.assertIsNone(game.pending_income_favour_owner)

    def test_render_pass_does_not_store_layout_on_engine_objects(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        marker_positions = [marker.position for marker in game.current_player.bonus_markers]
        before = (
            game.tile_rects,
            getattr(game, "opponents_used_bms_rects", None),
            marker_positions,
        )
        surface = pygame.Surface((game.selected_map.map_width + 1100, game.selected_map.map_height))
        legal_actions = legal_action_mask(game).nonzero(as_tuple=True)[0].tolist()

        layout = redraw_window(surface, game, legal_actions)

        after = (
            game.tile_rects,
            getattr(game, "opponents_used_bms_rects", None),
            [marker.position for marker in game.current_player.bonus_markers],
        )
        self.assertEqual(before, after)
        self.assertTrue(all(not hasattr(player, "board") for player in game.players))
        self.assertEqual(
            set(layout.action_rects),
            {action for action in legal_actions if 576 <= action < 581 or action in (736, 737)},
        )

    def test_piece_selection_reuses_income_indices_with_phase_specific_labels(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        game.pending_route_piece_choices = [
            ("square", game.current_player, None),
            ("circle", game.current_player, None),
        ]

        self.assertEqual(phase_prompt(game), "Choose two pieces from the claimed route")
        self.assertEqual(action_label(576, game), "2 Traders")
        self.assertEqual(action_label(577, game), "1 Trader + 1 Merchant")
        self.assertEqual(action_label(578, game), "2 Merchants")

    def test_render_layout_is_stable_across_repeated_frames(self):
        game = GameConfiguration(map_num=3, seed=124).create_game()
        surface = pygame.Surface((game.selected_map.map_width + 1100, game.selected_map.map_height))
        legal_actions = legal_action_mask(game).nonzero(as_tuple=True)[0].tolist()

        first = redraw_window(surface, game, legal_actions)
        second = redraw_window(surface, game, legal_actions)

        self.assertEqual(first.action_rects, second.action_rects)
        self.assertEqual(first.tile_rects, second.tile_rects)

    @patch.object(GameConfiguration, "_load_ai_model", return_value=None)
    def test_ai_private_information_is_not_rendered(self, _):
        game = GameConfiguration(
            map_num=1,
            player_controls=(PlayerControl.EASY, PlayerControl.HUMAN, PlayerControl.HUMAN),
            use_mission_cards=True,
            seed=124,
        ).create_game()
        surface = pygame.Surface((game.selected_map.map_width + 1100, game.selected_map.map_height))

        with patch("drawing.drawing_utils.draw_player_card") as draw_player_card:
            redraw_window(surface, game)

        draw_player_card.assert_not_called()

    def test_human_private_information_is_rendered_only_for_active_player(self):
        game = GameConfiguration(
            map_num=1,
            player_controls=(PlayerControl.HUMAN,) * 3,
            use_mission_cards=True,
            seed=124,
        ).create_game()
        surface = pygame.Surface((game.selected_map.map_width + 1100, game.selected_map.map_height))

        with patch("drawing.drawing_utils.draw_player_card") as draw_player_card:
            redraw_window(surface, game)

        draw_player_card.assert_called_once()
        self.assertIs(draw_player_card.call_args.args[1].player, game.current_player)

    def test_completed_city_count_uses_contrasting_text(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        game.current_full_cities_count = 1
        surface = pygame.Surface((game.selected_map.map_width + 1100, game.selected_map.map_height))

        with patch("drawing.drawing_utils.draw_text") as draw_text:
            draw_completed_cities_indicator(surface, game)

        first_count = draw_text.call_args_list[1]
        self.assertEqual(first_count.args[1], "1")
        self.assertEqual(first_count.args[5], (255, 255, 255))

    def test_special_prestige_track_is_rendered_on_every_map(self):
        surface = pygame.Surface((3000, 1500))
        for map_num in (1, 2, 3):
            with self.subTest(map_num=map_num):
                game = GameConfiguration(map_num=map_num, seed=124).create_game()
                before = surface.copy()
                draw_upgrades(surface, game.selected_map)
                prestige = game.selected_map.specialprestigepoints
                area = pygame.Rect(prestige.x_pos, prestige.y_pos, prestige.width, prestige.height)
                self.assertNotEqual(
                    pygame.image.tostring(before.subsurface(area), "RGB"),
                    pygame.image.tostring(surface.subsurface(area), "RGB"),
                )

    def test_wrong_city_middle_click_never_applies_other_endpoint_upgrade(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        route = next(
            route
            for route in game.selected_map.routes
            if bool(route.cities[0].upgrade_city_type) != bool(route.cities[1].upgrade_city_type)
        )
        upgrade_city = next(city for city in route.cities if city.upgrade_city_type)
        other_city = next(city for city in route.cities if city is not upgrade_city)
        for post in route.posts:
            post.owner = game.current_player
            post.owner_piece_shape = "square"
        legal_actions = legal_action_mask(game).nonzero(as_tuple=True)[0].tolist()
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.action_rects = []
        center = (
            other_city.x_pos + other_city.width // 2,
            other_city.y_pos + other_city.height // 2,
        )

        self.assertIsNone(window.action_for_click(center, 2, legal_actions))

    def test_tribute_and_complete_bank_labels_describe_exact_pieces(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        owner = game.players[1]
        owner.general_stock_squares = 1
        owner.general_stock_circles = 0
        game.begin_tribute_income_responses([owner])
        self.assertEqual(action_label(576, game), "1 Trader")

        game.pending_tribute_income_owners.clear()
        game.active_player = game.current_player_index
        game.current_player.bank = 50
        game.current_player.general_stock_squares = 3
        game.current_player.general_stock_circles = 2
        self.assertEqual(action_label(577, game), "Income: 3 Traders + 1 Merchant")
        self.assertEqual(action_label(578, game), "Income: 3 Traders + 2 Merchants")

    @patch.object(GameConfiguration, "_load_ai_model", return_value=None)
    def test_acting_player_controller_follows_out_of_turn_responder(self, _):
        controls = (PlayerControl.HUMAN, PlayerControl.EASY, PlayerControl.HUMAN)
        game = GameConfiguration(player_controls=controls, seed=124).create_game()
        game.active_player = 1
        window = GameWindow.__new__(GameWindow)
        window.game = game

        self.assertIs(window.acting_player, game.players[1])
        self.assertIs(window.acting_player.control, PlayerControl.EASY)

    @patch.object(GameConfiguration, "_load_ai_model", return_value=None)
    def test_gui_ai_uses_the_legal_actions_already_generated_for_the_frame(self, _):
        game = GameConfiguration(
            player_controls=(PlayerControl.EASY, PlayerControl.HUMAN, PlayerControl.HUMAN),
            seed=124,
        ).create_game()
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.observation_encoder = ObservationEncoder()
        window.rng = random.Random(124)

        class PredictableModel:
            def __call__(self, state):
                return torch.arange(768, dtype=torch.float32).repeat(state.shape[0], 1)

        game.ai_model = PredictableModel()
        with patch.object(game, "ai_action_mask", side_effect=AssertionError("mask rebuilt")):
            selected = window.choose_ai_action([4, 9])

        self.assertIn(selected, (4, 9))

    def test_gui_ai_observation_matches_headless_private_view(self):
        game = GameConfiguration(
            map_num=1,
            player_controls=(PlayerControl.HUMAN,) * 3,
            use_mission_cards=True,
            seed=124,
        ).create_game()
        observer = game.players[0]
        board_data = ObservationEncoder()

        state = public_game_state(board_data, game, observer)
        player_start = board_data.GAME_SIZE

        self.assertGreater(
            state[player_start + 52 : player_start + 55].count_nonzero().item(),
            0,
        )
        opponent_start = player_start + board_data.PLAYER_SIZE
        self.assertEqual(
            state[opponent_start + 52 : opponent_start + 55].count_nonzero().item(),
            0,
        )
        game.selected_map.bonus_marker_pool.reverse()
        self.assertTrue(torch.equal(state, public_game_state(board_data, game, observer)))

    def test_contextual_labels_fit_their_button_width(self):
        font = pygame.font.SysFont(None, 20)
        label = fit_text(font, "Income: 3 Traders + 2 Merchants", 160)

        self.assertLessEqual(font.size(label)[0], 160)

    def test_bonus_marker_labels_follow_payment_and_exchange_context(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        game.waiting_for_buy_tile_with_bm = True
        self.assertEqual(action_label(592, game), "Pay Swap Office")
        self.assertEqual(action_label(600, game), "Pay Additional Trading Post")

        game.waiting_for_buy_tile_with_bm = False
        game.exchange_target_player = game.players[1]
        self.assertEqual(action_label(600, game), "Take used Additional Trading Post")


if __name__ == "__main__":
    unittest.main()
