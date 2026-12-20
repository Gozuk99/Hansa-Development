import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.action_helpers import legal_action_mask
from unittest import mock

import hansa_game
import pygame
from ai.rank_weights import normalized_rank_weights
from drawing.action_ui import action_label
from drawing.drawing_utils import post_covers_pixel
from drawing.game_window import GameWindow
from drawing.new_game_menu import NewGameMenu, NewGameMenuState
from drawing.scaled_display import ScaledDisplay
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import unmasked_action_groups
from game.action_schema import (
    ADDITIONAL_TRADING_POST_SLOT,
    ROUTE_COMPLETE_SLOT,
    ROUTE_OFFICE_SLOT_START,
    ROUTE_OUTCOME_SLOT_START,
)
from game.game_config import (
    AI_DIFFICULTY_TOP_K,
    EMPERORS_FAVOUR_TILES,
    GameConfiguration,
    PlayerControl,
    choose_ranked_ai_action,
)
from game.structured_actions import BonusMarkerInteraction, RouteInteraction
from game.invariants import validate_game
from game.persistence import load_game, save_game
from map_data.constants import MAX_POSTS
from map_data.map_attributes import BonusMarker, Map


class GameConfigurationTests(unittest.TestCase):
    def test_ai_model_removed_after_path_check_does_not_boot_random_model(self):
        path = Path("hansa_nn_model.pth")
        with (
            mock.patch("game.game_config.ai_model_path", return_value=path),
            mock.patch("ai.ai_model.HansaNN") as construct,
        ):
            construct.return_value.load_model.side_effect = FileNotFoundError
            with self.assertRaisesRegex(ValueError, "Could not load AI model"):
                GameConfiguration._load_ai_model()
        construct.assert_called_once_with()
        construct.return_value.load_model.assert_called_once_with(path)

    def test_missing_ai_weights_do_not_start_a_random_model(self):
        state = NewGameMenuState()
        state.player_controls[1] = PlayerControl.EASY
        menu = object.__new__(NewGameMenu)
        menu.state = state
        menu.result = None
        menu.running = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hansa_nn_model.pth"
            with mock.patch("game.game_config.AI_MODEL_PATH", path, create=True):
                with self.assertRaisesRegex(ValueError, "Missing AI model"):
                    state.build_configuration().create_game()
                menu._start()
        self.assertIsNone(menu.result)
        self.assertTrue(menu.running)
        self.assertIn("Missing AI model", menu.error)

    def test_invalid_present_checkpoint_keeps_menu_open(self):
        state = NewGameMenuState()
        state.player_controls[1] = PlayerControl.EASY
        menu = object.__new__(NewGameMenu)
        menu.state = state
        menu.result = None
        menu.running = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hansa_nn_model.pth"
            path.write_bytes(b"not a checkpoint")
            with mock.patch("game.game_config.AI_MODEL_PATH", path):
                menu._start()
        self.assertIsNone(menu.result)
        self.assertTrue(menu.running)
        self.assertIn("Could not load AI model hansa_nn_model.pth", menu.error)
        self.assertIn("Choose Human", menu.error)

    def test_menu_start_returns_constructed_game_and_loads_ai_once(self):
        state = NewGameMenuState()
        state.player_controls[1] = PlayerControl.EASY
        menu = object.__new__(NewGameMenu)
        menu.state = state
        menu.result = None
        menu.running = True
        shared_model = object()
        with mock.patch.object(
            GameConfiguration, "_load_ai_model", return_value=shared_model
        ) as load_model:
            menu._start()
        load_model.assert_called_once_with()
        self.assertFalse(menu.running)
        self.assertIs(menu.result.game.ai_model, shared_model)

    def test_defaults_assign_every_active_player_to_human(self):
        configuration = GameConfiguration()

        self.assertEqual(configuration.player_count, 3)
        self.assertEqual(
            configuration.player_controls,
            (PlayerControl.HUMAN,) * 3,
        )
        self.assertFalse(configuration.has_ai_players)
        game = configuration.create_game()
        self.assertIsNone(game.ai_model)
        self.assertTrue(all(not hasattr(player, "hansa_nn") for player in game.players))

    def test_ai_seats_share_one_game_owned_model(self):
        configuration = GameConfiguration(
            player_controls=(
                PlayerControl.HUMAN,
                PlayerControl.EASY,
                PlayerControl.HARD,
            )
        )
        shared_model = object()

        with mock.patch.object(
            GameConfiguration,
            "_load_ai_model",
            return_value=shared_model,
        ) as load_model:
            game = configuration.create_game()

        load_model.assert_called_once_with()
        self.assertIs(game.ai_model, shared_model)
        self.assertTrue(all(not hasattr(player, "hansa_nn") for player in game.players))

    def test_every_supported_map_and_player_count_builds_from_configuration(self):
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                with self.subTest(map_num=map_num, player_count=player_count):
                    configuration = GameConfiguration(
                        map_num=map_num,
                        player_count=player_count,
                        player_controls=(PlayerControl.HUMAN,) * player_count,
                        use_mission_cards=map_num == 1,
                        seed=124,
                    )
                    game = configuration.create_game()
                    self.assertEqual(game.map_num, map_num)
                    self.assertEqual(len(game.players), player_count)

    def test_menu_player_count_adds_human_seats_and_map_hides_missions(self):
        state = NewGameMenuState()
        state.set_player_count(5)
        self.assertEqual(state.player_controls, [PlayerControl.HUMAN] * 5)

        state.use_mission_cards = True
        state.set_map(2)
        self.assertFalse(state.use_mission_cards)

    def test_reselecting_player_count_keeps_manual_tiles(self):
        tile = EMPERORS_FAVOUR_TILES[0]
        state = NewGameMenuState(
            use_emperors_favour=True, emperor_tile_mode="manual", emperor_tiles=[tile]
        )

        state.set_player_count(3)
        self.assertEqual(state.emperor_tiles, [tile])

        state.set_player_count(4)
        self.assertEqual(state.player_count, 4)
        self.assertEqual(state.emperor_tiles, [])

    def test_reselecting_manual_mode_keeps_tiles_and_markers(self):
        tile = EMPERORS_FAVOUR_TILES[0]
        marker = "ExchangeBonusMarker"
        state = NewGameMenuState(
            use_emperors_favour=True,
            emperor_tile_mode="manual",
            emperor_tiles=[tile],
            use_promo_markers=True,
            promo_marker_mode="manual",
            promo_markers=[marker],
        )
        menu = object.__new__(NewGameMenu)
        menu.state = state

        menu._set_mode("emperor", "manual")
        menu._set_mode("promo", "manual")
        self.assertEqual(state.emperor_tiles, [tile])
        self.assertEqual(state.promo_markers, [marker])

        menu._set_mode("emperor", "random")
        self.assertEqual(state.emperor_tile_mode, "random")
        self.assertEqual(state.emperor_tiles, [])
        self.assertEqual(state.promo_markers, [marker])

        menu._set_mode("promo", "random")
        self.assertEqual(state.promo_marker_mode, "random")
        self.assertEqual(state.promo_markers, [])

    def test_stale_inactive_player_callback_is_ignored(self):
        state = NewGameMenuState()
        state.set_player_count(5)
        menu = object.__new__(NewGameMenu)
        menu.state = state

        state.set_player_count(3)
        menu._set_control(4, PlayerControl.MAGNUS)

        self.assertEqual(state.player_controls, [PlayerControl.HUMAN] * 3)

    def test_configuration_rejects_invalid_module_combinations(self):
        with self.assertRaisesRegex(ValueError, "only be enabled on map 1"):
            GameConfiguration(
                map_num=2,
                player_count=3,
                player_controls=(PlayerControl.HUMAN,) * 3,
                use_mission_cards=True,
            )

        with self.assertRaisesRegex(ValueError, "exactly 3"):
            GameConfiguration(
                player_controls=(PlayerControl.HUMAN,) * 3,
                use_emperors_favour=True,
                emperor_tile_mode="manual",
                emperor_tiles=EMPERORS_FAVOUR_TILES[:2],
            )

        with self.assertRaisesRegex(ValueError, "Too many ExchangeBonusMarker"):
            GameConfiguration(
                player_controls=(PlayerControl.HUMAN,) * 3,
                use_promo_markers=True,
                promo_marker_mode="manual",
                promo_markers=("ExchangeBonusMarker",) * 3
                + ("PlaceAdjacent",) * 3
                + ("SwapOffice",) * 2
                + ("Move3",)
                + ("UpgradeAbility",) * 2
                + ("3Actions",),
            )

    def test_manual_options_are_applied_to_game_initialization(self):
        controls = (
            PlayerControl.HUMAN,
            PlayerControl.EASY,
            PlayerControl.MAGNUS,
        )
        selected_tiles = EMPERORS_FAVOUR_TILES[:3]
        selected_promos = (
            "ExchangeBonusMarker",
            "Tribute4EstablishingTP",
            "BlockTradeRoute",
        )
        selected_supply = (
            selected_promos
            + ("PlaceAdjacent",) * 3
            + ("SwapOffice",) * 2
            + ("Move3",)
            + ("UpgradeAbility",) * 2
            + ("3Actions",)
        )
        configuration = GameConfiguration(
            map_num=1,
            player_count=3,
            player_controls=controls,
            use_mission_cards=True,
            use_emperors_favour=True,
            emperor_tile_mode="manual",
            emperor_tiles=selected_tiles,
            use_promo_markers=True,
            promo_marker_mode="manual",
            promo_markers=selected_supply,
            seed=124,
        )

        with mock.patch.object(GameConfiguration, "_load_ai_model", return_value=object()):
            game = configuration.create_game()

        self.assertIs(game.configuration, configuration)
        self.assertTrue(game.use_mission_cards)
        self.assertEqual(game.tile_pool, list(selected_tiles))
        self.assertEqual(
            tuple(player.control for player in game.players),
            controls,
        )
        self.assertIsNone(game.players[0].ai_top_k)
        self.assertEqual(game.players[1].ai_top_k, 6)
        self.assertEqual(game.players[2].ai_top_k, 1)
        marker_pool = game.selected_map.bonus_marker_pool
        self.assertEqual(len(marker_pool), 12)
        self.assertCountEqual(marker_pool, selected_supply)

    def test_seeded_random_optional_pools_are_reproducible_and_legal(self):
        configuration = GameConfiguration(
            map_num=3,
            player_count=5,
            player_controls=(PlayerControl.HUMAN,) * 5,
            use_emperors_favour=True,
            use_promo_markers=True,
            seed=124,
        )

        first = configuration.create_game()
        second = configuration.create_game()

        self.assertEqual(first.tile_pool, second.tile_pool)
        self.assertEqual(len(first.tile_pool), 5)
        self.assertEqual(len(set(first.tile_pool)), 5)
        self.assertEqual(
            first.selected_map.bonus_marker_pool,
            second.selected_map.bonus_marker_pool,
        )
        self.assertEqual(len(first.selected_map.bonus_marker_pool), 12)
        self.assertTrue(
            set(first.selected_map.bonus_marker_pool).intersection(Map.PROMO_BONUS_MARKERS)
        )

    def test_difficulty_selection_respects_configured_top_k(self):
        ranked = [(index, float(20 - index)) for index in range(20)]
        rng = random.Random(124)

        self.assertEqual(
            choose_ranked_ai_action(ranked, PlayerControl.MAGNUS, rng),
            0,
        )
        choices = {
            choose_ranked_ai_action(
                ranked,
                PlayerControl.HARD,
                rng,
                thresholds={
                    PlayerControl.EASY: 15,
                    PlayerControl.MEDIUM: 10,
                    PlayerControl.HARD: 3,
                    PlayerControl.MAGNUS: 1,
                },
            )
            for _ in range(30)
        }
        self.assertTrue(choices)
        self.assertTrue(choices.issubset({0, 1, 2}))

    def test_seeded_difficulty_draws_follow_rank_despite_large_score_gaps(self):
        ordinary = [(index, float(20 - index)) for index in range(20)]
        extreme = [(index, score * 1e250) for index, score in ordinary]
        for control, top_k in AI_DIFFICULTY_TOP_K.items():

            def draws(scores):
                rng = random.Random(124)
                return [choose_ranked_ai_action(scores, control, rng) for _ in range(200)]

            with self.subTest(control=control):
                expected = draws(ordinary)
                self.assertEqual(draws(extreme), expected)
                self.assertEqual(set(expected), set(range(top_k)))

    def test_ranked_ties_keep_input_order_and_use_shared_weights(self):
        ranked = [(9, 8.0), (2, 8.0), (7, 0.0)]
        rng = mock.Mock()
        rng.choices.return_value = [1]
        self.assertEqual(choose_ranked_ai_action(ranked, PlayerControl.HARD, rng), 2)
        rng.choices.assert_called_once_with((0, 1), weights=normalized_rank_weights(2), k=1)
        self.assertEqual(choose_ranked_ai_action(ranked, PlayerControl.MAGNUS, rng), 9)
        self.assertEqual(rng.choices.call_count, 1)

    def test_new_desktop_difficulties_match_training_shortlist_sizes(self):
        config = GameConfiguration()
        self.assertEqual(
            tuple(
                config.top_k_for(control)
                for control in (
                    PlayerControl.MAGNUS,
                    PlayerControl.HARD,
                    PlayerControl.MEDIUM,
                    PlayerControl.EASY,
                )
            ),
            (1, 2, 4, 6),
        )

    def test_saved_old_and_custom_sizes_are_not_replaced(self):
        controls = (
            PlayerControl.EASY,
            PlayerControl.MEDIUM,
            PlayerControl.HARD,
            PlayerControl.MAGNUS,
        )
        for sizes in ((15, 10, 5, 1), (9, 7, 3, 1)):
            config = GameConfiguration(difficulty_top_k=tuple(zip(controls, sizes, strict=True)))
            rng_state = random.Random(124).getstate()
            with self.subTest(sizes=sizes), tempfile.TemporaryDirectory() as directory:
                path = save_game(
                    config.create_game(),
                    Path(directory) / "older-game.hansa",
                    controller_rng_state=rng_state,
                )
                loaded = load_game(path, restore_ai_model=False)
                self.assertEqual(loaded.configuration.difficulty_top_k, config.difficulty_top_k)
                self.assertEqual(loaded._saved_controller_rng_state, rng_state)

    def test_groups_average_scores_then_choose_one_legal_member(self):
        ranked = [(10, 100.0), (11, -100.0), (12, 9.0), (13, 7.0), (14, 4.0)]
        groups = ((10, 11), (12, 13), (14,))
        rng = mock.Mock()
        rng.choices.return_value = [1]
        rng.randrange.return_value = 1
        self.assertEqual(
            choose_ranked_ai_action(ranked, PlayerControl.HARD, rng, groups=groups), 13
        )
        rng.choices.assert_called_once_with((1, 2), weights=normalized_rank_weights(2), k=1)
        rng.randrange.assert_called_once_with(2)
        self.assertEqual(
            choose_ranked_ai_action(ranked, PlayerControl.MAGNUS, rng, groups=groups), 10
        )
        self.assertEqual((rng.choices.call_count, rng.randrange.call_count), (1, 1))

    @mock.patch.object(GameConfiguration, "_load_ai_model", return_value=object())
    def test_desktop_ai_applies_a_legal_top_two_choice(self, _):
        game = GameConfiguration(
            map_num=2,
            player_count=4,
            player_controls=(PlayerControl.HARD,) + (PlayerControl.HUMAN,) * 3,
            seed=124,
        ).create_game()
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.rng = random.Random(124)
        legal = legal_action_mask(game).nonzero(as_tuple=True)[0].tolist()
        window._rank_legal_actions = mock.Mock(
            return_value=[(action, float(-rank)) for rank, action in enumerate(legal)]
        )
        chosen = window.choose_ai_action(legal)
        positions = {action: rank for rank, action in enumerate(legal)}
        groups = unmasked_action_groups(game, legal)
        self.assertEqual(len([index for group in groups for index in group]), len(legal))
        ranked = sorted(groups, key=lambda group: sum(positions[i] for i in group) / len(group))
        self.assertIn(chosen, ranked[0] + ranked[1])
        actor = game.current_player
        game.apply_ai_action(chosen)
        validate_game(game)
        self.assertEqual(actor.paid_actions_spent_this_turn, 1)

    def test_primary_launcher_import_does_not_initialize_pygame(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import pygame; assert not pygame.get_init(); "
                "import hansa_game; assert not pygame.get_init()",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_primary_launcher_creates_game_from_menu_configuration(self):
        configuration = mock.Mock()
        game = mock.Mock()
        configuration.create_game.return_value = game
        window = mock.Mock()

        with (
            mock.patch(
                "drawing.new_game_menu.run_new_game_menu",
                return_value=configuration,
            ),
            mock.patch("drawing.game_window.GameWindow", return_value=window),
            mock.patch("pygame.quit") as quit_pygame,
        ):
            self.assertEqual(hansa_game.main(), 0)

        configuration.create_game.assert_called_once_with()
        window.run.assert_called_once_with()
        quit_pygame.assert_called_once_with()

    def test_primary_launcher_runs_a_loaded_game_without_reinitializing_it(self):
        loaded_game = GameConfiguration(seed=124).create_game()
        window = mock.Mock()

        with (
            mock.patch(
                "drawing.new_game_menu.run_new_game_menu",
                return_value=loaded_game,
            ),
            mock.patch("drawing.game_window.GameWindow", return_value=window) as game_window,
            mock.patch("pygame.quit"),
        ):
            self.assertEqual(hansa_game.main(), 0)

        game_window.assert_called_once_with(loaded_game)
        window.run.assert_called_once_with()

    def test_scaled_display_fits_large_logical_canvas_inside_viewport(self):
        self.assertEqual(
            ScaledDisplay.fit_size((980, 900), (1280, 620)),
            (675, 620),
        )
        game_size = ScaledDisplay.fit_size((2600, 1370), (1840, 980))
        self.assertLessEqual(game_size[0], 1840)
        self.assertLessEqual(game_size[1], 980)

    def test_menu_requests_double_size_without_changing_logical_coordinates(self):
        requested = ScaledDisplay.fit_size((980 * 2, 940 * 2), (3840, 2160))

        self.assertEqual(requested, (1960, 1880))

    def test_presentation_canvas_scales_up_to_fill_enlarged_window(self):
        presentation = ScaledDisplay.fit_size(
            (980, 940),
            (1960, 1880),
            allow_upscale=True,
        )

        self.assertEqual(presentation, (1960, 1880))

    def test_tiny_display_never_requests_a_window_larger_than_desktop(self):
        available = ScaledDisplay.available_size((600, 400), (980, 940))
        requested = ScaledDisplay.fit_size((980 * 2, 940 * 2), available)

        self.assertLessEqual(requested[0], 600)
        self.assertLessEqual(requested[1], 400)

    def test_game_window_mouse_mapping_submits_only_legal_actions(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.action_rects = []
        legal_actions = legal_action_mask(game).nonzero(as_tuple=True)[0].tolist()
        target_action = next(action for action in legal_actions if action < 121)
        target_post_index = target_action
        posts = [post for route in game.selected_map.routes for post in route.posts]
        target_post = posts[target_post_index]

        self.assertEqual(
            window.action_for_click(
                target_post.pos,
                1,
                legal_actions,
            ),
            target_action,
        )
        self.assertIsNone(
            window.action_for_click(
                target_post.pos,
                2,
                legal_actions,
            )
        )
        self.assertIsNone(
            window.action_for_click(
                target_post.pos,
                1,
                [],
            )
        )

    def test_zero_stock_displaced_merchant_is_right_clickable_then_may_finish(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        actor, opponent = game.players[:2]
        route = next(
            candidate
            for candidate in game.selected_map.routes
            if {city.name for city in candidate.cities} == {"Malmo", "Visby"}
        )
        displaced_post = next(post for post in route.posts if post.required_shape is None)
        displaced_post.claim(opponent, "circle")
        opponent.general_stock_circles = 0
        opponent.general_stock_squares = 2
        posts = [post for candidate in game.selected_map.routes for post in candidate.posts]
        displaced_index = posts.index(displaced_post)
        game.apply_action(displaced_index)
        legal_actions = legal_action_mask(game).nonzero(as_tuple=True)[0].tolist()
        circle_action = next(
            action for action in legal_actions if MAX_POSTS <= action < MAX_POSTS * 2
        )
        target = posts[circle_action - MAX_POSTS]
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.action_rects = []

        self.assertEqual(
            window.action_for_click(target.pos, 3, legal_actions),
            circle_action,
        )
        self.assertIsNone(window.action_for_click(target.pos, 1, legal_actions))

        game.apply_action(circle_action)
        updated_actions = legal_action_mask(game).nonzero(as_tuple=True)[0].tolist()
        self.assertFalse(any(MAX_POSTS <= action < MAX_POSTS * 2 for action in updated_actions))
        square_action = next(action for action in updated_actions if action < MAX_POSTS)
        square_target = posts[square_action]
        self.assertEqual(
            window.action_for_click(square_target.pos, 1, updated_actions),
            square_action,
        )
        self.assertIsNone(window.action_for_click(square_target.pos, 3, updated_actions))
        self.assertIn(736, updated_actions)
        self.assertEqual(
            action_label(736, game),
            "Finish displacement (decline optional pieces)",
        )

    def test_game_window_city_click_maps_to_legal_route_outcome(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        player = game.current_player
        route = game.selected_map.routes[0]
        for post in route.posts:
            post.owner = player
            post.owner_piece_shape = "square"

        legal_actions = legal_action_mask(game).nonzero(as_tuple=True)[0].tolist()
        points_action = 256
        city = route.cities[0]
        center = (city.x_pos + city.width // 2, city.y_pos + city.height // 2)
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.action_rects = []

        self.assertIn(points_action, legal_actions)
        self.assertEqual(
            window.action_for_click(center, 3, legal_actions),
            points_action,
        )

    def test_city_click_chooses_a_route_that_can_claim_the_office(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        player = game.current_player
        city = next(city for city in game.selected_map.cities if city.name == "Emden")
        eligible, nearer = city.routes
        for route in (eligible, nearer):
            for post in route.posts:
                post.claim(player, "square")
        eligible.posts[0].claim(player, "circle")

        window = GameWindow.__new__(GameWindow)
        window.game = game
        point = (499, 238)  # Inside Emden, on the Osnabruck side.
        expected, unavailable = [
            DEFAULT_ACTION_CODEC.encode(
                RouteInteraction(
                    game.selected_map.routes.index(route), 1 + route.cities.index(city)
                )
            )
            for route in (eligible, nearer)
        ]
        nearer_points = DEFAULT_ACTION_CODEC.encode(
            RouteInteraction(game.selected_map.routes.index(nearer), 0)
        )

        actions = window.legal_actions()
        self.assertIn(expected, actions)
        self.assertNotIn(unavailable, actions)
        self.assertEqual(window.action_for_click(point, 3, actions), nearer_points)
        claim = window.action_for_click(point, 1, actions)
        self.assertEqual(claim, expected)
        game.apply_action(claim)
        self.assertIs(city.offices[0].controller, player)
        self.assertTrue(nearer.is_controlled_by(player))

    def test_city_click_beats_only_the_invisible_margin_of_a_nearby_post(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        routes = game.selected_map.routes
        controlled_route = routes[8]
        nearby_route = next(
            route
            for route in routes
            if {city.name for city in route.cities} == {"Minden", "Hannover"}
        )
        city = next(city for city in controlled_route.cities if city.name == "Minden")
        point = (903, 623)  # Inside Minden, just outside the drawn post.
        nearby_post = min(
            nearby_route.posts,
            key=lambda post: (post.pos[0] - point[0]) ** 2 + (post.pos[1] - point[1]) ** 2,
        )
        window = GameWindow.__new__(GameWindow)
        window.game = game
        self.assertFalse(post_covers_pixel(nearby_post, point))
        for button in (1, 3):
            with self.subTest(button=button):
                actions = window.legal_actions()
                action = window.action_for_click(nearby_post.pos, button, actions)
                self.assertIsNotNone(action)
                self.assertEqual(window.action_for_click(point, button, actions), action)

        for post in controlled_route.posts:
            post.claim(game.current_player, "square")
        office = DEFAULT_ACTION_CODEC.encode(
            RouteInteraction(8, ROUTE_OFFICE_SLOT_START + controlled_route.cities.index(city))
        )
        points = DEFAULT_ACTION_CODEC.encode(RouteInteraction(8, ROUTE_COMPLETE_SLOT))
        actions = window.legal_actions()
        for button, expected in ((1, office), (3, points)):
            with self.subTest(button=button):
                self.assertIn(expected, actions)
                self.assertEqual(window.action_for_click(point, button, actions), expected)
                self.assertNotEqual(
                    window.action_for_click(nearby_post.pos, button, actions), expected
                )

    def test_game_window_labels_and_maps_bonus_marker_replacement_route(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        route = game.selected_map.routes[0]
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.action_rects = []
        game.current_player.forfeit_remaining_actions()
        game.current_player.ending_turn = True
        game.replace_bonus_marker = 1

        self.assertEqual(
            action_label(256, game),
            f"Place marker: {route.cities[0].name}—{route.cities[1].name}",
        )
        game.current_player.actions_remaining = 1
        game.current_player.ending_turn = False
        game.replace_bonus_marker = 0
        self.assertEqual(action_label(592, game), "Use Swap Office")
        self.assertEqual(
            window.action_for_click(route.posts[0].pos, 1, [256]),
            256,
        )

    def test_left_click_on_each_waren_upgrade_box_selects_that_upgrade(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        city = next(city for city in game.selected_map.cities if city.name == "Waren")
        route = city.routes[0]
        for post in route.posts:
            post.owner = game.current_player
            post.owner_piece_shape = "square"
        route_index = game.selected_map.routes.index(route)
        base = 256 + 120 + route_index * 4
        legal_actions = legal_action_mask(game).nonzero(as_tuple=True)[0].tolist()
        choices = [action for action in range(base, base + 4) if action in legal_actions]
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.action_rects = []

        upgrade_boxes = [
            upgrade for upgrade in game.selected_map.upgrade_cities if upgrade.city_name == "Waren"
        ]
        self.assertEqual(len(choices), 2)
        city_index = route.cities.index(city)
        for upgrade in upgrade_boxes:
            with self.subTest(upgrade=upgrade.upgrade_type):
                center = (
                    upgrade.x_pos + upgrade.width // 2,
                    upgrade.y_pos + upgrade.height // 2,
                )
                expected = (
                    base + city_index * 2 + city.upgrade_city_type.index(upgrade.upgrade_type)
                )
                self.assertEqual(
                    window.action_for_click(center, 1, legal_actions),
                    expected,
                )
        city_center = (
            city.x_pos + city.width // 2,
            city.y_pos + city.height // 2,
        )
        self.assertIsNone(window.action_for_click(city_center, 2, legal_actions))

    def test_upgrade_box_cannot_select_additional_trading_post(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        player = game.current_player
        bank = next(u for u in game.selected_map.upgrade_cities if u.upgrade_type == "Bank")
        city = next(city for city in game.selected_map.cities if city.name == bank.city_name)
        route = city.routes[0]
        for post in route.posts:
            post.claim(player, "square")
        city.offices[0].controller = player
        player.bonus_markers.append(BonusMarker("PlaceAdjacent", owner=player))
        game.apply_structured_action(BonusMarkerInteraction(ADDITIONAL_TRADING_POST_SLOT))

        window = GameWindow.__new__(GameWindow)
        window.game = game
        office = DEFAULT_ACTION_CODEC.encode(
            RouteInteraction(
                game.selected_map.routes.index(route),
                ROUTE_OUTCOME_SLOT_START + route.cities.index(city) * 2,
            )
        )
        actions = window.legal_actions()
        self.assertIn(office, actions)
        window.choice_rects = {office: pygame.Rect(0, 0, 30, 30)}

        self.assertIsNone(window.action_for_click((bank.x_pos + 2, bank.y_pos + 2), 1, actions))
        self.assertTrue(window.needs_choice_button(office))
        self.assertEqual(window.action_for_click((15, 15), 1, actions), office)

    def test_every_legal_adjacent_route_is_reachable_from_upgrade_box(self):
        for map_num in (1, 2, 3):
            game = GameConfiguration(map_num=map_num, seed=124).create_game()
            for upgrade in game.selected_map.upgrade_cities:
                with self.subTest(map_num=map_num, upgrade=upgrade.upgrade_type):
                    city = next(
                        candidate
                        for candidate in game.selected_map.cities
                        if candidate.name == upgrade.city_name
                    )
                    for route in city.routes:
                        for post in route.posts:
                            post.owner = game.current_player
                            post.owner_piece_shape = "square"
                    legal_actions = legal_action_mask(game).nonzero(as_tuple=True)[0].tolist()
                    upgrade_index = city.upgrade_city_type.index(upgrade.upgrade_type)
                    expected = {
                        256
                        + 120
                        + game.selected_map.routes.index(route) * 4
                        + route.cities.index(city) * 2
                        + upgrade_index
                        for route in city.routes
                    }
                    expected.intersection_update(legal_actions)
                    window = GameWindow.__new__(GameWindow)
                    window.game = game
                    window.action_rects = []
                    center_x = int(upgrade.x_pos + upgrade.width / 2)
                    center_y = int(upgrade.y_pos + upgrade.height / 2)
                    positions = [
                        *(
                            (x, center_y)
                            for x in range(
                                int(upgrade.x_pos),
                                int(upgrade.x_pos + upgrade.width),
                            )
                        ),
                        *(
                            (center_x, y)
                            for y in range(
                                int(upgrade.y_pos),
                                int(upgrade.y_pos + upgrade.height),
                            )
                        ),
                    ]
                    reached = {
                        action
                        for position in positions
                        if (
                            action := window.action_for_click(
                                position,
                                1,
                                legal_actions,
                            )
                        )
                        is not None
                    }
                    self.assertTrue(expected)
                    self.assertTrue(expected.issubset(reached))

    def test_left_click_on_special_prestige_box_respects_privilege_on_all_maps(self):
        for map_num in (1, 2, 3):
            game = GameConfiguration(map_num=map_num, seed=124).create_game()
            player = game.current_player
            city = next(
                city
                for city in game.selected_map.cities
                if "SpecialPrestigePoints" in city.upgrade_city_type
            )
            route = city.routes[0]
            for index, post in enumerate(route.posts):
                shape = "circle" if index == 0 else "square"
                post.claim(player, shape)
                supply = f"personal_supply_{shape}s"
                setattr(player, supply, getattr(player, supply) - 1)
            validate_game(game)
            route_index = game.selected_map.routes.index(route)
            choices = [
                DEFAULT_ACTION_CODEC.encode(
                    RouteInteraction(route_index, ROUTE_OUTCOME_SLOT_START + index)
                )
                for index in range(4)
            ]
            window = GameWindow.__new__(GameWindow)
            window.game = game
            window.action_rects = []
            prestige = game.selected_map.specialprestigepoints
            positions = [
                (
                    prestige.x_pos + int((index + 0.5) * prestige.width / 4),
                    prestige.y_pos + prestige.height // 2,
                )
                for index in range(4)
            ]
            for unlocked in range(1, 5):
                with self.subTest(map_num=map_num, privilege=player.privilege):
                    legal_actions = legal_action_mask(game).nonzero(as_tuple=True)[0].tolist()
                    self.assertEqual(
                        [choice for choice in choices if choice in legal_actions],
                        choices[:unlocked],
                    )
                    self.assertEqual(
                        [
                            window.action_for_click(position, 1, legal_actions)
                            for position in positions
                        ],
                        choices[:unlocked] + [None] * (4 - unlocked),
                    )
                if unlocked < 4:
                    self.assertTrue(player.perform_upgrade("Privilege"))
                    validate_game(game)

    def test_additional_office_route_choices_have_contextual_labels(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        route = game.selected_map.routes[0]
        game.waiting_for_bm_place_adjacent = True
        base = 256 + 120

        self.assertEqual(
            action_label(base, game),
            f"Additional Trader office in {route.cities[0].name}",
        )
        self.assertEqual(
            action_label(base + 1, game),
            f"Additional Merchant office in {route.cities[0].name}",
        )


if __name__ == "__main__":
    unittest.main()
