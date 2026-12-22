import base64
import json
import random
import hashlib
import pickle
import tempfile
from pathlib import Path
import unittest
from unittest import mock

from ai.ai_model import HansaNN
from drawing.game_window import GameWindow
from drawing.new_game_menu import NewGameMenu
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import ACTION_SCHEMA_VERSION, BONUS_MARKER_SLOT_BY_TYPE, TILE_SLOT_BY_TYPE
from game.game_config import GameConfiguration, PlayerControl
from game.persistence import (
    SAVE_FORMAT_VERSION,
    SaveGameError,
    _metadata,
    _serialize_snapshot,
    default_save_directory,
    load_game,
    save_game,
)
from game.game_runner import create_headless_game
from game.invariants import GameInvariantError
from game.loaded_state_validation import _reference_route_layout, validate_loaded_game
from game.structured_actions import (
    BonusMarkerInteraction,
    IncomeInteraction,
    PlayerInteraction,
    PostInteraction,
    RouteInteraction,
    TileInteraction,
)
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker, Map, Office, Post


class UnsafeSavedObject:
    def __reduce__(self):
        return eval, ("40 + 2",)


class ExactGamePersistenceTests(unittest.TestCase):
    def configured_game(self):
        configuration = GameConfiguration(
            map_num=1,
            player_count=5,
            player_controls=(PlayerControl.HUMAN,) * 5,
            use_mission_cards=True,
            use_emperors_favour=True,
            seed=124,
        )
        return configuration.create_game()

    def test_default_save_directory_is_user_owned(self):
        with mock.patch.dict("os.environ", {"LOCALAPPDATA": "C:/UserData"}):
            directory = default_save_directory()

        self.assertNotEqual(directory, Path.cwd() / "saves")

    def test_exact_save_round_trip_preserves_state_and_legal_choices(self):
        game = self.configured_game()
        first_action = next(index for index, enabled in enumerate(game.ai_action_mask()) if enabled)
        game.apply_ai_action(first_action)
        before_rng = game.rng.getstate()
        before_actions = game.get_legal_actions()
        before_mask = game.ai_action_mask()

        with tempfile.TemporaryDirectory() as directory:
            filename = save_game(game, Path(directory) / "tricky-position")
            restored = load_game(filename)

        self.assertEqual(filename.suffix, ".hansa")
        self.assertEqual(restored.map_num, game.map_num)
        self.assertEqual(restored.turn_number, game.turn_number)
        self.assertEqual(restored.round_number, game.round_number)
        self.assertEqual(restored.current_player_index, game.current_player_index)
        self.assertEqual(restored.turn_phase, game.turn_phase)
        self.assertEqual(restored.rng.getstate(), before_rng)
        self.assertEqual(restored.get_legal_actions(), before_actions)
        self.assertEqual(restored.ai_action_mask(), before_mask)
        self.assertEqual(restored.configuration, game.configuration)
        self.assertTrue(all(player.control is PlayerControl.HUMAN for player in restored.players))
        self.assertTrue(all(not hasattr(player, "hansa_nn") for player in restored.players))

    def test_ai_game_restores_one_shared_external_model(self):
        configuration = GameConfiguration(
            player_controls=(
                PlayerControl.HUMAN,
                PlayerControl.EASY,
                PlayerControl.HARD,
            ),
            seed=124,
        )
        shared_model = HansaNN()
        with mock.patch.object(GameConfiguration, "_load_ai_model", return_value=shared_model):
            game = configuration.create_game()

        with tempfile.TemporaryDirectory() as directory:
            filename = save_game(game, Path(directory) / "shared-ai-position")
            restored_model = object()
            with mock.patch.object(
                GameConfiguration, "_load_ai_model", return_value=restored_model
            ) as load_model:
                restored = load_game(filename)

        load_model.assert_called_once_with()
        self.assertIs(restored.ai_model, restored_model)
        self.assertTrue(all(not hasattr(player, "hansa_nn") for player in restored.players))

    def test_load_migrates_legacy_bank_four_without_moving_pieces(self):
        game = self.configured_game()
        player = game.current_player
        player.perform_upgrade("bank")
        player.bank = 4
        before_stock = player.general_stock_squares
        before_supply = player.personal_supply_squares

        with tempfile.TemporaryDirectory() as directory:
            legacy_track = [3, 4, 7, 50]
            with (
                mock.patch("game.loaded_state_validation.BANK_MAX_VALUES", legacy_track),
                mock.patch("player_info.player_attributes.BANK_MAX_VALUES", legacy_track),
            ):
                legacy_path = save_game(game, Path(directory) / "legacy-bank")
            restored = load_game(legacy_path)
            modern_path = save_game(restored, Path(directory) / "current-bank")
            restored = load_game(modern_path)

        player = restored.current_player
        self.assertEqual(player.bank, 5)
        self.assertEqual([other.bank for other in restored.players if other is not player], [3] * 4)
        self.assertEqual(player.general_stock_squares, before_stock)
        self.assertEqual(player.personal_supply_squares, before_supply)
        restored.apply_action(576)
        self.assertEqual(player.general_stock_squares, before_stock - 5)
        self.assertEqual(player.personal_supply_squares, before_supply + 5)

    def test_load_backfills_printed_office_privileges_from_older_save(self):
        game = self.configured_game()
        office = game.selected_map.cities[0].offices[0]
        expected_privilege = office.printed_privilege
        office.controller = game.current_player
        office.owner_piece_shape = office.shape
        office.color = game.current_player.color
        if office.shape == "square":
            game.current_player.personal_supply_squares -= 1
        else:
            game.current_player.personal_supply_circles -= 1
        del office.printed_privilege

        with tempfile.TemporaryDirectory() as directory:
            filename = save_game(game, Path(directory) / "older-position")
            restored = load_game(filename)

        restored_office = restored.selected_map.cities[0].offices[0]
        self.assertEqual(restored_office.printed_privilege, expected_privilege)

    def test_load_backfills_appended_green_city_office_from_older_save(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        city = next(city for city in game.selected_map.cities if city.name == "Waren")
        appended = Office("square", "WHITE")
        appended.controller = game.current_player
        appended.owner_piece_shape = "square"
        appended.color = game.current_player.color
        city.add_office(appended)
        game.current_player.personal_supply_squares -= 1
        game.check_for_game_end()
        for office in city.offices:
            del office.printed_privilege

        with tempfile.TemporaryDirectory() as directory:
            filename = save_game(game, Path(directory) / "older-green-city")
            restored = load_game(filename)

        restored_city = next(city for city in restored.selected_map.cities if city.name == "Waren")
        self.assertEqual(len(restored_city.offices), 7)
        self.assertEqual(restored_city.offices[-1].printed_privilege, "WHITE")

    def test_save_metadata_identifies_format_schema_and_position(self):
        game = self.configured_game()
        with tempfile.TemporaryDirectory() as directory:
            filename = save_game(game, Path(directory) / "position.hansa")
            metadata = json.loads(filename.read_text(encoding="utf-8"))["metadata"]

        self.assertEqual(metadata["save_format_version"], SAVE_FORMAT_VERSION)
        self.assertEqual(metadata["action_schema_version"], ACTION_SCHEMA_VERSION)
        self.assertEqual(metadata["map_num"], 1)
        self.assertEqual(metadata["player_count"], 5)
        self.assertEqual(metadata["turn_phase"], game.turn_phase.value)

    def test_pending_displacement_round_trip_can_continue(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        opponent = game.players[1]
        route = game.selected_map.routes[0]
        route.posts[0].claim(opponent, "square")
        opponent.personal_supply_squares -= 1
        game.apply_action(0)
        self.assertTrue(game.waiting_for_displaced_player)

        with tempfile.TemporaryDirectory() as directory:
            filename = save_game(game, Path(directory) / "during-displacement.hansa")
            restored = load_game(filename)

        self.assertTrue(restored.waiting_for_displaced_player)
        self.assertEqual(
            restored.displaced_player.player.order,
            game.displaced_player.player.order,
        )
        self.assertEqual(
            restored.displaced_player.displaced_shape,
            game.displaced_player.displaced_shape,
        )
        self.assertEqual(
            restored.displaced_player.total_pieces_to_place,
            game.displaced_player.total_pieces_to_place,
        )
        self.assertEqual(restored.get_legal_actions(), game.get_legal_actions())
        self.assertEqual(restored.ai_action_mask(), game.ai_action_mask())

    def test_round_trip_preserves_controller_random_state(self):
        game = self.configured_game()
        controller_rng = random.Random(991)
        controller_rng.random()
        expected_state = controller_rng.getstate()

        with tempfile.TemporaryDirectory() as directory:
            filename = save_game(
                game,
                Path(directory) / "ai-turn.hansa",
                controller_rng_state=expected_state,
            )
            restored = load_game(filename)

        self.assertEqual(restored._saved_controller_rng_state, expected_state)

    def test_load_rejects_damaged_payload(self):
        game = self.configured_game()
        with tempfile.TemporaryDirectory() as directory:
            filename = save_game(game, Path(directory) / "position.hansa")
            document = json.loads(filename.read_text(encoding="utf-8"))
            payload = bytearray(base64.b64decode(document["payload"]))
            payload[-1] ^= 1
            document["payload"] = base64.b64encode(payload).decode("ascii")
            filename.write_text(json.dumps(document), encoding="utf-8")

            with self.assertRaisesRegex(SaveGameError, "damaged or has been modified"):
                load_game(filename)

    def test_load_rejects_incompatible_save_or_action_schema(self):
        game = self.configured_game()
        with tempfile.TemporaryDirectory() as directory:
            filename = save_game(game, Path(directory) / "position.hansa")
            original = json.loads(filename.read_text(encoding="utf-8"))

            wrong_format = {**original, "metadata": dict(original["metadata"])}
            wrong_format["metadata"]["save_format_version"] = SAVE_FORMAT_VERSION + 1
            filename.write_text(json.dumps(wrong_format), encoding="utf-8")
            with self.assertRaisesRegex(SaveGameError, "incompatible save format"):
                load_game(filename)

            wrong_schema = {**original, "metadata": dict(original["metadata"])}
            wrong_schema["metadata"]["action_schema_version"] = ACTION_SCHEMA_VERSION + 1
            filename.write_text(json.dumps(wrong_schema), encoding="utf-8")
            with self.assertRaisesRegex(SaveGameError, "incompatible action schema"):
                load_game(filename)

    def test_load_rejects_executable_pickle_content(self):
        game = self.configured_game()
        with tempfile.TemporaryDirectory() as directory:
            filename = save_game(game, Path(directory) / "position.hansa")
            document = json.loads(filename.read_text(encoding="utf-8"))
            payload = pickle.dumps(UnsafeSavedObject())
            document["payload"] = base64.b64encode(payload).decode("ascii")
            document["metadata"]["payload_sha256"] = hashlib.sha256(payload).hexdigest()
            filename.write_text(json.dumps(document), encoding="utf-8")

            with self.assertRaisesRegex(SaveGameError, "forbidden type"):
                load_game(filename)

    def test_load_rejects_non_object_metadata_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "bad.hansa"
            filename.write_text(
                json.dumps({"metadata": [], "payload": "ignored"}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(SaveGameError, "metadata must be a JSON object"):
                load_game(filename)

    def test_menu_loads_selected_saved_game(self):
        loaded_game = self.configured_game()
        menu = object.__new__(NewGameMenu)
        menu.error = ""
        menu.result = None
        menu.running = True

        with (
            mock.patch("drawing.new_game_menu.choose_load_file", return_value=Path("save.hansa")),
            mock.patch("drawing.new_game_menu.load_game", return_value=loaded_game),
        ):
            menu._load_saved_game()

        self.assertIs(menu.result, loaded_game)
        self.assertFalse(menu.running)

    def test_menu_reports_file_picker_failure(self):
        menu = object.__new__(NewGameMenu)
        menu.error = ""
        menu.result = None
        menu.running = True

        with mock.patch(
            "drawing.new_game_menu.choose_load_file",
            side_effect=RuntimeError("file picker unavailable"),
        ):
            menu._load_saved_game()

        self.assertEqual(menu.error, "file picker unavailable")
        self.assertTrue(menu.running)

    def test_save_picker_never_redirects_to_an_unconfirmed_file(self):
        game = self.configured_game()
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.rng = random.Random(124)
        window.save_status = ""
        window._htn_actions = None

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "example.hansa"
            existing.write_bytes(b"existing save, do not overwrite")

            for rejected in (root / "example.txt", root / "example"):
                with (
                    self.subTest(path=rejected.name),
                    mock.patch("drawing.game_window.choose_save_file", return_value=rejected),
                ):
                    window.save_current_game()
                    self.assertEqual(existing.read_bytes(), b"existing save, do not overwrite")
                    self.assertFalse(rejected.exists())
                    self.assertEqual(window.save_status, "Use a .hansa filename")

            with mock.patch("drawing.game_window.choose_save_file", return_value=None):
                window.save_current_game()
            self.assertEqual(existing.read_bytes(), b"existing save, do not overwrite")
            self.assertEqual(window.save_status, "Use a .hansa filename")

            # The picker has selected this exact path, including its extension.
            with mock.patch("drawing.game_window.choose_save_file", return_value=existing):
                window.save_current_game()
            self.assertEqual(window.save_status, "Saved: example.hansa")
            restored = load_game(existing)
            self.assertEqual(restored.seed, game.seed)
            self.assertEqual(restored._saved_controller_rng_state, window.rng.getstate())

    def test_game_window_reports_file_picker_failure(self):
        window = GameWindow.__new__(GameWindow)
        window.game = self.configured_game()
        window.rng = random.Random(124)
        window.save_status = ""

        with mock.patch(
            "drawing.game_window.choose_save_file",
            side_effect=RuntimeError("file picker unavailable"),
        ):
            window.save_current_game()

        self.assertEqual(window.save_status, "Save failed: file picker unavailable")

    def test_saved_state_validation_checks_east_west_awards(self):
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                game = create_headless_game(map_num, player_count, seed=124)
                for count in range(4):
                    with self.subTest(map_num=map_num, player_count=player_count, count=count):
                        game.east_west_completed_count = count
                        game.players_who_completed_east_west = set(game.players[:count])
                        self.assertTrue(validate_loaded_game(game))

        game = self.configured_game()
        foreign = self.configured_game().players[0]
        cases = (
            (True, {game.players[0]}, "invalid East-West award count"),
            (-1, set(), "invalid East-West award count"),
            (4, set(game.players[:4]), "invalid East-West award count"),
            (0, [], "East-West awardees must be a set"),
            (1, {foreign}, "East-West awardee is not a player in this game"),
            (1, set(), "East-West award count and players disagree"),
        )
        for count, awardees, error in cases:
            with self.subTest(count=count, error=error):
                game.east_west_completed_count = count
                game.players_who_completed_east_west = awardees
                with self.assertRaisesRegex(GameInvariantError, error):
                    validate_loaded_game(game)

    def test_saved_state_validation_rejects_duplicate_player_identity(self):
        game = self.configured_game()
        game.players[1].color = game.players[0].color

        with self.assertRaisesRegex(GameInvariantError, "player colors repeat"):
            validate_loaded_game(game)

    def test_saved_state_validation_rejects_ability_index_mismatch(self):
        game = self.configured_game()
        game.players[0].keys = 4

        with self.assertRaisesRegex(GameInvariantError, "Keys value/index disagree"):
            validate_loaded_game(game)

    def test_saved_state_validation_rejects_disabled_optional_content(self):
        game = GameConfiguration(map_num=1, seed=124).create_game()
        game.players[0].mission_card = ["Arnheim", "Stendal", "Minden"]

        with self.assertRaisesRegex(GameInvariantError, "Mission Card exists while disabled"):
            validate_loaded_game(game)

    def test_saved_state_validation_rejects_bonus_marker_count_changes(self):
        game = self.configured_game()
        game.selected_map.bonus_marker_pool.pop()

        with self.assertRaisesRegex(GameInvariantError, "must contain 15 markers"):
            validate_loaded_game(game)

    def test_saved_state_validation_rejects_wrong_selected_map(self):
        game = self.configured_game()
        game.map_num = 2

        with self.assertRaisesRegex(GameInvariantError, "selected map does not match"):
            validate_loaded_game(game)

    def test_saved_state_validation_rejects_excess_actions(self):
        game = self.configured_game()
        game.current_player.actions_remaining = 99

        with self.assertRaisesRegex(GameInvariantError, "too many remaining actions"):
            validate_loaded_game(game)

    def test_saved_state_validation_rejects_stale_pending_choice(self):
        game = self.configured_game()
        game.exchange_target_player = game.players[1]

        with self.assertRaisesRegex(GameInvariantError, "stale Exchange Bonus Marker target"):
            validate_loaded_game(game)

    def test_pending_exchange_marker_is_a_valid_saved_workflow(self):
        supply = [
            marker
            for marker, count in Map.STANDARD_BONUS_MARKER_SUPPLY.items()
            for _ in range(count)
        ]
        supply[-1] = "ExchangeBonusMarker"
        game = GameConfiguration(
            map_num=1,
            use_promo_markers=True,
            promo_marker_mode="manual",
            promo_markers=tuple(supply),
            seed=124,
        ).create_game()
        game.selected_map.bonus_marker_pool.remove("ExchangeBonusMarker")
        game.pending_exchange_marker = BonusMarker("ExchangeBonusMarker", game.current_player)
        game.waiting_for_bm_exchange_bm = True

        self.assertTrue(validate_loaded_game(game))

    def test_saved_state_validation_rejects_unfinished_mandatory_game_end(self):
        game = self.configured_game()
        game.current_player.score = 20

        with self.assertRaisesRegex(GameInvariantError, "passed a mandatory ending condition"):
            validate_loaded_game(game)

    def test_saved_state_validation_rejects_final_scoring_in_active_game(self):
        game = self.configured_game()
        game.current_player.final_score = 1
        game.current_player.final_score_breakdown = {"Initial Points": 1}

        with self.assertRaisesRegex(GameInvariantError, "active game contains final scoring"):
            validate_loaded_game(game)

    def test_can_save_after_terminal_route_claim_with_replacement_draw(self):
        game = create_headless_game(1, 3, seed=124)
        actor, opponent = game.players[:2]
        route = next(
            route
            for route in game.selected_map.routes
            if route.bonus_marker
            and len(route.posts) <= actor.personal_supply_squares
            and route.cities[0].offices[0].shape == "square"
        )
        for post in route.posts:
            post.claim(actor, "square")
            actor.personal_supply_squares -= 1
        route.cities[0].offices[0].controller = opponent
        opponent.personal_supply_squares -= 1
        opponent.score = 19

        interaction = RouteInteraction(game.selected_map.routes.index(route), 0)
        game.apply_action(DEFAULT_ACTION_CODEC.encode(interaction))

        self.assertTrue(game.game_end)
        self.assertEqual(opponent.score, 20)
        self.assertEqual(len(game.pending_bonus_markers), 1)
        with tempfile.TemporaryDirectory() as directory:
            restored = load_game(save_game(game, Path(directory) / "finished.hansa"))
        self.assertTrue(restored.game_end)
        self.assertEqual(restored.pending_bonus_markers, game.pending_bonus_markers)
        self.assertEqual(restored.replace_bonus_marker, game.replace_bonus_marker)

    def test_saved_state_validation_rejects_extraneous_city_route_link(self):
        game = self.configured_game()
        route = game.selected_map.routes[0]
        city = next(city for city in game.selected_map.cities if city not in route.cities)
        city.routes.append(route)

        with self.assertRaisesRegex(GameInvariantError, "city/route links disagree"):
            validate_loaded_game(game)

    def test_finished_save_validates_final_score_and_breakdown(self):
        game = self.configured_game()
        game.current_player.score = 20
        game.check_for_game_end()
        self.assertTrue(validate_loaded_game(game))

        player = game.current_player
        player.final_score_breakdown.pop("Britannia Region Points")
        self.assertTrue(validate_loaded_game(game))
        player.final_score += 1
        with self.assertRaisesRegex(GameInvariantError, "final score"):
            validate_loaded_game(game)

        player.final_score -= 1
        player.final_score_breakdown["Largest Network Points"] += 1
        player.final_score_breakdown["Initial Points"] -= 1
        with self.assertRaisesRegex(GameInvariantError, "final scoring breakdown"):
            validate_loaded_game(game)

    def test_saved_state_validation_rejects_missing_board_route(self):
        game = self.configured_game()
        routes = game.selected_map.routes
        route = next(route for route in reversed(routes) if not route.bonus_marker)
        routes.remove(route)
        for city in route.cities:
            city.routes.remove(route)

        with self.assertRaisesRegex(GameInvariantError, "route layout"):
            validate_loaded_game(game)

    def test_saved_layout_cache_keeps_generated_boards_and_rng_independent(self):
        _reference_route_layout.cache_clear()
        self.addCleanup(_reference_route_layout.cache_clear)
        for map_num in (1, 2, 3):
            for players in (3, 4, 5):
                with self.subTest(map=map_num, players=players):
                    first = create_headless_game(map_num, players, seed=12)
                    second = create_headless_game(map_num, players, seed=34)
                    rng_before = (first.rng.getstate(), first.selected_map.rng.getstate())
                    global_rng = random.getstate()
                    self.assertTrue(validate_loaded_game(first))
                    self.assertTrue(validate_loaded_game(second))
                    self.assertEqual(
                        (first.rng.getstate(), first.selected_map.rng.getstate()), rng_before
                    )
                    self.assertEqual(random.getstate(), global_rng)

                    routes = first.selected_map.routes
                    routes[0], routes[1] = routes[1], routes[0]
                    with self.assertRaisesRegex(GameInvariantError, "route layout"):
                        validate_loaded_game(first)
                    routes[0], routes[1] = routes[1], routes[0]
                    post = routes[0].posts[0]
                    post.required_shape = "circle" if post.required_shape != "circle" else "square"
                    with self.assertRaisesRegex(GameInvariantError, "route layout"):
                        validate_loaded_game(first)
                    self.assertTrue(validate_loaded_game(second))

        cache_info = _reference_route_layout.cache_info()
        self.assertEqual(cache_info.misses, 9)
        self.assertLessEqual(cache_info.currsize, 9)

    def test_saved_state_validation_rejects_incorrect_completed_city_count(self):
        game = self.configured_game()
        game.current_full_cities_count = 1

        with self.assertRaisesRegex(GameInvariantError, "completed-city count"):
            validate_loaded_game(game)

    def test_save_rejects_structurally_invalid_engine_state(self):
        game = self.configured_game()
        game.players[1].color = game.players[0].color
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "invalid.hansa"
            with self.assertRaisesRegex(SaveGameError, "player colors repeat"):
                save_game(game, filename)

    def test_save_wraps_validation_errors_for_the_gui(self):
        game = self.configured_game()
        game.players[1].color = game.players[0].color

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(SaveGameError, "Cannot save invalid game state"):
                save_game(game, Path(directory) / "invalid.hansa")

    def test_saved_state_validation_tracks_only_current_turn_action_grants(self):
        game = self.configured_game()
        player = game.current_player
        player.grant_actions(3)
        self.assertTrue(validate_loaded_game(game))

        player.actions_granted_this_turn = 0
        with self.assertRaisesRegex(GameInvariantError, "too many remaining actions"):
            validate_loaded_game(game)

    def test_action_grant_tracking_clears_when_turn_advances(self):
        game = self.configured_game()
        player = game.current_player
        player.grant_actions(3)
        while player.actions_remaining:
            player.spend_action()

        game.advance_turn()

        self.assertEqual(player.actions_granted_this_turn, 0)
        self.assertTrue(validate_loaded_game(game))

    def test_saved_state_validation_rejects_missing_mandatory_displaced_piece(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        opponent = game.players[1]
        route = game.selected_map.routes[0]
        route.posts[0].claim(opponent, "square")
        opponent.personal_supply_squares -= 1
        game.apply_action(0)
        game.displaced_player.total_pieces_to_place = 0

        with self.assertRaisesRegex(GameInvariantError, "impossible remaining-piece count"):
            validate_loaded_game(game)

    def test_saved_state_validation_rejects_foreign_displacement_target(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        opponent = game.players[1]
        route = game.selected_map.routes[0]
        route.posts[0].claim(opponent, "square")
        opponent.personal_supply_squares -= 1
        game.apply_action(0)
        self.assertTrue(validate_loaded_game(game))
        game.all_empty_posts.append(Post((0, 0)))

        with self.assertRaisesRegex(GameInvariantError, "displacement references an unknown post"):
            validate_loaded_game(game)

    def test_saved_state_validation_rejects_excess_displacement_pieces(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        opponent = game.players[1]
        route = game.selected_map.routes[0]
        route.posts[0].claim(opponent, "square")
        opponent.personal_supply_squares -= 1
        game.apply_action(0)
        game.displaced_player.total_pieces_to_place = 99

        with self.assertRaisesRegex(GameInvariantError, "impossible remaining-piece count"):
            validate_loaded_game(game)

    def test_displaced_piece_progress_reduces_maximum_remaining_count(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        opponent = game.players[1]
        route = game.selected_map.routes[0]
        route.posts[0].claim(opponent, "square")
        opponent.personal_supply_squares -= 1
        game.apply_action(0)
        target = next(
            post
            for candidate_route in game.selected_map.routes
            for post in candidate_route.posts
            if post.owner is None and post.required_shape in (None, "square")
        )
        target.claim(opponent, "square")
        game.displaced_player.played_displaced_shape = True

        with self.assertRaisesRegex(GameInvariantError, "impossible remaining-piece count"):
            validate_loaded_game(game)


class PendingWorkflowPersistenceTests(unittest.TestCase):
    @staticmethod
    def load_snapshot(game):
        # Bypass save-side validation so malformed payloads reach the loader.
        payload = _serialize_snapshot(game, None)
        document = {
            "metadata": _metadata(game, hashlib.sha256(payload).hexdigest()),
            "payload": base64.b64encode(payload).decode("ascii"),
        }
        with mock.patch.object(Path, "read_text", return_value=json.dumps(document)):
            return load_game("pending.hansa", restore_ai_model=False)

    def check_workflow(self, game, phase, diagnostic, **invalid_fields):
        restored = self.load_snapshot(game)
        self.assertIs(restored.turn_phase, phase)
        self.assertEqual(restored.active_player, game.active_player)
        self.assertEqual(restored.get_legal_actions(), game.get_legal_actions())
        with mock.patch.multiple(game, **invalid_fields):
            with self.assertRaisesRegex(SaveGameError, diagnostic):
                self.load_snapshot(game)
        restored.apply_structured_action(restored.get_legal_actions()[0])
        self.assertTrue(validate_loaded_game(restored))
        return restored

    def test_pending_workflow_recipients_and_payment_survive_load(self):
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                with self.subTest(map_num=map_num, player_count=player_count):
                    self.check_pending_workflows(map_num, player_count)

    def check_pending_workflows(self, map_num, player_count):
        def new_game():
            return GameConfiguration(
                map_num=map_num,
                player_count=player_count,
                player_controls=(PlayerControl.HUMAN,) * player_count,
                seed=124,
                use_emperors_favour=True,
            ).create_game()

        game = new_game()
        opponent = game.players[1]
        post = next(
            route.posts[0]
            for route in game.selected_map.routes
            if route.region is None and route.posts[0].required_shape is None
        )
        post.claim(opponent, "square")
        opponent.personal_supply_squares -= 1
        game.apply_structured_action(
            next(
                action
                for action in game.get_legal_actions()
                if isinstance(action, PostInteraction)
                and game.post_context(action.post_slot)[1] is post
            )
        )
        game = self.check_workflow(
            game, TurnPhase.DISPLACEMENT, "does not match the displaced player", active_player=2
        )
        self.check_workflow(
            game, TurnPhase.DISPLACEMENT, "does not match the displaced player", active_player=2
        )

        game = new_game()
        tile = "+1IncomeIfOthersIncome"
        if tile not in game.tile_pool:
            game.tile_pool[0] = tile
        game.tile_pool.remove(tile)
        receiver = game.players[1]
        receiver.tiles.append(tile)
        game.OneIncomeIfOthersIncomeOwner = receiver
        game.apply_structured_action(
            next(
                action
                for action in game.get_legal_actions()
                if isinstance(action, IncomeInteraction)
            )
        )
        self.check_workflow(
            game,
            TurnPhase.INCOME_FAVOUR_RESPONSE,
            "Favour income has the wrong recipient",
            pending_income_favour_owner=game.players[2],
            active_player=2,
        )
        self.check_workflow(
            game, TurnPhase.INCOME_FAVOUR_RESPONSE, "does not match the Emperor", active_player=2
        )

        game = new_game()
        for route in game.selected_map.routes:
            if route.bonus_marker:
                route.bonus_marker.owner = game.current_player
                game.current_player.bonus_markers.append(route.bonus_marker)
                route.bonus_marker = None
        game.apply_structured_action(TileInteraction(TILE_SLOT_BY_TYPE[game.tile_pool[0]]))
        game.apply_structured_action(game.get_legal_actions()[0])
        self.check_workflow(
            game,
            TurnPhase.BUY_TILE_PAYMENT,
            "references an unavailable bonus marker",
            first_bm_to_spend_on_tile=BonusMarker(
                game.first_bm_to_spend_on_tile.type, owner=game.current_player
            ),
        )

        game = new_game()
        claimant, recipient = game.players[:2]
        route = next(
            route
            for route in game.selected_map.routes
            if route.region is None
            and not route.permanent_bonus_marker
            and len(route.posts) <= claimant.personal_supply_squares
            and all(post.required_shape is None for post in route.posts)
            and any(
                city.get_next_open_office_shape() == "square"
                and claimant.player_can_claim_office(city.get_next_open_office_color())
                for city in route.cities
            )
        )
        for post in route.posts:
            post.claim(claimant, "square")
            claimant.personal_supply_squares -= 1
        recipient.personal_supply_squares -= 1
        route.establish_tribute_on_route(recipient)
        slot = game.selected_map.routes.index(route)
        game.apply_structured_action(
            next(
                action
                for action in game.get_legal_actions()
                if isinstance(action, RouteInteraction)
                and action.route_slot == slot
                and action.interaction_slot in (1, 2)
            )
        )
        self.check_workflow(
            game,
            TurnPhase.TRIBUTE_INCOME_RESPONSE,
            "does not match the pending Tribute",
            active_player=2,
        )

    def test_selected_exchange_target_must_have_an_opponents_used_marker(self):
        supply = [
            marker
            for marker, count in Map.STANDARD_BONUS_MARKER_SUPPLY.items()
            for _ in range(count)
        ]
        supply[-1] = "ExchangeBonusMarker"
        game = GameConfiguration(
            map_num=1,
            use_promo_markers=True,
            promo_marker_mode="manual",
            promo_markers=tuple(supply),
            seed=124,
        ).create_game()
        actor, recipient, _ = game.players
        for marker_type, owner, destination in (
            ("ExchangeBonusMarker", actor, actor.bonus_markers),
            ("3Actions", actor, actor.used_bonus_markers),
            ("4Actions", recipient, recipient.used_bonus_markers),
        ):
            game.selected_map.bonus_marker_pool.remove(marker_type)
            destination.append(BonusMarker(marker_type, owner))
        game.apply_structured_action(
            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["ExchangeBonusMarker"])
        )
        game = self.load_snapshot(game)
        game.apply_structured_action(PlayerInteraction(1))
        restored = self.load_snapshot(game)
        self.assertIs(restored.exchange_target_player, restored.players[1])
        restored.apply_structured_action(restored.get_legal_actions()[0])
        self.assertFalse(restored.waiting_for_bm_exchange_bm)
        self.assertIn(
            "4Actions",
            [marker.type for marker in restored.current_player.bonus_markers],
        )

        for target in (game.current_player, game.players[2]):
            with self.subTest(seat=target.order):
                with mock.patch.object(game, "exchange_target_player", target):
                    with self.assertRaisesRegex(
                        SaveGameError, "target has no eligible used marker"
                    ):
                        self.load_snapshot(game)

    def test_pending_tribute_round_trip_preserves_route_piece_choice_priority(self):
        game = GameConfiguration(map_num=2, player_count=3, seed=124).create_game()
        claimant, opponent = game.players[:2]
        route = game.selected_map.routes[4]  # Malmö–Danzig: Place 2 from Route
        city = route.cities[1]
        for actor, marker_route in zip((opponent, claimant, claimant), city.routes[:3]):
            actor.personal_supply_squares -= 1
            marker_route.establish_tribute_on_route(actor)
        for post in route.posts:
            shape = post.required_shape or "square"
            post.claim(claimant, shape)
            if shape == "square":
                claimant.personal_supply_squares -= 1
            else:
                claimant.personal_supply_circles -= 1
        game.apply_structured_action(RouteInteraction(4, 2))
        self.assertEqual(game.pending_tribute_income_owners, [opponent, claimant, claimant])
        self.assertTrue(game.route_pieces_before_tribute)
        self.assertEqual(game.active_player, 0)
        self.assertIs(game.turn_phase, TurnPhase.PERMANENT_ROUTE_PIECE_SELECTION)
        restored = self.load_snapshot(game)
        restored.apply_structured_action(IncomeInteraction(1))
        self.assertIs(restored.turn_phase, TurnPhase.TRIBUTE_INCOME_RESPONSE)
        self.assertEqual(restored.active_player, 1)
        restored = self.load_snapshot(restored)
        restored.apply_structured_action(IncomeInteraction(0))
        self.assertEqual(restored.active_player, 0)
        self.assertEqual(
            restored.pending_tribute_income_owners,
            [restored.current_player, restored.current_player],
        )
        self.load_snapshot(restored)


if __name__ == "__main__":
    unittest.main()
