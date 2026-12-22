import copy
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from game.action_validation import state_fingerprint, validate_action_state
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.persistence import load_game
from game.structured_actions import RouteInteraction
from map_data.constants import (
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    PRIVILEGE_COLORS,
)
from map_data.map_attributes import BonusMarker
from training.balanced_state_generator import (
    BalancedGenerationRequest,
    BonusMarkerSetup,
    EndingCondition,
    StartingPosition,
    generate_balanced_state,
    starting_scores_have_valid_sources,
)
from training.curriculum import ACTIVE_EVALUATION_SETS
from training.targeted_state_generator import (
    EndGameScenario,
    GenerationRequest,
    _assign_some_emperor_tiles,
    generate_state,
    save_generated_state,
)
from tools.generate_training_states import (
    EVALUATION_SPECS,
    EVALUATION_SUITE_VERSION,
    fresh_evaluation_game,
    parse_args,
)


class TargetedStateGeneratorTests(unittest.TestCase):
    def test_final_development_uses_one_shared_range_and_offices_are_legal(self):
        generated = generate_state(
            GenerationRequest(
                seed=97531,
                scenario=EndGameScenario.NEAR_BONUS_MARKERS,
                map_num=2,
                player_count=5,
            )
        )
        game = generated.game

        self.assertIn(generated.development_range, ((7, 9), (9, 11), (11, 13)))
        minimum, maximum = generated.development_range
        for player in game.players:
            upgrades = (
                player.keys_index
                + PRIVILEGE_COLORS.index(player.privilege)
                + BOOK_OF_KNOWLEDGE_MAX_VALUES.index(player.book)
                + player.actions_index
                + BANK_MAX_VALUES.index(player.bank)
            )
            offices = sum(
                office.controller is player
                for city in game.selected_map.cities
                for office in city.offices
            )
            self.assertGreaterEqual(upgrades + offices, minimum)
            self.assertLessEqual(upgrades + offices, maximum)

        for city in game.selected_map.cities:
            found_open = False
            for office in city.offices:
                if office.controller is None:
                    found_open = True
                    continue
                self.assertFalse(found_open)
                self.assertGreaterEqual(
                    PRIVILEGE_COLORS.index(office.controller.privilege),
                    PRIVILEGE_COLORS.index(office.printed_privilege or "WHITE"),
                )

    def test_evaluation_suite_covers_maps_players_endings_and_optional_rules(self):
        standard = [spec for spec in EVALUATION_SPECS if spec.evaluation_set == "mid_late_end"]
        fresh = [spec for spec in EVALUATION_SPECS if spec.evaluation_set == "fresh"]
        self.assertEqual(len(EVALUATION_SPECS), 54)
        self.assertEqual(len(standard), 27)
        self.assertEqual(len(fresh), 27)
        configurations = Counter((spec.map_num, spec.player_count) for spec in standard)
        self.assertEqual(set(configurations.values()), {3})
        self.assertEqual(Counter(spec.map_num for spec in standard), {1: 9, 2: 9, 3: 9})
        self.assertEqual(Counter(spec.player_count for spec in standard), {3: 9, 4: 9, 5: 9})
        self.assertTrue(any(spec.mission_cards for spec in standard))
        self.assertTrue(any(spec.emperors_favour for spec in standard))
        self.assertTrue(any(spec.promo_markers for spec in standard))
        self.assertEqual(
            Counter(spec.ending_condition for spec in standard),
            {ending: 9 for ending in EndingCondition},
        )
        self.assertEqual(sum(spec.east_west for spec in standard), 9)
        self.assertTrue(any(spec.east_west and spec.regional_focus for spec in standard))
        immediate = [spec for spec in standard if spec.immediate_finish]
        harder = [spec for spec in standard if not spec.immediate_finish]
        self.assertEqual(len(immediate), 3)
        self.assertEqual({spec.ending_condition for spec in immediate}, set(EndingCondition))
        self.assertTrue(all(spec.score_range == (15, 16) for spec in harder))
        self.assertTrue(all(spec.bonus_markers_remaining == 2 for spec in harder))
        self.assertTrue(all(spec.completed_cities_below_limit == 2 for spec in harder))
        self.assertTrue(all(spec.prepared_routes_one_short for spec in harder))
        self.assertTrue(
            all(not spec.mission_cards or spec.map_num == 1 for spec in EVALUATION_SPECS)
        )
        self.assertTrue(all(spec.round_range == (8, 20) for spec in standard))
        self.assertEqual(
            Counter((spec.map_num, spec.player_count) for spec in fresh),
            {(map_num, players): 3 for map_num in (1, 2, 3) for players in (3, 4, 5)},
        )
        self.assertEqual(
            Counter(spec.bonus_marker_setup for spec in fresh),
            {
                BonusMarkerSetup.DEFAULT: 9,
                BonusMarkerSetup.ALL_PROMOS: 9,
                BonusMarkerSetup.MIXED: 9,
            },
        )
        self.assertEqual(sum(spec.mission_cards for spec in fresh if spec.map_num == 1), 4)
        self.assertTrue(any(spec.emperors_favour for spec in fresh))
        self.assertTrue(any(not spec.emperors_favour for spec in fresh))
        self.assertTrue(all(spec.ending_condition is None for spec in fresh))
        self.assertEqual(ACTIVE_EVALUATION_SETS, {"mid_late_end", "fresh"})
        manifest = json.loads(
            Path("training_data/generated/evaluation/manifest.json").read_text(encoding="utf-8")
        )
        self.assertTrue(
            all(
                "\\" not in entry[field]
                for entry in manifest
                for field in ("save_file", "metadata_file")
            )
        )
        self.assertEqual({entry["suite_version"] for entry in manifest}, {EVALUATION_SUITE_VERSION})
        self.assertEqual(
            Counter(entry["evaluation_set"] for entry in manifest),
            {"mid_late_end": 27, "fresh": 27},
        )
        self.assertEqual(
            [entry["seed"] for entry in manifest],
            list(range(1_000_000_000, 1_000_000_027)) + list(range(1_000_000_054, 1_000_000_081)),
        )
        self.assertTrue(
            all(
                entry["save_file"].startswith("fresh_game/")
                for entry in manifest
                if entry["evaluation_set"] == "fresh"
            )
        )
        self.assertTrue(parse_args(["--eval"]).eval)
        self.assertTrue(parse_args(["--fresh-eval"]).fresh_eval)

    def test_fresh_evaluation_generation_is_deterministic_and_untouched(self):
        specs = [spec for spec in EVALUATION_SPECS if spec.evaluation_set == "fresh"]
        self.assertEqual(len(specs), 27)
        for index, spec in enumerate(specs):
            first = fresh_evaluation_game(spec, 8000 + index)
            second = fresh_evaluation_game(spec, 8000 + index)
            self.assertEqual(state_fingerprint(first), state_fingerprint(second))
            self._assert_fresh_evaluation_game(first)

    def test_committed_fresh_evaluation_states_are_valid_and_untouched(self):
        evaluation_directory = Path("training_data/generated/evaluation")
        manifest = json.loads((evaluation_directory / "manifest.json").read_text(encoding="utf-8"))
        fresh_entries = [entry for entry in manifest if entry["evaluation_set"] == "fresh"]

        self.assertEqual(len(fresh_entries), 27)
        for entry in fresh_entries:
            game = load_game(evaluation_directory / entry["save_file"])
            self._assert_fresh_evaluation_game(game)

    def test_fixed_evaluation_saves_use_current_printed_boards(self):
        evaluation_directory = Path("training_data/generated/evaluation")
        manifest = json.loads((evaluation_directory / "manifest.json").read_text(encoding="utf-8"))

        def printed_board(game):
            return {
                city.name: (
                    tuple(
                        (office.shape, office.printed_privilege, office.awards_points)
                        for office in city.offices
                        if not office.place_adjacent_office
                    ),
                    tuple(city.upgrade_city_type),
                )
                for city in game.selected_map.cities
                # East's green-city slots are placeholders repurposed during play.
                if game.map_num != 2 or city.name not in {"Belgard", "Dresden", "Waren"}
            }

        expected = {
            (map_num, players): printed_board(create_headless_game(map_num, players, seed=1))
            for map_num in (1, 2, 3)
            for players in (3, 4, 5)
        }
        for entry in manifest:
            with self.subTest(state=entry["name"]):
                game = load_game(evaluation_directory / entry["save_file"])
                self.assertEqual(
                    printed_board(game), expected[entry["map_num"], entry["player_count"]]
                )

    def _assert_fresh_evaluation_game(self, game):
        validate_game(game)
        validate_action_state(game)
        self.assertTrue(validate_loaded_game(game))
        self.assertFalse(game.game_end)
        self.assertEqual(game.round_number, 1)
        self.assertEqual(game.turn_number, 1)
        self.assertEqual(game.current_full_cities_count, 0)
        self.assertTrue(all(player.score == 0 for player in game.players))
        self.assertFalse(
            any(
                post.owner is not None for route in game.selected_map.routes for post in route.posts
            )
        )
        self.assertFalse(
            any(
                office.controller is not None
                for city in game.selected_map.cities
                for office in city.offices
            )
        )
        self.assertEqual(
            sum(route.bonus_marker is not None for route in game.selected_map.routes),
            3,
        )

    def test_every_targeted_scenario_generates_a_playable_state(self):
        cases = (
            [
                (scenario, map_num, player_count)
                for scenario in (
                    EndGameScenario.NEAR_SCORE,
                    EndGameScenario.NEAR_BONUS_MARKERS,
                    EndGameScenario.NEAR_COMPLETED_CITIES,
                    EndGameScenario.EAST_WEST,
                )
                for map_num in (1, 2, 3)
                for player_count in (3, 4, 5)
            ]
            + [(EndGameScenario.BRITANNIA_WALES, 3, player_count) for player_count in (3, 4, 5)]
            + [
                (scenario, 3, player_count)
                for scenario in (
                    EndGameScenario.BRITANNIA_SCOTLAND,
                    EndGameScenario.BRITANNIA_ISLE_OF_MAN,
                )
                for player_count in (4, 5)
            ]
        )

        def validate_generated_game(game, *, quiet=False):
            result = validate_action_state(game, quiet=quiet)
            validated_games.append((game, result))
            return result

        for scenario_number, (scenario, map_num, player_count) in enumerate(cases):
            with self.subTest(
                scenario=scenario.value,
                map_num=map_num,
                player_count=player_count,
            ):
                validated_games = []
                with mock.patch(
                    "training.targeted_state_generator.validate_action_state",
                    new=validate_generated_game,
                ):
                    generated = generate_state(
                        GenerationRequest(
                            seed=(10_000 + map_num * 100 + player_count * 10 + scenario_number),
                            scenario=scenario,
                            map_num=map_num,
                            player_count=player_count,
                            immediate_finish=True,
                            prepared_route_full=(
                                True
                                if scenario
                                in (
                                    EndGameScenario.EAST_WEST,
                                    EndGameScenario.BRITANNIA_WALES,
                                    EndGameScenario.BRITANNIA_SCOTLAND,
                                    EndGameScenario.BRITANNIA_ISLE_OF_MAN,
                                )
                                else None
                            ),
                        )
                    )
                game = generated.game

                self.assertTrue(validate_game(game))
                self.assertTrue(validate_loaded_game(game))
                self.assertFalse(game.game_end)
                self.assertTrue(game.get_legal_actions())
                projected_scores = game.projected_scores()
                self.assertLessEqual(max(projected_scores) - min(projected_scores), 3)
                self.assertEqual(len(validated_games), 1)
                validated_game, validation = validated_games[0]
                self.assertIs(validated_game, game)
                self.assertGreater(validation.legal_action_count, 0)
                self.assertEqual(
                    game.turn_number,
                    (game.round_number - 1) * player_count + game.current_player_index + 1,
                )
                self.assertTrue(
                    all(
                        player is game.current_player or player.actions_remaining == 0
                        for player in game.players
                    )
                )

                if scenario is EndGameScenario.NEAR_SCORE:
                    self.assertTrue(all(player.score in (17, 18) for player in game.players))
                    self.assertEqual(game.current_player.score, 18)
                    self.assertTrue(
                        all(
                            any(
                                office.controller is player
                                for city in game.selected_map.cities
                                for office in city.offices
                            )
                            for player in game.players
                        )
                    )
                    scoring_routes = [
                        route_index
                        for route_index, route in enumerate(game.selected_map.routes)
                        if route.is_controlled_by(game.current_player)
                        and all(
                            city.determine_controller() is game.current_player
                            for city in route.cities
                        )
                    ]
                    self.assertTrue(scoring_routes)
                    claim = RouteInteraction(scoring_routes[0], 0)
                    self.assertIn(claim, game.get_legal_actions())
                    game.apply_structured_action(claim)
                    self.assertTrue(game.game_end)
                    self.assertGreaterEqual(game.current_player.score, 20)
                elif scenario is EndGameScenario.NEAR_BONUS_MARKERS:
                    scores = [player.score for player in game.players]
                    self.assertLessEqual(max(scores) - min(scores), 1)
                    self.assertFalse(game.selected_map.bonus_marker_pool)
                    marker_routes = [
                        (route_index, route)
                        for route_index, route in enumerate(game.selected_map.routes)
                        if route.bonus_marker is not None
                        and route.is_controlled_by(game.current_player)
                    ]
                    self.assertTrue(marker_routes)
                    route_index, _route = marker_routes[0]
                    claim = RouteInteraction(route_index, 0)
                    self.assertIn(claim, game.get_legal_actions())
                    game.apply_structured_action(claim)
                    self.assertTrue(game.bonus_pool_exhausted_during_claim)
                    self.assertTrue(game.game_end)
                elif scenario is EndGameScenario.NEAR_COMPLETED_CITIES:
                    scores = [player.score for player in game.players]
                    self.assertLessEqual(max(scores) - min(scores), 1)
                    self.assertEqual(
                        game.current_full_cities_count,
                        game.selected_map.max_full_cities - 1,
                    )
                    controlled_routes = [
                        route
                        for route in game.selected_map.routes
                        if route.is_controlled_by(game.current_player)
                    ]
                    self.assertTrue(controlled_routes)
                    office_actions = [
                        action
                        for action in game.get_legal_actions()
                        if isinstance(action, RouteInteraction)
                        and action.interaction_slot in (1, 2)
                        and sum(
                            office.controller is None
                            for office in game.selected_map.routes[action.route_slot]
                            .cities[action.interaction_slot - 1]
                            .offices
                        )
                        == 1
                    ]
                    self.assertTrue(office_actions)
                    game.apply_structured_action(office_actions[0])
                    self.assertEqual(
                        game.current_full_cities_count,
                        game.selected_map.max_full_cities,
                    )
                    self.assertTrue(game.game_end or game.game_end_pending_immediate_resolution)
                elif scenario is EndGameScenario.EAST_WEST:
                    self.assertFalse(
                        game.has_east_west_connection(*game.selected_map.east_west_cities)
                    )
                    self.assertTrue(self._has_completing_east_west_office(game))
                else:
                    self.assertEqual(game.map_num, 3)
                    before = game.calculate_britannia_region_points()
                    self.assertTrue(
                        self._has_improving_britannia_office(
                            game,
                            before,
                            isle_only=(scenario is EndGameScenario.BRITANNIA_ISLE_OF_MAN),
                        )
                    )

    @staticmethod
    def _prepared_turn(game, player_index=None):
        candidate = copy.deepcopy(game)
        if player_index is None:
            return candidate
        for player in candidate.players:
            player.actions_remaining = 0
            player.ending_turn = False
        candidate.current_player_index = player_index
        candidate.current_player = candidate.players[player_index]
        candidate.active_player = player_index
        candidate.current_player.start_turn(
            extra_actions=int(candidate.OneActionOwner is candidate.current_player)
        )
        if candidate.map_num == 3:
            candidate.current_player.refresh_map3_priv_actions(candidate)
        return candidate

    @classmethod
    def _has_completing_east_west_office(cls, game, player_index=None):
        game = cls._prepared_turn(game, player_index)
        player_index = game.current_player_index
        for action in game.get_legal_actions():
            if not isinstance(action, RouteInteraction) or action.interaction_slot not in (1, 2):
                continue
            candidate = copy.deepcopy(game)
            candidate.apply_structured_action(action)
            if candidate.players[player_index] in candidate.players_who_completed_east_west:
                return True
        return False

    @classmethod
    def _has_improving_britannia_office(cls, game, before, isle_only, player_index=None):
        game = cls._prepared_turn(game, player_index)
        before = game.calculate_britannia_region_points()
        player_index = game.current_player_index
        for action in game.get_legal_actions():
            if not isinstance(action, RouteInteraction) or action.interaction_slot not in (1, 2):
                continue
            route = game.selected_map.routes[action.route_slot]
            city = route.cities[action.interaction_slot - 1]
            if isle_only and city.name != "IsleOfMan":
                continue
            candidate = copy.deepcopy(game)
            candidate.apply_structured_action(action)
            after = candidate.calculate_britannia_region_points()
            if after[candidate.players[player_index]] > before[game.players[player_index]]:
                return True
        return False

    def test_generation_is_deterministic(self):
        request = GenerationRequest(
            seed=8675309,
            scenario=EndGameScenario.NEAR_COMPLETED_CITIES,
            map_num=2,
            player_count=5,
            use_mission_cards=False,
            use_emperors_favour=True,
            use_promo_markers=True,
        )

        first = generate_state(request)
        second = generate_state(request)

        self.assertEqual(first.attempt_seed, second.attempt_seed)
        self.assertEqual(state_fingerprint(first.game), state_fingerprint(second.game))

    def test_default_position_gives_every_other_player_a_turn_before_prepared_player(self):
        generated = generate_state(
            GenerationRequest(
                seed=2468,
                scenario=EndGameScenario.NEAR_SCORE,
                map_num=2,
                player_count=5,
            )
        )
        game = generated.game
        prepared_player = next(
            player
            for player in game.players
            if any(
                route.is_controlled_by(player)
                and all(city.determine_controller() is player for city in route.cities)
                for route in game.selected_map.routes
            )
        )

        self.assertFalse(generated.immediate_finish)
        self.assertEqual(
            game.current_player_index,
            (game.players.index(prepared_player) + 1) % len(game.players),
        )

    def test_one_round_bonus_marker_position_keeps_all_three_route_markers(self):
        generated = generate_state(
            GenerationRequest(
                seed=1357,
                scenario=EndGameScenario.NEAR_BONUS_MARKERS,
                map_num=1,
                player_count=4,
            )
        )
        marker_routes = [
            route for route in generated.game.selected_map.routes if route.bonus_marker is not None
        ]

        self.assertEqual(len(marker_routes), 3)
        self.assertTrue(
            any(
                route.is_controlled_by(player)
                for route in marker_routes
                for player in generated.game.players
            )
        )
        self.assertEqual(generated.game.replace_bonus_marker, 0)
        self.assertEqual(generated.game.pending_bonus_markers, [])

    def test_saved_state_is_organized_and_round_trips(self):
        generated = generate_state(
            GenerationRequest(
                seed=42,
                scenario=EndGameScenario.NEAR_SCORE,
                map_num=1,
                player_count=3,
                use_mission_cards=True,
                use_emperors_favour=True,
                use_promo_markers=True,
            )
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_path, metadata_path = save_generated_state(generated, root)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            restored = load_game(save_path)

            self.assertEqual(save_path.parent, root / "near_score" / "map_1" / "3_players")
            self.assertEqual(metadata_path.with_suffix(".hansa"), save_path)
            self.assertEqual(metadata["scenario"], "near_score")
            self.assertEqual(metadata["favour_payment_layout_version"], 1)
            self.assertEqual(
                metadata["options"],
                {
                    "mission_cards": True,
                    "emperors_favour": True,
                    "promo_bonus_markers": True,
                },
            )
            self.assertEqual(restored.rng.getstate(), generated.game.rng.getstate())
            self.assertEqual(restored.get_legal_actions(), generated.game.get_legal_actions())
            self.assertEqual(restored.ai_action_mask(), generated.game.ai_action_mask())
            self.assertEqual(
                [player.score for player in restored.players],
                [player.score for player in generated.game.players],
            )

    def test_random_request_resolves_to_supported_configuration(self):
        generated = generate_state(GenerationRequest(seed=1234))
        game = generated.game

        self.assertIn(generated.scenario, EndGameScenario)
        self.assertIn(game.map_num, (1, 2, 3))
        self.assertIn(len(game.players), (3, 4, 5))
        self.assertTrue(not game.use_mission_cards or game.map_num == 1)

    def test_generated_favours_reserve_two_collected_markers_per_tile(self):
        game = create_headless_game(2, 3, seed=124, use_emperors_favour=True)
        buyer = game.players[1]
        pool = game.selected_map.bonus_marker_pool
        collected = [BonusMarker(pool.pop(), owner=buyer) for _ in range(3)]
        buyer.used_bonus_markers.append(collected[0])
        buyer.bonus_markers.extend(collected[1:])
        original_pool = tuple(pool)
        offered = tuple(game.tile_pool)
        marker_points = game.projected_score_breakdown(buyer)["Bonus Marker Points"]
        rng = mock.Mock()
        rng.randint.return_value = len(offered)
        rng.choice.side_effect = (
            lambda choices: choices[0] if isinstance(choices[0], tuple) else buyer
        )

        _assign_some_emperor_tiles(game, rng)

        self.assertEqual(buyer.tiles, [offered[-1]])
        self.assertEqual(tuple(game.tile_pool), offered[:-1])
        self.assertEqual(tuple(pool), original_pool)
        self.assertEqual(buyer.used_bonus_markers, [collected[0], collected[2]])
        self.assertEqual(buyer.bonus_markers, [collected[1]])
        self.assertEqual(
            game.projected_score_breakdown(buyer)["Bonus Marker Points"], marker_points
        )
        validate_loaded_game(game)

    def test_balanced_favour_near_markers_keeps_funded_tiles_and_score_band(self):
        request = BalancedGenerationRequest(
            seed=1357,
            map_num=3,
            player_count=5,
            ending_condition=EndingCondition.NEAR_BONUS_MARKERS,
            score_range=(6, 11),
            use_emperors_favour=True,
            bonus_markers_remaining=1,
            starting_position=StartingPosition.TWO_DECISIONS_BEFORE,
        )
        generated = generate_balanced_state(request, max_attempts=32)
        game = generated.game
        self.assertFalse(game.game_end)
        self.assertEqual(len(game.selected_map.bonus_marker_pool), 1)
        self.assertEqual(
            sum(route.bonus_marker is not None for route in game.selected_map.routes), 3
        )
        self.assertEqual(
            sum(
                len(player.bonus_markers) + len(player.used_bonus_markers)
                for player in game.players
            ),
            11,
        )
        self.assertTrue(any(player.tiles for player in game.players))
        for player in game.players:
            self.assertGreaterEqual(len(player.used_bonus_markers), 2 * len(player.tiles))
        self.assertTrue(starting_scores_have_valid_sources(game))
        raw = [player.score for player in game.players]
        self.assertGreaterEqual(min(raw), 6)
        self.assertLessEqual(max(raw), 11)
        self.assertLessEqual(max(raw) - min(raw), 1)
        projected = game.projected_scores()
        self.assertLessEqual(max(projected) - min(projected), 3)
        again = generate_balanced_state(request, max_attempts=32)
        self.assertEqual(generated.attempt_seed, again.attempt_seed)
        self.assertEqual(state_fingerprint(game), state_fingerprint(again.game))

    def test_current_player_receives_emperors_extra_action(self):
        generated = generate_state(
            GenerationRequest(
                seed=4,
                scenario=EndGameScenario.NEAR_BONUS_MARKERS,
                map_num=1,
                player_count=3,
                use_mission_cards=False,
                use_emperors_favour=True,
                use_promo_markers=False,
            ),
            max_attempts=1,
        )
        game = generated.game
        player = game.current_player

        self.assertIs(game.OneActionOwner, player)
        self.assertIn("+1Action", player.tiles)
        self.assertGreaterEqual(len(player.used_bonus_markers), 2 * len(player.tiles))
        self.assertEqual(player.actions_remaining, player.actions + 1)

    def test_near_score_uses_only_seventeen_or_eighteen_points(self):
        generated = generate_state(
            GenerationRequest(
                seed=81,
                scenario=EndGameScenario.NEAR_SCORE,
                score_range=(8, 14),
                immediate_finish=True,
            )
        )

        self.assertTrue(all(player.score in (17, 18) for player in generated.game.players))
        self.assertEqual(generated.score_range, (17, 18))

    def test_near_score_state_prepares_only_one_completed_route(self):
        generated = generate_state(
            GenerationRequest(
                seed=2468,
                scenario=EndGameScenario.NEAR_SCORE,
                map_num=2,
                player_count=5,
                score_range=(10, 17),
                immediate_finish=True,
            )
        )

        occupied_routes = [
            route
            for route in generated.game.selected_map.routes
            if any(post.owner is not None for post in route.posts)
        ]
        self.assertEqual(len(occupied_routes), 1)
        self.assertTrue(occupied_routes[0].is_controlled_by(generated.game.current_player))


if __name__ == "__main__":
    unittest.main()
