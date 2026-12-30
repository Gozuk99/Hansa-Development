"""Development rewards depend on public progress, not elapsed turns."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from random import Random
from unittest import TestCase

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_execution import execute_action
from game.action_schema import TILE_TYPES
from game.game_info import Game
from game.game_runner import configure_simulation_rules
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import RouteInteraction
from map_data.constants import (
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    PRIVILEGE_COLORS,
)
from map_data.map_attributes import BonusMarker
from tests import test_self_play_training as st
from training.development_rewards import ability_upgrade_reward, remaining_development_fraction
from training.prepared_opening import PreparedOpeningGoal, _fill, goal_is_useful, prepare_opening
from training.targeted_state_generator import StateGenerationError, _route_shapes
from training.upgrade_demonstrations import track_index


def opening(map_num, count, seed):
    game = Game(map_num, count, seed=seed, interactive_errors=False)
    configure_simulation_rules(
        game,
        explicit_bonus_end_turn=True,
        britannia_rules_version=1,
        green_city_tribute_rules_version=2,
    )
    return game


def fixture(map_num, count, ability, *, office_reward=None):
    for offset in range(120):
        with redirect_stdout(StringIO()):
            game = opening(map_num, count, 932001000 + map_num * 10000 + count * 100 + offset)
            try:
                goals = prepare_opening(game)
            except StateGenerationError:
                continue
            goal = goals[0]
            if goal.benefit != ability:
                continue
            route = game.selected_map.routes[goal.route_slot]
            if route.bonus_marker or route.permanent_bonus_marker:
                continue
            office = next(
                (
                    alternative
                    for action in game.get_legal_actions()
                    if isinstance(action, RouteInteraction)
                    and action.route_slot == goal.route_slot
                    and goal_is_useful(
                        game,
                        alternative := PreparedOpeningGoal(
                            0, goal.route_slot, DEFAULT_ACTION_CODEC.encode(action), "Office"
                        ),
                    )
                ),
                None,
            )
            if office is None or not goal_is_useful(game, goal):
                continue
            if office_reward is not None and receipt(game, office) != office_reward:
                continue
            return game, goal, office
    raise AssertionError(f"No ordinary claim fixture: {map_num}/{count}/{ability}")


def receipt(game, goal, *, completed=False):
    game = deepcopy(game)
    trajectory = st.SelfPlayTrainingTests()._collect_scripted_reward_trace(
        game, (goal.action_index,), completed=completed
    )
    return trajectory.decisions[0].immediate_reward


class DevelopmentRewardTests(TestCase):
    def test_all_end_conditions_and_monotonicity(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game = opening(m, n, 711000 + m * 10 + n)
                    game.round_number = 99
                    self.assertEqual(remaining_development_fraction(game), 1.0)
                    for score in range(21):
                        game.players[-1].score = score
                        self.assertAlmostEqual(
                            remaining_development_fraction(game), (20 - score) / 20
                        )
                    game.players[-1].score = 10
                    game.players[0].score = 5
                    self.assertAlmostEqual(remaining_development_fraction(game), 0.5)
                    game.players[-1].score = game.players[0].score = 0
                    markers = list(game.selected_map.bonus_marker_pool)
                    self.assertEqual(len(markers), 12)
                    for count in range(13):
                        game.selected_map.bonus_marker_pool = markers[:count]
                        self.assertAlmostEqual(remaining_development_fraction(game), count / 12)
                    game.selected_map.bonus_marker_pool = markers
                    cap = game.selected_map.max_full_cities
                    for full in range(cap + 1):
                        game.current_full_cities_count = full
                        self.assertAlmostEqual(
                            remaining_development_fraction(game), (cap - full) / cap
                        )
                    game.current_full_cities_count = 0
                    game.players[0].score = 10
                    game.selected_map.bonus_marker_pool = markers[:3]
                    self.assertAlmostEqual(remaining_development_fraction(game), 0.25)
                    game.game_end_pending_immediate_resolution = True
                    self.assertEqual(remaining_development_fraction(game), 0.0)

    def test_piece_reward_and_future_value_by_track(self):
        before = ("WHITE", 2, 0, 3)
        for after, opening in (
            (("ORANGE", 2, 0, 3), 450),
            (("WHITE", 3, 0, 3), 450),
            (("WHITE", 2, 1, 3), 600),
            (("WHITE", 2, 0, 5), 450),
        ):
            for step in range(21):
                scale = step / 20
                self.assertAlmostEqual(
                    ability_upgrade_reward(before, after, fraction=scale),
                    opening - (1 - scale) * 100
                    if scale >= 0.5
                    else 25 + (opening - 75) * 2 * scale,
                )
            self.assertEqual(ability_upgrade_reward(after, after, fraction=1), 0)
        self.assertEqual(
            ability_upgrade_reward(("WHITE", 2, 1, 3), ("WHITE", 2, 2, 3), fraction=1),
            450,
        )
        for i, track in enumerate(
            (
                PRIVILEGE_COLORS,
                BOOK_OF_KNOWLEDGE_MAX_VALUES,
                tuple(range(len(ACTIONS_MAX_VALUES))),
                BANK_MAX_VALUES,
            )
        ):
            pre, post = list(before), list(before)
            pre[i], post[i] = track[-2], track[-1]
            self.assertEqual(ability_upgrade_reward(pre, post, fraction=1), 25)
            self.assertEqual(ability_upgrade_reward(pre, post, fraction=0), 25)
            self.assertEqual(ability_upgrade_reward(post, post, fraction=1), 0)
            self.assertEqual(ability_upgrade_reward(post, pre, fraction=1), 0)

    def test_real_claim_receipts_across_all_nine_cells(self):
        abilities = ("Actions", "Bank", "Book", "Privilege", "Keys")
        cells = [(m, n) for m in (1, 2, 3) for n in (3, 4, 5)]
        for i, (m, n) in enumerate(cells):
            ability = abilities[i % len(abilities)]
            with self.subTest(map=m, players=n, ability=ability):
                game, goal, office = fixture(m, n, ability)
                office_initial = receipt(game, office)
                self.assertIn(office_initial, (350.0, 450.0))
                opening_value = 600 if ability == "Actions" else 450
                for score in (0, 3, 5, 10, 15, 19):
                    staged = deepcopy(game)
                    staged.players[1].score = score
                    future_scale = (20 - score) / 20
                    expected_flat = (
                        opening_value - 100 * (1 - future_scale)
                        if future_scale >= 0.5
                        else 25 + 2 * future_scale * (opening_value - 75)
                    )
                    expected = 75 if ability == "Keys" else 50 + expected_flat
                    self.assertAlmostEqual(receipt(staged, goal), expected)
                    self.assertAlmostEqual(receipt(staged, office), office_initial)

    def test_ordinary_and_regional_office_tradeoffs(self):
        # A normal high-value office can tie a Bank claim at midpoint;
        # it does not eclipse the upgrade while the game is still early.
        game, bank, office = fixture(1, 3, "Bank", office_reward=450)
        for score, expected in ((0, 500), (3, 485), (5, 475), (10, 450), (15, 262.5)):
            game.players[1].score = score
            self.assertAlmostEqual(receipt(game, bank), expected)
            self.assertEqual(receipt(game, office), 450)
        # Map 3's actual regional points are much larger, so genuine
        # strategic office opportunities remain available even in openings.
        game, actions, office = fixture(3, 3, "Actions", office_reward=1050)
        for score, expected in ((0, 650), (3, 635), (5, 625), (10, 600), (19, 127.5)):
            game.players[1].score = score
            self.assertAlmostEqual(receipt(game, actions), expected)
            self.assertEqual(receipt(game, office), 1050)

    def test_real_final_upgrade_releases_piece_without_future_reward(self):
        for ability, track in (
            ("Actions", ACTIONS_MAX_VALUES),
            ("Bank", BANK_MAX_VALUES),
            ("Book", BOOK_OF_KNOWLEDGE_MAX_VALUES),
            ("Privilege", PRIVILEGE_COLORS),
        ):
            game, goal, _ = fixture(1, 3, ability)
            p = game.players[0]
            while track_index(p, ability) < len(track) - 2:
                self.assertTrue(p.perform_upgrade(ability))
            self.assertTrue(goal_is_useful(game, goal))
            for tile_owned in (False, True):
                staged = deepcopy(game)
                player = staged.players[0]
                if tile_owned:
                    # Valid later-game tile ownership, with its two paid markers
                    # retained in the used inventory. No reward invented here.
                    tile = "+7PtsPerCompletedAbility"
                    staged.use_emperors_favour = True
                    staged.tile_pool = [t for t in TILE_TYPES if t != tile][:2]
                    staged.SevenPtsPerCompletedAbilityOwner = player
                    player.tiles.append(tile)
                    for _ in range(2):
                        player.used_bonus_markers.append(
                            BonusMarker(staged.selected_map.bonus_marker_pool.pop(), player)
                        )
                    validate_loaded_game(staged)
                for score in (0, 19):
                    with self.subTest(ability=ability, tile=tile_owned, score=score):
                        staged.players[1].score = score
                        trial = deepcopy(staged)
                        before = trial.projected_score_breakdown(trial.players[0])["Ability Points"]
                        execute_action(trial, DEFAULT_ACTION_CODEC.decode(goal.action_index))
                        after = trial.projected_score_breakdown(trial.players[0])["Ability Points"]
                        points = 7 if tile_owned else 4
                        self.assertEqual(after - before, points)
                        # All actual projected points, the ordinary claim, and
                        # the piece receipt are independent of game progress.
                        self.assertAlmostEqual(receipt(staged, goal), points * 100 + 75)

    def test_claim_uses_pre_action_marker_count(self):
        for m in (1, 2, 3):
            game, goal, _ = fixture(m, 3, "Bank")
            route = game.selected_map.routes[goal.route_slot]
            donor = next(
                r
                for r in game.selected_map.routes
                if r.bonus_marker is not None
                and not r.has_tradesmen()
                and r.bonus_marker.type != "Move3"
            )
            route.bonus_marker, route.has_bonus_marker = donor.bonus_marker, True
            donor.bonus_marker, donor.has_bonus_marker = None, False
            p = game.players[1]
            while len(game.selected_map.bonus_marker_pool) > 1:
                p.used_bonus_markers.append(
                    BonusMarker(game.selected_map.bonus_marker_pool.pop(), p)
                )
            validate_loaded_game(game)
            trial = deepcopy(game)
            execute_action(trial, DEFAULT_ACTION_CODEC.decode(goal.action_index))
            self.assertEqual(len(trial.selected_map.bonus_marker_pool), 0)
            self.assertFalse(trial.game_end or trial.game_end_pending_immediate_resolution)
            self.assertAlmostEqual(receipt(game, goal), 175 + 750 / 12)

    def test_terminal_claim_keeps_actual_points_and_piece(self):
        game, goal, _ = fixture(1, 3, "Bank")
        route = game.selected_map.routes[goal.route_slot]
        for city in route.cities:
            for slot, alternate in enumerate(game.selected_map.routes):
                if (
                    city not in alternate.cities
                    or alternate.has_tradesmen()
                    or alternate.region is not None
                    or alternate.bonus_marker is not None
                ):
                    continue
                trial = deepcopy(game)
                player = trial.players[0]
                target_city = trial.selected_map.cities[game.selected_map.cities.index(city)]
                alt_route = trial.selected_map.routes[slot]
                stock = {
                    shape: getattr(player, f"personal_supply_{shape}s")
                    + getattr(player, f"general_stock_{shape}s")
                    for shape in ("square", "circle")
                }
                shapes = _route_shapes(
                    alt_route, stock, target_city.get_next_open_office_shape(), Random(100)
                )
                if shapes is None:
                    continue
                _fill(trial, 0, slot, shapes)
                action = RouteInteraction(slot, 1 + alt_route.cities.index(target_city))
                if action not in trial.get_legal_actions():
                    continue
                execute_action(trial, action)
                if (
                    trial.current_player_index != 0
                    or DEFAULT_ACTION_CODEC.decode(goal.action_index)
                    not in trial.get_legal_actions()
                ):
                    continue
                trial.players[0].score = 19
                validate_game(trial)
                ending = deepcopy(trial)
                execute_action(ending, DEFAULT_ACTION_CODEC.decode(goal.action_index))
                validate_game(ending)
                if ending.game_end or ending.game_end_pending_immediate_resolution:
                    self.assertAlmostEqual(receipt(trial, goal, completed=True), 175)
                    return
        self.fail("No terminal Bank claim fixture")
