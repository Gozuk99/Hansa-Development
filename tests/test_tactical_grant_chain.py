"""Regression from a real Britannia endgame and a two-trader counterfactual."""

import unittest
from copy import deepcopy
from itertools import product
from threading import Event
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_info import Game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import BonusMarkerInteraction, IncomeInteraction, RouteInteraction
from game.tactical_finish import find_tactical_finish
from game.win_rollout import analyze_position, snapshot_for_rollout
from map_data.map_attributes import BonusMarker


def britannia_position(*, extra_deployed=False):
    game = Game(3, 3, seed=1, interactive_errors=False)
    green, blue, purple = game.players
    game.current_player = blue
    game.current_player_index = game.active_player = 1
    game.turn_number = 190
    game.round_number = 64
    for player, score, priv, book, actions_index, keys_index, squares, stock, circles in (
        (blue, 5, "BLACK", 4, 1, 0, 3, 4, 0),
        (green, 7, "PINK", 3, 3, 1, 0, 8, 1),
        (purple, 18, "ORANGE", 2, 1, 1, 0, 4, 0),
    ):
        player.score = score
        player.privilege = priv
        player.book = book
        player.actions_index = actions_index
        player.actions = 4 if actions_index == 3 else 3
        player.keys_index = keys_index
        player.keys = 2 if keys_index else 1
        player.personal_supply_squares = squares
        player.general_stock_squares = stock
        player.personal_supply_circles = circles
        player.general_stock_circles = 0
        player.start_turn()
    for player, used, unused in (
        (blue, ("Move3", "3Actions", "PlaceAdjacent"), ()),
        (green, ("Move3", "UpgradeAbility", "3Actions"), ()),
        (purple, ("PlaceAdjacent", "SwapOffice", "4Actions"), ("SwapOffice", "SwapOffice")),
    ):
        player.used_bonus_markers = [BonusMarker(kind, player) for kind in used]
        player.bonus_markers = [BonusMarker(kind, player) for kind in unused]
    cities = {city.name: city for city in game.selected_map.cities}
    for name, owners in (
        ("Cardiff", (green, blue, green)),
        ("Montgomery", (green,)),
        ("Richmond", (purple,)),
        ("Hereford", (purple,)),
        ("Coventry", (blue, purple)),
        ("Cambridge", (green, blue)),
        ("Ipswich", (purple,)),
        ("Oxford", (purple, green)),
        ("London", (green,)),
        ("Canterbury", (blue,)),
        ("Salisbury", (purple,)),
        ("Southhampton", (purple,)),
    ):
        for office, owner in zip(cities[name].offices, owners):
            office.controller = owner
            office.owner_piece_shape = office.shape
            office.color = owner.color
    cities["Cardiff"].claim_office_with_bonus_marker(purple)
    game.selected_map.specialprestigepoints.claim_prestige(blue, 11)
    game.current_full_cities_count = sum(city.city_is_full() for city in cities.values())
    for route in game.selected_map.routes:
        route.bonus_marker = None
        route.has_bonus_marker = False
    for slot, kind in ((10, "PlaceAdjacent"), (17, "PlaceAdjacent"), (26, "4Actions")):
        game.selected_map.routes[slot].assign_map_new_bonus_marker(kind)
    game.selected_map.bonus_marker_pool = ["UpgradeAbility"]
    for route, post, player, shape in (
        (3, 2, blue, "square"),
        (7, 2, green, "square"),
        (16, 1, blue, "square"),
        (17, 0, purple, "square"),
        (17, 2, green, "square"),
        (18, 1, green, "square"),
        (18, 2, green, "square"),
        (20, 1, blue, "circle"),
        (21, 1, blue, "square"),
        (24, 0, purple, "square"),
        (24, 1, blue, "circle"),
        (34, 0, purple, "square"),
        (34, 1, blue, "square"),
    ):
        game.selected_map.routes[route].posts[post].claim(player, shape)
    if extra_deployed:
        for route in (12, 14):
            game.selected_map.routes[route].posts[0].claim(blue, "square")
        blue.general_stock_squares -= 2
    blue.sync_map3_priv_actions(game)
    validate_loaded_game(game)
    return game


def replay_finish(game, result):
    branch = deepcopy(game)
    for index in result.action_indices:
        action = CODEC.decode(index)
        assert action in branch.get_legal_actions()
        branch.apply_structured_action(action)
    assert branch.game_end
    assert branch.end_the_game() == [branch.players[result.winner_seat - 1]]
    validate_loaded_game(branch)
    return branch


class TacticalGrantChainTests(unittest.TestCase):
    def test_actual_board_does_not_report_a_false_win(self):
        game = britannia_position()
        self.assertEqual(game.projected_scores(), (37, 33, 51))
        self.assertIsNone(find_tactical_finish(game, max_lines=200, max_seconds=1))
        self.assertFalse(game.game_end)

    def test_acquire_and_activate_marker_then_two_claims(self):
        game = britannia_position(extra_deployed=True)
        before = game.projected_scores()
        rng = game.rng.getstate()
        legal = game.get_legal_actions()
        result = find_tactical_finish(game)
        self.assertIsNotNone(result)
        self.assertEqual(result.final_scores, (37, 52, 50))
        self.assertEqual(result.winner_seat, 2)
        actions = tuple(map(CODEC.decode, result.action_indices))
        self.assertIn(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["4Actions"]), actions)
        self.assertEqual(
            [action for action in actions if isinstance(action, RouteInteraction)],
            [RouteInteraction(26, 2), RouteInteraction(30, 5), RouteInteraction(15, 2)],
        )
        branch = replay_finish(game, result)
        self.assertEqual(branch.players[1].paid_actions_spent_this_turn, 7)
        self.assertEqual(branch.players[2].score, 20)
        self.assertEqual(game.projected_scores(), before)
        self.assertEqual(game.get_legal_actions(), legal)
        self.assertEqual(game.rng.getstate(), rng)
        self.assertFalse(game.game_end)

    def test_analysis_entry_point_and_hidden_replacement_identity(self):
        game = britannia_position(extra_deployed=True)
        # Move a previously collected marker back to the pool. Four and five
        # markers have the same score, and both hidden permutations are valid.
        marker = game.players[2].used_bonus_markers.pop()
        game.selected_map.bonus_marker_pool.append(marker.type)
        validate_loaded_game(game)
        # Verify the same bounded search through the analysis entry point and
        # the direct call, independent of CPU contention on CI. The default
        # expansion limit remains active; production deadlines are unchanged.
        with patch("game.tactical_finish.monotonic", return_value=0.0):
            first = analyze_position(snapshot_for_rollout(game), 1, stop=Event())
            self.assertIsNotNone(first.finish)
            self.assertEqual(first.finish.final_scores, (37, 52, 50))
            direct = find_tactical_finish(game)
            self.assertIsNotNone(direct)
            game.selected_map.bonus_marker_pool.reverse()
            second = analyze_position(snapshot_for_rollout(game), 2, stop=Event())
            self.assertEqual(second.finish, first.finish)
            self.assertEqual(find_tactical_finish(game), direct)
        stopped = Event()
        stopped.set()
        self.assertIsNone(find_tactical_finish(game, should_stop=stopped.is_set))

    def test_last_paid_action_can_claim_and_activate_marker_on_every_map(self):
        for map_num, players, kind in product((1, 2, 3), (3, 4, 5), ("3Actions", "4Actions")):
            with self.subTest(map_num=map_num, players=players, kind=kind):
                game = Game(map_num, players, seed=13, interactive_errors=False)
                actor = game.current_player
                game.turn_number = 100
                game.round_number = 34
                actor.score = 18
                # Find intersecting ordinary routes and a white trader office.
                # One claim supplies only one printed VP, so two claims are
                # necessary and the newly acquired actions matter.
                city, first, second = next(
                    (city, first, second)
                    for city in game.selected_map.cities
                    if city.offices[0].shape == "square"
                    and city.offices[0].printed_privilege == "WHITE"
                    and all(o.awards_points == 0 for o in city.offices)
                    for first in city.routes
                    if first.region is None
                    and not first.has_permanent_bm_type
                    and not first.required_circles
                    and first.num_posts <= 3
                    and all(o.awards_points == 0 for c in first.cities for o in c.offices)
                    for second in city.routes
                    if second is not first
                    and second.region is None
                    and not second.has_permanent_bm_type
                    and not second.required_circles
                    and second.num_posts <= 2
                )
                office = city.offices[0]
                office.controller = actor
                office.owner_piece_shape = office.shape
                office.color = actor.color
                actor.general_stock_squares -= 1
                if first.bonus_marker is None:
                    other = next(r for r in game.selected_map.routes if r.bonus_marker)
                    first.bonus_marker = other.bonus_marker
                    first.has_bonus_marker = True
                    other.bonus_marker = None
                    other.has_bonus_marker = False
                game.selected_map.bonus_marker_pool.append(first.bonus_marker.type)
                game.selected_map.bonus_marker_pool.remove(kind)
                first.bonus_marker = BonusMarker(kind)
                for post in first.posts:
                    post.claim(actor, "square")
                    actor.general_stock_squares -= 1
                game.current_full_cities_count = sum(
                    c.city_is_full() for c in game.selected_map.cities
                )
                game.apply_structured_action(IncomeInteraction(0))
                self.assertEqual(actor.actions_remaining, 1)
                validate_loaded_game(game)
                result = find_tactical_finish(game, max_seconds=2, max_lines=200)
                self.assertIsNotNone(result)
                branch = replay_finish(game, result)
                actions = tuple(map(CODEC.decode, result.action_indices))
                self.assertIn(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[kind]), actions)
                self.assertGreaterEqual(branch.players[0].score, 20)
                trace = deepcopy(game)
                for action in actions:
                    trace.apply_structured_action(action)
                    if action == BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[kind]):
                        self.assertIs(trace.current_player, trace.players[0])
                        self.assertEqual(trace.current_player.actions_remaining, int(kind[0]))
                        self.assertEqual(
                            trace.current_player.actions_granted_this_turn, int(kind[0])
                        )
                        break
                else:
                    self.fail("No action grant was activated")

    def test_grant_then_full_city_ending(self):
        game = britannia_position(extra_deployed=True)
        game.players[2].score = 5
        # Prevent either of the other ordinary markers from being an easy finish.
        routes = game.selected_map.routes
        routes[18].bonus_marker = routes[10].bonus_marker
        routes[18].has_bonus_marker = True
        routes[10].bonus_marker = None
        routes[10].has_bonus_marker = False
        validate_loaded_game(game)
        result = find_tactical_finish(game, max_seconds=5, max_lines=2000)
        self.assertIsNotNone(result)
        branch = replay_finish(game, result)
        self.assertEqual(branch.current_full_cities_count, branch.selected_map.max_full_cities)
        self.assertLess(max(p.score for p in branch.players), 20)
        self.assertFalse(branch.bonus_pool_exhausted_during_claim)

    def test_grant_then_exhaust_replacement_pool(self):
        game = britannia_position(extra_deployed=True)
        game.players[2].score = 5
        # Put the other marker on a two-post route.
        routes = game.selected_map.routes
        routes[11].bonus_marker = routes[10].bonus_marker
        routes[11].has_bonus_marker = True
        routes[10].bonus_marker = None
        routes[10].has_bonus_marker = False
        validate_loaded_game(game)
        result = find_tactical_finish(game, max_seconds=2, max_lines=200)
        self.assertIsNotNone(result)
        branch = replay_finish(game, result)
        self.assertTrue(branch.bonus_pool_exhausted_during_claim)
        self.assertLess(branch.current_full_cities_count, branch.selected_map.max_full_cities)
        self.assertLess(max(p.score for p in branch.players), 20)
