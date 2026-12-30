"""Actual Map 3 Move-to-Claim counterexamples for equal-Place teaching."""

from copy import deepcopy
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.structured_actions import PieceShape, PostInteraction, RouteInteraction
from map_data.map_attributes import BonusMarker
from tests.test_move_marker_destinations import add_piece
from tests.test_promo_bonus_markers import promo_supply
from tests import test_self_play_training as sp_tests


def occupy_office(city, player):
    office = city.offices[0]
    office.controller = player
    office.owner_piece_shape = office.shape
    office.color = player.color
    player.general_stock_squares -= 1


def click(game, route_slot, post_slot, merchant=False):
    posts = [post for route in game.selected_map.routes for post in route.posts]
    post = game.selected_map.routes[route_slot].posts[post_slot]
    return PostInteraction(
        posts.index(post), PieceShape.MERCHANT if merchant else PieceShape.TRADER
    )


class Map3EqualPlaceExceptionTests(unittest.TestCase):
    def collect(self, game, actions, *, completed=True, evaluation=False):
        clone = deepcopy(game)
        for action in actions:
            self.assertIn(action, clone.get_legal_actions())
            clone.apply_structured_action(action)
            validate_game(clone)
        trace = tuple(map(CODEC.encode, actions))
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, trace, completed=completed, evaluation=evaluation
        )
        self.assertEqual(result.spent_action_count, 2)
        self.assertTrue(result.decisions[-1].receives_terminal_credit)
        self.assertTrue(result.decisions[-1].setup_claim_receipts)
        return clone, result

    def test_maritime_two_circles_keeps_credit_with_and_without_spare(self):
        for book in (3, 4):
            with self.subTest(book=book):
                game = create_headless_game(3, 4, seed=124)
                player = game.current_player
                while player.book < book:
                    player.perform_upgrade("Book")
                routes = game.selected_map.routes
                add_piece(routes[13].posts[0], player, "circle")
                add_piece(routes[13].posts[2], player, "square")
                add_piece(routes[20].posts[0], player, "circle")
                occupy_office(routes[13].cities[0], player)
                player.refresh_map3_priv_actions(game)
                player.score = 19
                validate_game(game)
                place = click(game, 13, 1, merchant=True)
                pickup = click(game, 20, 0, merchant=True)
                extra = click(game, 13, 2)
                extra_circle = click(game, 13, 0, merchant=True)
                claim = RouteInteraction(13, 5)
                self.assertEqual(place in game.get_legal_actions(), book == 4)
                moved, result = self.collect(
                    game, (pickup, extra, extra_circle, place, extra, extra_circle, claim)
                )
                # Terminal Actions upgrade: actual VP + claim + released piece,
                # plus the unchanged +250 genuine maritime Move combo.
                self.assertEqual(result.decisions[-1].immediate_reward, 100 + 50 + 25 + 250)
                self.assertEqual(moved.projected_scores(), (30, 0, 0, 0))
                if book == 4:
                    placed, direct = self.collect(game, (place, claim))
                    self.assertEqual(direct.decisions[-1].immediate_reward, 100 + 50 + 25)
                    self.assertEqual(placed.projected_scores(), moved.projected_scores())

    def test_regional_permission_is_not_an_equal_cost_place(self):
        for permit in (False, True):
            with self.subTest(permit=permit):
                game = create_headless_game(3, 4, seed=124)
                player = game.current_player
                routes = game.selected_map.routes
                add_piece(routes[4].posts[0], player, "square")
                add_piece(routes[0].posts[0], player, "square")
                occupy_office(routes[4].cities[1], player)
                if permit:
                    occupy_office(routes[29].cities[0], player)  # London
                player.refresh_map3_priv_actions(game)
                player.score = 19
                validate_game(game)
                place = click(game, 4, 1)
                pickup = click(game, 0, 0)
                extra = click(game, 4, 0)
                claim = RouteInteraction(4, 1)
                self.assertEqual(place in game.get_legal_actions(), permit)
                moved, result = self.collect(game, (pickup, extra, extra, place, claim))
                self.assertEqual(result.decisions[-1].immediate_reward, 700)
                self.assertEqual(moved.players[0].personal_supply_squares, 5)
                if permit:
                    placed, direct = self.collect(game, (place, claim))
                    self.assertEqual(direct.decisions[-1].immediate_reward, 450)
                    self.assertEqual(placed.projected_scores(), moved.projected_scores())
                    self.assertEqual(placed.players[0].personal_supply_squares, 4)

    def test_block_fee_is_not_an_equal_cost_place(self):
        for stock in (1, 2):
            with self.subTest(stock=stock):
                game = create_headless_game(3, 4, seed=124, bonus_marker_supply=promo_supply())
                player, rival = game.players[:2]
                routes = game.selected_map.routes
                add_piece(routes[20].posts[0], player, "square")
                add_piece(routes[14].posts[0], player, "square")
                occupy_office(routes[20].cities[0], player)
                game.selected_map.bonus_marker_pool.remove("BlockTradeRoute")
                rival.used_bonus_markers.append(BonusMarker("BlockTradeRoute", owner=rival))
                rival.personal_supply_squares -= 1
                routes[20].establish_blocked_route(rival)
                player.general_stock_squares += player.personal_supply_squares - stock
                player.personal_supply_squares = stock
                player.general_stock_circles += player.personal_supply_circles
                player.personal_supply_circles = 0
                player.score = 19
                validate_game(game)
                place = click(game, 20, 1)
                pickup = click(game, 14, 0)
                extra = click(game, 20, 0)
                claim = RouteInteraction(20, 2)
                self.assertEqual(place in game.get_legal_actions(), stock == 2)
                moved, result = self.collect(game, (pickup, extra, extra, place, claim))
                self.assertEqual(result.decisions[-1].immediate_reward, 700)
                self.assertEqual(moved.players[0].personal_supply_squares, stock)
                if stock == 2:
                    placed, direct = self.collect(game, (place, claim))
                    self.assertEqual(direct.decisions[-1].immediate_reward, 450)
                    self.assertEqual(placed.projected_scores(), moved.projected_scores())
                    self.assertEqual(placed.players[0].personal_supply_squares, 0)

    def test_ordinary_optional_merchant_is_shape_specific(self):
        for spare in (False, True):
            with self.subTest(spare=spare):
                game = create_headless_game(3, 4, seed=124)
                player = game.current_player
                if spare:
                    player.perform_upgrade("Book")
                routes = game.selected_map.routes
                for post in routes[28].posts[:2]:
                    add_piece(post, player, "square")
                add_piece(routes[20].posts[0], player, "circle")
                occupy_office(routes[28].cities[0], player)
                player.score = 19
                validate_game(game)
                square_place = click(game, 28, 2)
                circle_place = click(game, 28, 2, merchant=True)
                pickup = click(game, 20, 0, merchant=True)
                claim = RouteInteraction(28, 2)
                self.assertIn(square_place, game.get_legal_actions())
                self.assertEqual(circle_place in game.get_legal_actions(), spare)
                square_trial = deepcopy(game)
                square_trial.apply_structured_action(square_place)
                self.assertNotIn(claim, square_trial.get_legal_actions())
                moved, result = self.collect(game, (pickup, circle_place, claim), evaluation=True)
                row = result.decisions[-1]
                self.assertEqual(row.immediate_reward, 450 if spare else 700)
                self.assertEqual(moved.projected_scores(), (26, 0, 0, 0))
                self.assertEqual(result.move_claim_conversions, 1)
                self.assertEqual(result.move_claim_reward_awarded, int(not spare))

    def test_simultaneous_useful_second_route_preserves_combo(self):
        game = create_headless_game(3, 4, seed=124)
        player = game.current_player
        routes = game.selected_map.routes
        for post in (
            routes[20].posts[0],
            routes[4].posts[0],
            routes[14].posts[0],
            routes[0].posts[0],
        ):
            add_piece(post, player, "square")
        occupy_office(routes[20].cities[0], player)
        occupy_office(routes[4].cities[1], player)
        player.refresh_map3_priv_actions(game)
        validate_game(game)
        place = click(game, 20, 1)
        region_place = click(game, 4, 1)
        claim = RouteInteraction(20, 2)
        self.assertIn(place, game.get_legal_actions())
        self.assertNotIn(region_place, game.get_legal_actions())
        placed, direct = self.collect(game, (place, claim), completed=False, evaluation=True)
        moved, result = self.collect(
            game,
            (click(game, 14, 0), click(game, 0, 0), place, region_place, claim),
            completed=False,
            evaluation=True,
        )
        self.assertEqual(direct.decisions[-1].immediate_reward, 450)
        self.assertEqual(result.decisions[-1].immediate_reward, 700)
        self.assertEqual(placed.projected_scores(), moved.projected_scores())
        self.assertFalse(placed.selected_map.routes[4].is_controlled_by(placed.players[0]))
        self.assertTrue(moved.selected_map.routes[4].is_controlled_by(moved.players[0]))
