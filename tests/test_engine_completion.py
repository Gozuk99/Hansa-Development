import unittest

from game.action_schema import ADDITIONAL_TRADING_POST_SLOT, ROUTE_OUTCOME_SLOT_START
from game.game_actions import InvalidActionError, buy_tile
from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    AbilityInteraction,
    BonusMarkerInteraction,
    ControlInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
    TileInteraction,
)
from map_data.constants import DARK_GREEN
from map_data.map_attributes import BonusMarker


class EngineCompletionTests(unittest.TestCase):
    def _give_available_marker(self, game, marker_type):
        player = game.current_player
        if marker_type in game.selected_map.bonus_marker_pool:
            game.selected_map.bonus_marker_pool.remove(marker_type)
        else:
            route = next(
                route
                for route in game.selected_map.routes
                if route.bonus_marker and route.bonus_marker.type == marker_type
            )
            route.bonus_marker = None
            route.has_bonus_marker = False
        player.bonus_markers.append(BonusMarker(marker_type, owner=player))

    def _assert_no_tile_purchase(self, game):
        player = game.current_player
        self.assertEqual(player.actions_remaining, player.actions_at_turn_start)
        self.assertFalse(any(isinstance(a, TileInteraction) for a in game.get_legal_actions()))
        tile = game.tile_pool[0]
        before = (tuple(game.tile_pool), tuple(player.bonus_markers), player.actions_remaining)
        with self.assertRaisesRegex(ValueError, "only be bought at the start of a turn"):
            buy_tile(game, tile, *player.bonus_markers[:2])
        self.assertEqual(
            (tuple(game.tile_pool), tuple(player.bonus_markers), player.actions_remaining), before
        )
        validate_loaded_game(game)

    def test_actions_upgrade_does_not_restore_tile_purchase_eligibility(self):
        for map_num in (1, 2, 3):
            for players in (3, 4, 5):
                with self.subTest(map_num=map_num, players=players):
                    game = create_headless_game(
                        map_num, players, seed=124, use_emperors_favour=True
                    )
                    actor = game.current_player
                    for marker in ("SwapOffice", "Move3"):
                        self._give_available_marker(game, marker)
                    slot, route = next(
                        (slot, route)
                        for slot, route in enumerate(game.selected_map.routes)
                        if not route.region
                        and not route.bonus_marker
                        and not route.permanent_bonus_marker
                        and all(post.required_shape is None for post in route.posts)
                        and len(route.posts) <= actor.personal_supply_squares
                        and any("Actions" in city.upgrade_city_type for city in route.cities)
                    )
                    for post in route.posts:
                        post.claim(actor, "square")
                        actor.personal_supply_squares -= 1
                    endpoint = next(
                        i
                        for i, city in enumerate(route.cities)
                        if "Actions" in city.upgrade_city_type
                    )
                    choice = route.cities[endpoint].upgrade_city_type.index("Actions")
                    claim = RouteInteraction(slot, ROUTE_OUTCOME_SLOT_START + 2 * endpoint + choice)
                    validate_loaded_game(game)
                    self.assertTrue(
                        any(isinstance(a, TileInteraction) for a in game.get_legal_actions())
                    )
                    game.apply_structured_action(claim)
                    self.assertEqual(actor.actions_index, 1)
                    self.assertEqual(actor.paid_actions_spent_this_turn, 1)
                    self._assert_no_tile_purchase(game)

    def test_free_actions_cannot_restore_tile_purchase_after_three_paid_moves(self):
        game = create_headless_game(1, 3, seed=124, use_emperors_favour=True)
        actor = game.current_player
        for marker in ("SwapOffice", "Move3", "3Actions"):
            self._give_available_marker(game, marker)
        for post in game.selected_map.routes[0].posts[:2]:
            post.claim(actor, "square")
            actor.personal_supply_squares -= 1
        validate_loaded_game(game)
        game.apply_structured_action(BonusMarkerInteraction(3))
        self.assertEqual(actor.paid_actions_spent_this_turn, 0)
        # Preserve the old restriction on buying after a free action grant.
        self.assertFalse(any(isinstance(a, TileInteraction) for a in game.get_legal_actions()))
        for _ in range(3):
            for owner in (actor, actor, None, None):
                action = next(
                    action
                    for action in game.get_legal_actions()
                    if isinstance(action, PostInteraction)
                    and game.post_context(action.post_slot)[1].owner is owner
                )
                game.apply_structured_action(action)
                validate_loaded_game(game)
        self.assertEqual(actor.paid_actions_spent_this_turn, 3)
        self.assertEqual(actor.paid_move_actions_spent_this_turn, 3)
        self._assert_no_tile_purchase(game)

    def test_turn_start_and_free_non_action_grant_still_allow_tile_purchase(self):
        for use_free_upgrade in (False, True):
            with self.subTest(use_free_upgrade=use_free_upgrade):
                game = create_headless_game(1, 3, seed=124, use_emperors_favour=True)
                actor = game.current_player
                for marker in ("SwapOffice", "Move3"):
                    self._give_available_marker(game, marker)
                if use_free_upgrade:
                    self._give_available_marker(game, "UpgradeAbility")
                    game.apply_structured_action(BonusMarkerInteraction(2))
                    choice = next(
                        action
                        for action in game.get_legal_actions()
                        if isinstance(action, AbilityInteraction)
                        and game.selected_map.upgrade_cities[action.ability_slot].upgrade_type
                        != "Actions"
                    )
                    game.apply_structured_action(choice)
                self.assertEqual(actor.actions_remaining, actor.actions_at_turn_start)
                self.assertEqual(actor.paid_actions_spent_this_turn, 0)
                purchase = next(
                    a for a in game.get_legal_actions() if isinstance(a, TileInteraction)
                )
                game.apply_structured_action(purchase)
                self.assertEqual(len(actor.tiles), 1)
                self.assertEqual(actor.paid_actions_spent_this_turn, 0)
                self.assertEqual(actor.actions_remaining, 0)
                validate_loaded_game(game)

    def test_either_displacement_finish_clears_state_and_debits_the_turn_owner(self):
        for take_extra_piece in (False, True):
            with self.subTest(take_extra_piece=take_extra_piece):
                game = create_headless_game(map_num=2, num_players=3, seed=124)
                actor, responder = game.players[:2]
                post = game.post_context(0)[1]
                post.claim(responder, "square")
                responder.personal_supply_squares -= 1
                actor.spend_action()  # Make displacement the last paid action.
                turn = game.turn_number

                game.apply_structured_action(PostInteraction(0, PieceShape.TRADER))
                self.assertEqual(actor.paid_actions_spent_this_turn, 1)
                count = 2 if take_extra_piece else 1
                for _ in range(count):
                    placement = next(
                        action
                        for action in game.get_legal_actions()
                        if isinstance(action, PostInteraction) and action.shape is PieceShape.TRADER
                    )
                    game.apply_structured_action(placement)
                if not take_extra_piece:
                    game.apply_structured_action(ControlInteraction(0))

                self.assertEqual(actor.paid_actions_spent_this_turn, 2)
                self.assertEqual(game.turn_number, turn + 1)
                self.assertIs(game.current_player, responder)
                self.assertEqual(game.active_player, responder.order - 1)
                self.assertFalse(game.waiting_for_displaced_player)
                self.assertIsNone(game.original_route_of_displacement)
                self.assertFalse(game.all_empty_posts)
                validate_loaded_game(game)

    def test_holding_additional_trading_post_does_not_change_a_normal_office(self):
        game = create_headless_game(map_num=2, num_players=3, seed=124)
        actor = game.current_player
        slot, route = next(
            (slot, route)
            for slot, route in enumerate(game.selected_map.routes)
            if any(city.color == DARK_GREEN for city in route.cities)
            and not route.has_permanent_bm_type
            and all(post.required_shape is None for post in route.posts)
        )
        city_index = next(i for i, city in enumerate(route.cities) if city.color == DARK_GREEN)
        city = route.cities[city_index]
        for post in route.posts:
            post.claim(actor, "square")
            actor.personal_supply_squares -= 1
        game.selected_map.bonus_marker_pool.remove("PlaceAdjacent")
        marker = BonusMarker("PlaceAdjacent", owner=actor)
        actor.bonus_markers.append(marker)
        validate_loaded_game(game)

        with self.assertRaises(InvalidActionError):
            game.apply_structured_action(RouteInteraction(slot, city_index + 1))
        self.assertIn(marker, actor.bonus_markers)
        self.assertTrue(route.is_controlled_by(actor))
        self.assertFalse(city.city_is_full())
        self.assertEqual(actor.paid_actions_spent_this_turn, 0)

        game.apply_structured_action(BonusMarkerInteraction(ADDITIONAL_TRADING_POST_SLOT))
        game.apply_structured_action(
            RouteInteraction(slot, ROUTE_OUTCOME_SLOT_START + city_index * 2)
        )
        self.assertIn(marker, actor.used_bonus_markers)
        self.assertIs(city.offices[0].controller, actor)
        self.assertTrue(city.offices[0].place_adjacent_office)
        self.assertEqual(actor.paid_actions_spent_this_turn, 1)
        validate_loaded_game(game)
