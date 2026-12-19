import unittest

from game.action_schema import ADDITIONAL_TRADING_POST_SLOT, ROUTE_OUTCOME_SLOT_START
from game.game_actions import InvalidActionError
from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    BonusMarkerInteraction,
    ControlInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from map_data.constants import DARK_GREEN
from map_data.map_attributes import BonusMarker


class EngineCompletionTests(unittest.TestCase):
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
