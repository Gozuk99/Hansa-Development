"""Movement markers must leave a legal destination for every held piece."""

import unittest

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.persistence import _deserialize_snapshot, _serialize_snapshot
from game.structured_actions import BonusMarkerInteraction, ControlInteraction, RouteInteraction
from map_data.constants import MAX_POSTS


def add_piece(post, player, shape):
    plural = "circles" if shape == "circle" else "squares"
    stock = f"general_stock_{plural}"
    if not getattr(player, stock):
        stock = f"personal_supply_{plural}"
    setattr(player, stock, getattr(player, stock) - 1)
    post.claim(player, shape)


class MoveMarkerDestinationTests(unittest.TestCase):
    def test_britannia_movement_markers_keep_a_destination_for_the_second_piece(self):
        for marker in ("Move3", "MoveAny2"):
            with self.subTest(marker=marker):
                game = create_headless_game(3, 4, seed=124)
                player = game.current_player
                posts = [post for route in game.selected_map.routes for post in route.posts]
                scotland = [post for post in posts if post.region == "Scotland"]
                merchant_owners = iter(game.players[1:])
                for index, post in enumerate(scotland):
                    if post.required_shape == "circle":
                        add_piece(post, next(merchant_owners), "circle")
                    else:
                        add_piece(post, game.players[index % 3 + 1], "square")

                if marker == "Move3":
                    source = next(
                        route
                        for route in game.selected_map.routes
                        if route.bonus_marker and route.bonus_marker.type == marker
                    )
                    source.bonus_marker.owner = player
                    player.bonus_markers.append(source.bonus_marker)
                    source.bonus_marker = None
                    source.has_bonus_marker = False
                    trigger = BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[marker])
                else:
                    index, route = next(
                        (index, route)
                        for index, route in enumerate(game.selected_map.routes)
                        if route.permanent_bonus_marker
                        and route.permanent_bonus_marker.type == marker
                    )
                    for post in route.posts:
                        add_piece(post, player, post.required_shape or "square")
                    trigger = RouteInteraction(index, 0)

                def click(post, *, merchant=False):
                    return DEFAULT_ACTION_CODEC.decode(
                        posts.index(post) + (MAX_POSTS if merchant else 0)
                    )

                validate_game(game)
                game.apply_structured_action(trigger)
                actions_after_trigger = player.actions_remaining
                merchant_post = next(post for post in scotland if post.required_shape == "circle")
                trader_post = next(post for post in scotland if post.required_shape is None)
                game.apply_structured_action(click(merchant_post, merchant=True))
                game.apply_structured_action(click(trader_post))
                if marker == "Move3":
                    game.apply_structured_action(ControlInteraction(0))

                restored = _deserialize_snapshot(_serialize_snapshot(game, None))["game"]
                validate_loaded_game(restored)
                self.assertEqual(restored.get_legal_actions(), game.get_legal_actions())
                self.assertNotIn(click(trader_post, merchant=True), game.get_legal_actions())
                game.apply_structured_action(click(merchant_post, merchant=True))
                game.apply_structured_action(click(trader_post))
                self.assertFalse(player.holding_pieces)
                self.assertFalse(game.waiting_for_bm_move3 or game.waiting_for_bm_move_any_2)
                self.assertEqual(player.actions_remaining, actions_after_trigger)
                validate_game(game)
