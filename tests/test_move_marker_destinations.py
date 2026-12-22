"""Movement markers must leave a legal destination for every held piece."""

import unittest

from drawing.action_ui import action_label
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.persistence import _deserialize_snapshot, _serialize_snapshot
from game.structured_actions import BonusMarkerInteraction, ControlInteraction, RouteInteraction
from map_data.constants import MAX_POSTS
from map_data.map_attributes import BonusMarker


def add_piece(post, player, shape):
    plural = "circles" if shape == "circle" else "squares"
    stock = f"general_stock_{plural}"
    if not getattr(player, stock):
        stock = f"personal_supply_{plural}"
    setattr(player, stock, getattr(player, stock) - 1)
    post.claim(player, shape)


class MoveMarkerDestinationTests(unittest.TestCase):
    def test_eastern_move_three_keeps_trader_destinations_after_merchant(self):
        for seats in (4, 5):
            with self.subTest(seats=seats):
                game = create_headless_game(2, seats, seed=124)
                game.set_interactive_errors(False)
                player, opponent = game.players[:2]
                # A late, crowded but stock-conserving board. Every flexible
                # post is occupied by a trader; maritime merchant-only posts are open.
                for owner in game.players:
                    for ability in ("Keys", "Privilege", "Actions", "Bank"):
                        while owner.perform_upgrade(ability):
                            pass
                    owner.start_turn()
                game.round_number = 20
                game.turn_number = 19 * seats + 1
                posts = [post for route in game.selected_map.routes for post in route.posts]
                traders = [post for post in posts if post.required_shape is None]
                trader_posts = traders[:2]
                merchant_post = next(post for post in posts if post.required_shape == "circle")
                for post in trader_posts:
                    add_piece(post, opponent, "square")
                add_piece(merchant_post, opponent, "circle")
                for post in traders[2:]:
                    owner = next(
                        owner
                        for owner in game.players
                        if owner.general_stock_squares + owner.personal_supply_squares
                    )
                    add_piece(post, owner, "square")
                game.selected_map.bonus_marker_pool.remove("Move3")
                player.bonus_markers.append(BonusMarker("Move3", owner=player))
                validate_loaded_game(game)

                def click(post, *, merchant=False):
                    return DEFAULT_ACTION_CODEC.decode(
                        posts.index(post) + (MAX_POSTS if merchant else 0)
                    )

                game.apply_structured_action(
                    BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["Move3"])
                )
                paid_before = player.paid_actions_spent_this_turn
                actions_before = player.actions_remaining
                game.apply_structured_action(click(merchant_post, merchant=True))
                for post in trader_posts:
                    game.apply_structured_action(click(post))
                validate_loaded_game(game)
                self.assertEqual(
                    [piece[0] for piece in player.holding_pieces], ["circle", "square", "square"]
                )

                for post in trader_posts:
                    stranded = click(post, merchant=True)
                    self.assertNotIn(stranded, game.get_legal_actions())
                    self.assertFalse(game.ai_action_mask()[DEFAULT_ACTION_CODEC.encode(stranded)])
                safe = click(merchant_post, merchant=True)
                self.assertIn(safe, game.get_legal_actions())
                game.apply_structured_action(safe)
                for post in trader_posts:
                    placement = click(post)
                    self.assertIn(placement, game.get_legal_actions())
                    game.apply_structured_action(placement)
                    validate_loaded_game(game)
                self.assertFalse(player.holding_pieces)
                self.assertFalse(game.waiting_for_bm_move3)
                self.assertEqual(player.paid_actions_spent_this_turn, paid_before)
                self.assertEqual(player.actions_remaining, actions_before)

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
                finish = ControlInteraction(0)
                self.assertIn(finish, game.get_legal_actions())
                self.assertEqual(
                    action_label(DEFAULT_ACTION_CODEC.encode(finish), game),
                    "Finish picking up pieces",
                )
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
