from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.persistence import load_game, save_game
from game.structured_actions import (
    ControlInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)


def _occupy(post, shape, players):
    suffix = "squares" if shape == "square" else "circles"
    for player in players:
        for source in ("general_stock", "personal_supply"):
            stock = f"{source}_{suffix}"
            if getattr(player, stock) > 0:
                setattr(player, stock, getattr(player, stock) - 1)
                post.claim(player, shape)
                return
    raise AssertionError(f"No {shape} remains for the fixture")


def _claim_britannia_marker(open_slots):
    game = create_headless_game(3, 3, 124)
    actor = game.current_player
    actor.perform_upgrade("Book")
    actor.perform_upgrade("Book")
    routes = game.selected_map.routes
    marker_route = next(
        route for route in routes if route.has_permanent_bm_type == "Place2ScotlandOrWales"
    )
    for post in marker_route.posts:
        _occupy(post, "circle", (actor,))
    posts = enumerate((route, post) for route in routes for post in route.posts)
    for slot, (_, post) in sorted(posts, key=lambda item: item[1][1].required_shape is None):
        if post.region in ("Scotland", "Wales") and slot not in open_slots:
            _occupy(post, post.required_shape or "square", (*game.players[1:], actor))
    validate_loaded_game(game)
    game.apply_structured_action(RouteInteraction(routes.index(marker_route), 0))
    validate_loaded_game(game)
    return game


class BritanniaPlaceTwoTests(TestCase):
    def test_no_completable_pair_offers_skip_without_spending_pieces_or_action(self):
        for open_slots in ((), (9,)):
            with self.subTest(open_slots=open_slots):
                game = _claim_britannia_marker(open_slots)
                player = game.current_player
                stock = (
                    player.general_stock_squares,
                    player.general_stock_circles,
                    player.personal_supply_squares,
                    player.personal_supply_circles,
                    player.actions_remaining,
                )
                self.assertEqual(game.get_legal_actions(), [ControlInteraction(0)])
                game.apply_structured_action(ControlInteraction(0))
                self.assertFalse(game.pending_britannia_place2)
                self.assertFalse(player.holding_pieces)
                self.assertEqual(
                    stock,
                    (
                        player.general_stock_squares,
                        player.general_stock_circles,
                        player.personal_supply_squares,
                        player.personal_supply_circles,
                        player.actions_remaining,
                    ),
                )
                validate_loaded_game(game)

    def test_mixed_pair_keeps_its_only_trader_destination_after_save_load(self):
        game = _claim_britannia_marker((7, 9))
        remaining = game.current_player.actions_remaining
        first = PostInteraction(7, PieceShape.MERCHANT)
        second = PostInteraction(9, PieceShape.TRADER)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "position.hansa"
            game = load_game(save_game(game, path), restore_ai_model=False)
            game.apply_structured_action(IncomeInteraction(1))
            self.assertEqual(game.get_legal_actions(), [first])
            game.apply_structured_action(first)
            game = load_game(save_game(game, path), restore_ai_model=False)
            self.assertEqual(game.get_legal_actions(), [second])
            game.apply_structured_action(second)
        self.assertFalse(game.current_player.holding_pieces)
        self.assertFalse(game.waiting_for_place2_in_scotland_or_wales)
        self.assertEqual(game.current_player.actions_remaining, remaining)
        validate_loaded_game(game)

    def test_board_source_can_open_both_destinations_when_stock_and_supply_are_empty(self):
        game = _claim_britannia_marker((7, 9))
        actor = game.current_player
        merchant_post = game.post_context(7)[1]
        trader_post = game.post_context(9)[1]
        _occupy(merchant_post, "circle", (actor,))
        _occupy(trader_post, "square", (actor,))
        posts = [post for route in game.selected_map.routes for post in route.posts]
        for shape, suffix in (("circle", "circles"), ("square", "squares")):
            while any(
                getattr(actor, f"{pool}_{suffix}") for pool in ("general_stock", "personal_supply")
            ):
                post = next(
                    post
                    for post in posts
                    if not post.is_owned()
                    and post.region not in ("Wales", "Scotland")
                    and post.required_shape in (None, shape)
                )
                _occupy(post, shape, (actor,))
        validate_loaded_game(game)
        game.apply_structured_action(IncomeInteraction(1))
        self.assertIsNone(merchant_post.owner)
        self.assertIsNone(trader_post.owner)
        game.apply_structured_action(PostInteraction(7, PieceShape.MERCHANT))
        game.apply_structured_action(PostInteraction(9, PieceShape.TRADER))
        validate_loaded_game(game)
        self.assertFalse(actor.holding_pieces)
