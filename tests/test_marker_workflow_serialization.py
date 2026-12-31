import unittest

from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_actions import InvalidActionError
from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    BonusMarkerInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
)
from map_data.map_attributes import BonusMarker
from tests.test_marker_resolution import complete_marker_route, spend_fixture_piece


def grant_from_pool(game, marker):
    game.selected_map.bonus_marker_pool.remove(marker)
    game.current_player.bonus_markers.append(BonusMarker(marker, game.current_player))
    return BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[marker])


class MarkerWorkflowSerialTests(unittest.TestCase):
    def test_place_two_must_finish_before_move_three(self):
        for map_num, permanent in ((2, "Place2TradesmenFromRoute"), (3, "Place2ScotlandOrWales")):
            for n in (3, 4, 5):
                with self.subTest(map_num=map_num, players=n):
                    g = create_headless_game(map_num, n, seed=124)
                    actor = g.current_player
                    if map_num == 3:
                        actor.perform_upgrade("Book")
                        actor.perform_upgrade("Book")
                    move3 = grant_from_pool(g, "Move3")
                    plus3 = grant_from_pool(g, "3Actions")
                    slot, marker_route = complete_marker_route(g, permanent)
                    other = next(
                        r
                        for r in g.selected_map.routes
                        if r is not marker_route
                        and r.region is None
                        and all(p.owner is None for p in r.posts)
                        and r.posts[0].required_shape is None
                    )
                    rival = g.players[1]
                    spend_fixture_piece(rival, "square")
                    other.posts[0].claim(rival, "square")
                    validate_loaded_game(g)
                    g.apply_structured_action(RouteInteraction(slot, 0))
                    g.apply_structured_action(
                        next(a for a in g.get_legal_actions() if isinstance(a, IncomeInteraction))
                    )
                    for remaining in (2, 1):
                        self.assertEqual(len(actor.holding_pieces), remaining)
                        legal = g.get_legal_actions()
                        self.assertTrue(legal)
                        self.assertTrue(all(isinstance(a, PostInteraction) for a in legal))
                        self.assertNotIn(move3, legal)
                        self.assertNotIn(plus3, legal)
                        with self.assertRaises(InvalidActionError):
                            g.apply_structured_action(move3)
                        g.apply_structured_action(legal[0])
                    self.assertFalse(actor.holding_pieces)
                    self.assertIn(move3, g.get_legal_actions())
                    self.assertIn(plus3, g.get_legal_actions())
                    validate_loaded_game(g)

    def test_promo_route_marker_must_finish_before_another_marker(self):
        for n in (3, 4, 5):
            for map_num in (1, 2, 3):
                for kind in ("Tribute4EstablishingTP", "BlockTradeRoute"):
                    with self.subTest(map_num=map_num, n=n, kind=kind):
                        # Publicly configured valid pool: replace one +4 with the promo type.
                        base = create_headless_game(map_num, n, seed=124)
                        supply = list(base.selected_map.bonus_marker_pool)
                        supply[supply.index("4Actions")] = kind
                        g = create_headless_game(map_num, n, seed=124, bonus_marker_supply=supply)
                        marker = grant_from_pool(g, kind)
                        move3 = grant_from_pool(g, "Move3")
                        plus3 = grant_from_pool(g, "3Actions")
                        g.apply_structured_action(marker)
                        legal = g.get_legal_actions()
                        self.assertTrue(legal)
                        self.assertTrue(all(isinstance(a, PostInteraction) for a in legal))
                        self.assertNotIn(move3, legal)
                        self.assertNotIn(plus3, legal)
                        with self.assertRaises(InvalidActionError):
                            g.apply_structured_action(move3)
                        g.apply_structured_action(legal[0])
                        self.assertIn(plus3, g.get_legal_actions())
                        validate_loaded_game(g)
