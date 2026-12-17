from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import GREEN_CITY_SLOT_START, green_city_catalogue
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    IncomeInteraction,
)
from game.tactical_finish import find_tactical_finish
from map_data.map_attributes import BonusMarker
from tests.test_tactical_green_city import fixture
import unittest


def two_claim_fixture():
    g, target, _ = fixture(7)
    a, p2, _ = g.players
    a.perform_upgrade("Privilege")
    a.perform_upgrade("Book")
    for _ in range(3):
        a.perform_upgrade("Actions")
    a.start_turn()
    assert a.actions_remaining == 4 and a.book >= 3
    malmo, visby = target.cities
    p2.messages_enabled = False
    p2.perform_upgrade("Book")
    for o in malmo.offices[:2]:
        stock = f"general_stock_{'circles' if o.shape == 'circle' else 'squares'}"
        if not getattr(p2, stock):
            stock = stock.replace("general_stock", "personal_supply")
        assert getattr(p2, stock)
        setattr(p2, stock, getattr(p2, stock) - 1)
        o.controller, o.owner_piece_shape, o.color = p2, o.shape, p2.color
    destinations = []
    for slot, (route, post) in enumerate(g._post_catalogue):
        if route is target:
            destinations.append(slot)
    empty = iter(
        slot
        for slot, (route, post) in enumerate(g._post_catalogue)
        if route is not target and post.owner is None and post.required_shape is None
    )
    for n in range(2):
        for dest in destinations:
            original = g.post_context(dest)[1]
            shape = original.owner_piece_shape or original.required_shape or "square"
            if not n:
                original.owner = original.owner_piece_shape = None
            else:
                attr = f"general_stock_{'circles' if shape == 'circle' else 'squares'}"
                if not getattr(a, attr):
                    attr = attr.replace("general_stock", "personal_supply")
                assert getattr(a, attr)
                setattr(a, attr, getattr(a, attr) - 1)
            slot = next(empty)
            source = g.post_context(slot)[1]
            source.owner, source.owner_piece_shape = a, shape
    validate_game(g)
    validate_loaded_game(g)
    return g


class DoubleGreenFinishTests(unittest.TestCase):
    def test_two_moves_fill_four_cities_and_end_the_game(self):
        game = two_claim_fixture()
        rng = game.rng.getstate()
        result = find_tactical_finish(game, max_seconds=2)
        self.assertIsNotNone(result)
        self.assertEqual(result.final_scores, (25, 14, 8))
        self.assertEqual(result.winner_seat, 1)
        self.assertEqual(game.current_full_cities_count, 7)
        self.assertEqual(game.rng.getstate(), rng)
        cities = []
        counts = []
        actor = game.current_player
        for index in result.action_indices:
            action = CODEC.decode(index)
            self.assertIn(action, game.get_legal_actions())
            if isinstance(action, CityInteraction):
                cities.append(
                    green_city_catalogue(game.selected_map.cities)[
                        action.city_interaction_slot - GREEN_CITY_SLOT_START
                    ][0].name
                )
            game.apply_structured_action(action)
            if isinstance(action, CityInteraction):
                counts.append(game.current_full_cities_count)
        self.assertEqual(cities, ["Belgard", "Waren"])
        self.assertEqual(counts, [9, 11])
        self.assertTrue(game.game_end)
        self.assertEqual(game.end_the_game(), [actor])
        self.assertEqual(actor.paid_actions_spent_this_turn, 4)
        validate_loaded_game(game)

    def test_one_action_short_requires_one_legal_grant(self):
        game = two_claim_fixture()
        actor = game.current_player
        game.apply_structured_action(
            next(
                a for a in game.get_legal_actions() if isinstance(a, IncomeInteraction)
            )
        )
        self.assertEqual(actor.actions_remaining, 3)
        self.assertIsNone(find_tactical_finish(game, max_seconds=2))
        actor.bonus_markers.extend(
            BonusMarker(kind, actor) for kind in ("3Actions", "4Actions")
        )
        result = find_tactical_finish(game, max_seconds=2)
        markers = [
            CODEC.decode(index)
            for index in result.action_indices
            if isinstance(CODEC.decode(index), BonusMarkerInteraction)
        ]
        self.assertEqual(len(markers), 1)
        self.assertEqual(len(actor.bonus_markers), 2)

    def test_bounded_and_cancelled_searches_return_no_verified_finish(self):
        game = two_claim_fixture()
        self.assertIsNone(find_tactical_finish(game, max_lines=3, max_seconds=2))
        self.assertIsNone(find_tactical_finish(game, should_stop=lambda: True))
