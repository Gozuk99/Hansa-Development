"""A native mission save must describe one complete physical Base card deck."""

import unittest

from game.game_runner import create_headless_game
from game.invariants import GameInvariantError
from game.loaded_state_validation import validate_loaded_game
from game.persistence import _deserialize_snapshot, _serialize_snapshot
from game.public_seat_facts import public_seat_facts
from map_data.map1 import Map1


class MissionDeckValidationTests(unittest.TestCase):
    def test_all_dealt_and_undealt_cards_round_trip_without_order_dependency(self):
        for seats in (3, 4, 5):
            with self.subTest(seats=seats):
                game = create_headless_game(1, seats, seed=124, use_mission_cards=True)
                # Card identity does not depend on order supplied by an authorized mapping.
                game.players[0].mission_card.reverse()
                restored = _deserialize_snapshot(_serialize_snapshot(game, None))["game"]
                validate_loaded_game(restored)
                self.assertEqual(
                    {frozenset(card) for card in Map1.MISSION_CARDS},
                    {
                        frozenset(card)
                        for card in (
                            [player.mission_card for player in restored.players]
                            + restored.selected_map.mission_cards
                        )
                    },
                )
                self.assertEqual(restored.rng.getstate(), game.rng.getstate())
                self.assertEqual(public_seat_facts(restored), public_seat_facts(game))

    def test_rejects_nonphysical_cards_and_missing_or_duplicate_deck(self):
        for issue in ("repeated_city", "reordered_duplicate", "copy_from_deck", "missing", "fake"):
            with self.subTest(issue=issue):
                game = create_headless_game(1, 3, seed=124, use_mission_cards=True)
                player, other = game.players[:2]
                deck = game.selected_map.mission_cards
                if issue == "repeated_city":
                    player.mission_card = [player.mission_card[0]] * 2 + [player.mission_card[1]]
                elif issue == "reordered_duplicate":
                    player.mission_card = list(reversed(other.mission_card))
                elif issue == "copy_from_deck":
                    player.mission_card = deck[0].copy()
                elif issue == "missing":
                    deck.pop()
                else:
                    player.mission_card = ["Arnheim", "Stendal", "Minden"]
                restored = _deserialize_snapshot(_serialize_snapshot(game, None))["game"]
                with self.assertRaisesRegex(GameInvariantError, "Mission Cards?"):
                    validate_loaded_game(restored)


if __name__ == "__main__":
    unittest.main()
