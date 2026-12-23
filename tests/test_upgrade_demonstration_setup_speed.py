"""Guard the semantics of the setup-only fast path."""

from copy import deepcopy
from itertools import product
from random import Random
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_validation import state_fingerprint
from game.game_info import Game
from game.structured_actions import IncomeInteraction, PostInteraction, RouteInteraction
from training.targeted_state_generator import StateGenerationError
from training.upgrade_demonstrations import _income, _record


class UpgradeDemonstrationSetupTests(unittest.TestCase):
    def test_record_uses_one_authoritative_legal_scan(self):
        game = Game(1, 3, seed=31, interactive_errors=False)
        expected = deepcopy(game)
        legal = game.get_legal_actions()
        action = next(a for a in legal if isinstance(a, PostInteraction))
        actor = game.active_player
        expected.apply_structured_action(action)
        original = game.get_legal_actions
        calls = []

        def count():
            calls.append(True)
            return original()

        game.get_legal_actions = count
        records = []
        _record(game, action, records, actor, True)
        self.assertEqual(len(calls), 1)
        del game.get_legal_actions
        self.assertEqual(records, [(actor, DEFAULT_ACTION_CODEC.encode(action), True)])
        self.assertEqual(state_fingerprint(expected), state_fingerprint(game))
        before = state_fingerprint(game)
        with self.assertRaises(StateGenerationError):
            _record(game, RouteInteraction(0, 0), records, actor, True)
        self.assertEqual(len(records), 1)
        self.assertEqual(state_fingerprint(game), before)

    def test_income_ranking_matches_historical_deepcopy_reference(self):
        for map_num, player_count in product((1, 2, 3), (3, 4, 5)):
            game = Game(map_num, player_count, seed=42, interactive_errors=False)
            # Advance exactly one opening round using legal placements.
            for _ in range(30):
                if game.round_number >= 2:
                    break
                legal = game.get_legal_actions()
                choice = next(
                    a
                    for a in legal
                    if isinstance(a, PostInteraction)
                    and game.post_context(a.post_slot)[1].owner is None
                )
                game.apply_structured_action(choice)
            self.assertEqual(game.round_number, 2)
            legal = game.get_legal_actions()
            choices = [a for a in legal if isinstance(a, IncomeInteraction)]
            self.assertTrue(choices)
            for desired_shape in ("square", "circle"):
                with self.subTest(map=map_num, players=player_count, shape=desired_shape):
                    old_rng, new_rng = Random(19), Random(19)
                    scores = []
                    before = state_fingerprint(game)
                    for a in choices:
                        trial = deepcopy(game)
                        p = trial.current_player
                        total = p.personal_supply_squares + p.personal_supply_circles
                        desired = getattr(p, f"personal_supply_{desired_shape}s")
                        trial.apply_structured_action(a)
                        gain = p.personal_supply_squares + p.personal_supply_circles - total
                        wanted = getattr(p, f"personal_supply_{desired_shape}s") - desired
                        scores.append((gain, wanted, old_rng.random(), a))
                    expected = max(scores, key=lambda item: item[:3])[3]
                    self.assertEqual(_income(game, legal, desired_shape, new_rng), expected)
                    self.assertEqual(new_rng.getstate(), old_rng.getstate())
                    self.assertEqual(state_fingerprint(game), before)


if __name__ == "__main__":
    unittest.main()
