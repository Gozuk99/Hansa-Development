from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC
from game.persistence import load_game, save_game
from game.structured_actions import IncomeInteraction, RouteInteraction
from game.turn_state import TurnPhase
from training.near_term_win import generate_near_term_win
from training.targeted_state_generator import StateGenerationError


class NearTermWinTests(unittest.TestCase):
    def test_deterministic_saved_pre_move_position_and_two_paid_action_win(self):
        fixture = generate_near_term_win(14_000_042, max_attempts=2)
        repeated = generate_near_term_win(14_000_042, max_attempts=2)
        self.assertEqual(repeated.action_indices, fixture.action_indices)
        self.assertEqual(repeated.target_route_slot, fixture.target_route_slot)
        self.assertEqual(fixture.game.turn_phase, TurnPhase.ACTIONS)
        self.assertFalse(fixture.game.game_end)

        with TemporaryDirectory() as directory:
            game = load_game(save_game(fixture.game, Path(directory) / "witness.hansa"))

        actor = game.current_player
        target = game.selected_map.routes[fixture.target_route_slot]
        actor.messages_enabled = False
        self.assertEqual([p.score for p in game.players], [19, 19, 19])
        self.assertEqual(actor.actions_remaining, 2)
        self.assertEqual(actor.book, 4)
        self.assertEqual(len(target.posts), 2)  # Useful partial Move, not maximum utilization.
        self.assertFalse(target.is_controlled_by(actor))

        alternate = deepcopy(game)
        income = next(a for a in alternate.get_legal_actions() if isinstance(a, IncomeInteraction))
        alternate.apply_structured_action(income)
        self.assertFalse(alternate.game_end)
        self.assertEqual(alternate.current_player.actions_remaining, 1)

        for index in fixture.action_indices[:-1]:
            action = DEFAULT_ACTION_CODEC.decode(index)
            self.assertIn(action, game.get_legal_actions())
            game.apply_structured_action(action)
            self.assertFalse(game.game_end)
        self.assertTrue(target.is_controlled_by(actor))
        self.assertEqual(actor.paid_move_actions_spent_this_turn, 1)
        claim = DEFAULT_ACTION_CODEC.decode(fixture.action_indices[-1])
        self.assertEqual(claim, RouteInteraction(fixture.target_route_slot, 0))
        self.assertIn(claim, game.get_legal_actions())
        game.apply_structured_action(claim)
        self.assertTrue(game.game_end)
        self.assertEqual(actor.paid_actions_spent_this_turn, 2)
        self.assertEqual(actor.score, 20)
        self.assertFalse(game.bonus_pool_exhausted_during_claim)
        self.assertLess(game.current_full_cities_count, game.selected_map.max_full_cities)
        self.assertEqual(game.end_the_game(), [actor])

    def test_bounded_witnesses_vary_route_seat_capacity_and_player_count(self):
        cases = (
            (56, 3, 2, 6, 2, 1),
            (11, 3, 3, 8, 3, 1),
            (17, 4, 4, 27, 2, 3),
            (20, 5, 4, 33, 3, 3),
        )
        for seed, players, capacity, route_slot, pieces, seat in cases:
            with self.subTest(seed=seed, players=players, capacity=capacity):
                witness = generate_near_term_win(
                    seed, capacity=capacity, player_count=players, max_attempts=1
                )
                game = witness.game
                self.assertEqual(len(game.players), players)
                self.assertEqual([player.score for player in game.players], [19] * players)
                self.assertEqual(game.current_player_index + 1, seat)
                self.assertEqual(game.current_player.book, capacity)
                self.assertEqual(witness.target_route_slot, route_slot)
                self.assertEqual(len(game.selected_map.routes[route_slot].posts), pieces)
                self.assertFalse(game.game_end)
                self.assertEqual(len(witness.action_indices), pieces * 2 + 1)

                replay = deepcopy(game)
                actor = replay.current_player
                actor.messages_enabled = False
                for index in witness.action_indices:
                    action = DEFAULT_ACTION_CODEC.decode(index)
                    self.assertIn(action, replay.get_legal_actions())
                    replay.apply_structured_action(action)
                self.assertTrue(replay.game_end)
                self.assertEqual(replay.end_the_game(), [actor])
                self.assertEqual(actor.paid_actions_spent_this_turn, 2)

    def test_failed_bounded_search_does_not_emit_an_unverified_position(self):
        with self.assertRaisesRegex(StateGenerationError, "within 1 attempts"):
            generate_near_term_win(0, capacity=2, max_attempts=1)
        with self.assertRaisesRegex(ValueError, "capacity"):
            generate_near_term_win(0, capacity=1)
        with self.assertRaisesRegex(ValueError, "player_count"):
            generate_near_term_win(0, player_count=2)


if __name__ == "__main__":
    unittest.main()
