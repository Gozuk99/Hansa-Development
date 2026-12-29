"""Independent engine-level tests of the opt-in targeted final placement search."""

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from io import StringIO
import unittest
from unittest.mock import patch

import torch

from ai.observation_encoder import ObservationEncoder
from experiments import search_teacher as search
from experiments.save_search import _HansaBatchAdapter
from experiments.targeted_search_teacher import (
    FinalPlacementPool,
    MovePlacementWitness,
    find_final_placement_preference,
)
from experiments.tests.test_search_teacher import FixedPolicy
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import post_contexts_by_slot, unmasked_action_groups
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.structured_actions import IncomeInteraction, PostInteraction
from game.turn_state import TurnPhase
from training.near_term_win import generate_near_term_win


class TargetedPlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with redirect_stdout(StringIO()):
            generated = generate_near_term_win(124)
        game = generated.game
        player = game.current_player
        contexts = post_contexts_by_slot(game)
        # Two existing traders are placed on the winning route; the third
        # remains a donor. Add a fourth trader from real supply so all four
        # available pickups in Book4 can be exhausted without changing stock.
        for source, destination in ((72, 55), (81, 56)):
            a, b = contexts[source][2], contexts[destination][2]
            b.owner, b.owner_piece_shape = a.owner, a.owner_piece_shape
            a.owner, a.owner_piece_shape = None, None
        source = next(
            i
            for i, (route_slot, _, post) in enumerate(contexts)
            if post.owner is None
            and post.required_shape in (None, "square")
            and route_slot not in (3, 18)
        )
        player.personal_supply_squares -= 1
        contexts[source][2].owner = player
        contexts[source][2].owner_piece_shape = "square"
        validate_game(game)
        for index in (55, 56, 11, source, 55, 56, source):
            if index not in [DEFAULT_ACTION_CODEC.encode(a) for a in game.get_legal_actions()]:
                raise AssertionError("Fixture interaction unexpectedly illegal")
            with redirect_stdout(StringIO()):
                game.apply_ai_action(index)
        validate_game(game)
        cls.game = game

    def fixture(self):
        game = deepcopy(self.game)
        self.assertEqual(game.turn_phase, TurnPhase.MOVE_PIECES)
        self.assertEqual(len(game.current_player.holding_pieces), 1)
        mask = game.ai_action_mask()
        groups = unmasked_action_groups(game, [i for i, flag in enumerate(mask) if flag])
        baseline = next(group for group in groups if 11 in group)
        better = next(group for group in groups if 57 in group)
        model = FixedPolicy(11, 57).eval()
        with torch.no_grad():
            model.bias[274] = 200  # the actual winning-route claim
            model.bias[list(baseline)] = 100
            model.bias[list(better)] = 90
        return game, model, baseline, better

    @staticmethod
    def snapshot(game):
        return (
            ObservationEncoder().build(game).features.numpy().tobytes(),
            tuple(game.ai_action_mask()),
            game.rng.getstate(),
            game.projected_scores(),
            game.turn_number,
        )

    def test_confirmed_new_route_claim_and_source_replay(self):
        game, model, baseline, better = self.fixture()
        before = self.snapshot(game)
        witnesses = []
        real_rollouts = search._rollouts

        def observed_rollouts(*args, **kwargs):
            result = real_rollouts(*args, **kwargs)
            witnesses.append(tuple(frozenset(x) for x in kwargs["claimed_routes"]))
            return result

        with (
            patch.object(search, "_rollouts", side_effect=observed_rollouts),
            redirect_stdout(StringIO()),
        ):
            result = find_final_placement_preference(
                MovePlacementWitness(game, 11, ("audit",)), model, seed=100, max_seconds=30
            )
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.kind, "final_placement")
        self.assertEqual(result.comparisons, 3)
        self.assertEqual(result.preference.baseline, baseline)
        self.assertEqual(result.preference.better, better)
        self.assertEqual(len(witnesses), 4)  # discovery + three fresh pairs
        self.assertTrue(all(18 in claims[1] and 18 not in claims[0] for claims in witnesses))
        self.assertEqual(before, self.snapshot(game))
        alternate, restored = deepcopy(game), deepcopy(game)
        with redirect_stdout(StringIO()):
            alternate.apply_ai_action(57)
            alternate.apply_ai_action(274)
            restored.apply_ai_action(11)
        self.assertTrue(alternate.game_end)
        self.assertEqual(alternate.projected_scores(), (30, 28, 27))
        self.assertFalse(restored.game_end)
        self.assertEqual(restored.projected_scores(), (29, 28, 27))
        validate_game(alternate)
        validate_game(restored)

    def test_no_label_when_restoration_no_longer_q1(self):
        game, model, _baseline, better = self.fixture()
        with torch.no_grad():
            model.bias[list(better)] = 150
        before = self.snapshot(game)
        with patch.object(search, "_rollouts") as rollouts:
            result = find_final_placement_preference(
                MovePlacementWitness(game, 11, ("audit",)), model, seed=100, max_seconds=30
            )
        self.assertEqual(result.status, "placement_q1_changed")
        self.assertIsNone(result.preference)
        rollouts.assert_not_called()
        self.assertEqual(before, self.snapshot(game))

    def test_equivalent_but_nonexact_witness_is_rejected(self):
        game, model, baseline, _better = self.fixture()
        self.assertIn(9, baseline)
        before = self.snapshot(game)
        with patch.object(search, "_rollouts") as rollouts:
            result = find_final_placement_preference(
                MovePlacementWitness(game, 9, ("audit",)), model, seed=100, max_seconds=30
            )
        self.assertEqual(result.status, "placement_not_restoration")
        self.assertIsNone(result.preference)
        rollouts.assert_not_called()
        self.assertEqual(before, self.snapshot(game))

    def test_scoring_improvement_without_claim_receipt_not_taught(self):
        game, model, _baseline, _better = self.fixture()
        before = self.snapshot(game)
        real_rollouts = search._rollouts

        def remove_receipts(*args, **kwargs):
            result = real_rollouts(*args, **kwargs)
            for claims in kwargs["claimed_routes"]:
                claims.clear()
            return result

        with (
            patch.object(search, "_rollouts", side_effect=remove_receipts),
            redirect_stdout(StringIO()),
        ):
            result = find_final_placement_preference(
                MovePlacementWitness(game, 11, ("audit",)), model, seed=100, max_seconds=30
            )
        self.assertEqual(result.status, "placement_no_improvement")
        self.assertIsNone(result.preference)
        self.assertEqual(before, self.snapshot(game))

    def test_pool_deduplicates_and_bounds(self):
        game, _model, _baseline, better = self.fixture()
        pool = FinalPlacementPool(capacity=1)
        contexts = post_contexts_by_slot(game)
        witness = pool.capture(game, 11, (better,), contexts, [])
        self.assertIsNotNone(witness)
        self.assertIsNot(witness.game, game)
        self.assertIsNone(pool.capture(game, 11, (better,), contexts, [witness]))
        pool.add_completed_game([witness, witness])
        pool.add_completed_game([replace(witness, key=("different",))])
        self.assertEqual(pool.drain(), (witness,))
        self.assertEqual(pool.drain(), ())
        # Separate batch: prior witness cannot be applied twice, but newly
        # captured identical tactical situations may be searched again.
        self.assertIsNotNone(pool.capture(game, 11, (better,), contexts, []))
        pool = FinalPlacementPool(capacity=40)
        for i in range(8):
            pool.add_completed_game([replace(witness, key=(i,))])
        self.assertEqual(len(pool.drain()), 5)  # per map/player cell

    def test_fresh_search_respects_round_one_training_policy(self):
        with redirect_stdout(StringIO()):
            game = create_headless_game(1, 4, seed=124)
        adapter = _HansaBatchAdapter(
            torch,
            FixedPolicy().eval(),
            ObservationEncoder(),
            DEFAULT_ACTION_CODEC,
            TurnPhase.ACTIONS,
            2,
        )
        before = adapter.decision(game)
        income = DEFAULT_ACTION_CODEC.encode(IncomeInteraction(0))
        self.assertIn(income, before.legal)
        after = search._policy_state(game, before, False, restrict_fresh_opening=True)
        self.assertNotIn(income, after.legal)
        self.assertEqual(after.mask, before.mask)
        self.assertIn(income, search._policy_state(game, before, False).legal)

        contexts = post_contexts_by_slot(game)
        for _ in range(2):
            action = next(
                a
                for a in game.get_legal_actions()
                if isinstance(a, PostInteraction) and contexts[a.post_slot][2].owner is None
            )
            with redirect_stdout(StringIO()):
                game.apply_ai_action(DEFAULT_ACTION_CODEC.encode(action))
        self.assertEqual(game.current_player.order, 2)
        self.assertEqual(game.round_number, 1)
        before = adapter.decision(game)
        displacements = [
            DEFAULT_ACTION_CODEC.encode(a)
            for a in game.get_legal_actions()
            if isinstance(a, PostInteraction) and contexts[a.post_slot][2].owner is not None
        ]
        self.assertTrue(displacements)
        self.assertTrue(set(displacements).issubset(before.legal))
        after = search._policy_state(game, before, False, restrict_fresh_opening=True)
        self.assertTrue(set(displacements).isdisjoint(after.legal))
        self.assertEqual(after.mask, before.mask)
