"""Safety tests for verified first-setup teaching."""

from copy import deepcopy
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import torch

from experiments import search_teacher as search
from experiments.setup_search_teacher import (
    SetupWitness,
    SetupWitnessPool,
    _confirmed_setup,
    find_setup_preference,
)
from game.action_groups import unmasked_action_groups
from game.action_schema import ACTION_SPACE_SIZE
from game.turn_state import TurnPhase
from training.upgrade_demonstrations import generate_upgrade_demonstration


class FixedPolicy(torch.nn.Module):
    def __init__(self, good, rival):
        super().__init__()
        self.register_buffer("bias", torch.zeros(ACTION_SPACE_SIZE))
        self.bias[list(good)] = 10
        self.bias[list(rival)] = 20

    def forward_q(self, observations):
        return self.bias.expand(len(observations), -1)


def witness_board():
    demo = generate_upgrade_demonstration(1, 3, 7_920_000_000_000, "fresh", "Actions", "place")
    board = deepcopy(demo.start_game)
    setups = []
    for i, (actor, action, teach) in enumerate(demo.collector_actions):
        if teach and actor == demo.actor_index and board.turn_phase is TurnPhase.ACTIONS:
            if i == len(demo.collector_actions) - 1:
                turn = board.turn_number
            else:
                setups.append((board.turn_number, deepcopy(board), action))
        board.apply_ai_action(action)
    _, board, action = next(item for item in setups if item[0] == turn)
    return SetupWitness(board, action, demo.ability, demo.track_after)


class VerifiedSetupTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_guard_level_and_other_ability(self):
        baseline = search.TurnOutcome(10, 0, (1, 3, 2, 0, 1), False, False)
        better = replace(baseline, upgrades=(2, 3, 2, 0, 1))
        # Actions values duplicate 3, but the second track box is real progress.
        self.assertTrue(_confirmed_setup(baseline, baseline, better, baseline, "Actions", 2))
        self.assertFalse(_confirmed_setup(baseline, baseline, better, better, "Actions", 2))
        other_upgrade = replace(baseline, upgrades=(1, 5, 2, 0, 1))
        self.assertFalse(_confirmed_setup(baseline, baseline, better, other_upgrade, "Actions", 2))
        bank_better = replace(baseline, upgrades=(1, 5, 2, 0, 1))
        self.assertTrue(_confirmed_setup(baseline, baseline, bank_better, baseline, "Bank", 1))
        self.assertFalse(_confirmed_setup(baseline, baseline, baseline, baseline, "Bank", 1))

    def test_guard_resource_and_temporary_tradeoff(self):
        baseline = search.TurnOutcome(
            10,
            0,
            (1, 3, 2, 0, 1),
            False,
            False,
            reusable_merchants=2,
            unused_markers=("SwapOffice",),
            opponent_vp=(8, 9),
        )
        better = replace(baseline, upgrades=(2, 3, 2, 0, 1))
        self.assertFalse(
            _confirmed_setup(
                baseline, baseline, replace(better, reusable_merchants=1), baseline, "Actions", 2
            )
        )
        self.assertFalse(
            _confirmed_setup(
                replace(baseline, unused_markers=()), baseline, better, baseline, "Actions", 2
            )
        )
        self.assertFalse(
            _confirmed_setup(replace(baseline, margin=-1), baseline, better, baseline, "Actions", 2)
        )
        investment = replace(better, margin=-1, opponent_vp=(8, 10))
        paid_off = replace(better, score=12, margin=2)
        self.assertTrue(_confirmed_setup(investment, baseline, paid_off, baseline, "Actions", 2))
        self.assertFalse(_confirmed_setup(investment, baseline, better, baseline, "Actions", 2))

    def test_terminal_losing_or_already_winning_rival_cannot_label(self):
        baseline = search.TurnOutcome(10, 0, (1, 3, 2, 0, 1), False, False)
        better = replace(baseline, upgrades=(2, 3, 2, 0, 1))
        loss = replace(better, terminal=True, won=False)
        win = replace(better, terminal=True, won=True)
        self.assertFalse(_confirmed_setup(baseline, baseline, loss, baseline, "Actions", 2))
        self.assertTrue(_confirmed_setup(win, baseline, win, baseline, "Actions", 2))
        rival_win = replace(baseline, terminal=True, won=True)
        self.assertFalse(_confirmed_setup(win, rival_win, win, rival_win, "Actions", 2))

    def test_actual_setup_root_groups_and_three_paired_confirmations(self):
        witness = witness_board()
        game = witness.game
        legal = tuple(i for i, enabled in enumerate(game.ai_action_mask()) if enabled)
        groups = unmasked_action_groups(game, legal)
        intended = next(group for group in groups if witness.intended_action in group)
        rival = next(group for group in groups if group != intended)
        model = FixedPolicy(intended, rival).eval()
        initial = (game.ai_action_mask(), game.projected_scores(), game.rng.getstate())
        baseline = search.TurnOutcome(10, 0, (0, 3, 2, 0, 0), False, False)
        better = replace(baseline, upgrades=(1, 3, 2, 0, 0))
        seeds = []

        def rollouts(*args, **kwargs):
            actions = args[3]
            self.assertIn(actions[0], rival)
            self.assertIn(actions[1], intended)
            self.assertTrue(kwargs["next_turn"])
            self.assertEqual(kwargs["greedy"], not seeds)
            seeds.append(args[4])
            kwargs["first_turn_outcomes"][:] = [baseline, better]
            return [baseline, better], 10

        with patch.object(search, "_rollouts", side_effect=rollouts):
            result = find_setup_preference(witness, model, seed=2)
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.kind, "verified_setup")
        self.assertEqual(result.comparisons, 3)
        self.assertEqual(result.interactions, 30)
        self.assertEqual(len(set(seeds)), 3)
        self.assertEqual(result.preference.better, intended)
        self.assertEqual(result.preference.baseline, rival)
        self.assertEqual(
            initial, (game.ai_action_mask(), game.projected_scores(), game.rng.getstate())
        )

        # Even two successful confirmations cannot override a third adverse or
        # unfinished outcome.
        for incomplete in (False, True):
            seeds.clear()

            def reject_third(*args, **kwargs):
                outcomes, interactions = rollouts(*args, **kwargs)
                if len(seeds) == 3:
                    outcomes = [baseline, None if incomplete else baseline]
                return outcomes, interactions

            with patch.object(search, "_rollouts", side_effect=reject_third):
                result = find_setup_preference(witness, model, seed=2)
            self.assertIsNone(result.preference)
            self.assertEqual(
                result.status, "setup_incomplete" if incomplete else "setup_unconfirmed"
            )

    def test_pool_bounded_dedup_pending_and_detachment(self):
        witness = witness_board()
        pool = SetupWitnessPool(2)
        pending = pool.capture(
            witness.game, witness.intended_action, witness.ability, witness.target_track_index
        )
        self.assertIsNotNone(pending)
        self.assertIsNot(pending.game, witness.game)
        self.assertEqual(pool.drain(), ())  # a pending game was not committed
        self.assertIs(
            pool.capture(
                witness.game,
                witness.intended_action,
                witness.ability,
                witness.target_track_index,
                pending,
            ),
            pending,
        )
        pool.add_completed_game(pending)
        pool.add_completed_game(pending)
        self.assertIsNone(
            pool.capture(
                witness.game, witness.intended_action, witness.ability, witness.target_track_index
            )
        )
        self.assertEqual(pool.drain(), (pending,))
        self.assertEqual(pool.drain(), ())
        self.assertEqual(pool.capture_errors, 0)
        self.assertIsNone(
            SetupWitnessPool(0).capture(
                witness.game, witness.intended_action, witness.ability, witness.target_track_index
            )
        )

    def test_invalid_setup_cannot_teach(self):
        witness = witness_board()
        model = FixedPolicy((0,), (1,)).eval()
        with patch.object(search, "_rollouts") as rollout:
            result = find_setup_preference(replace(witness, target_track_index=99), model, seed=2)
        self.assertEqual(result.status, "setup_unsupported")
        rollout.assert_not_called()
