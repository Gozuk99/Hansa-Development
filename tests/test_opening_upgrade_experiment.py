import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from types import SimpleNamespace

import torch

from ai.ai_model import HansaNNOutput
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import ACTION_SPACE_SIZE
from game.game_config import GameConfiguration, human_players
from game.structured_actions import RouteInteraction
from tools.review_opening_upgrades import review_position
from training.opening_upgrade import (
    OpeningUpgrade,
    credit_opening_upgrades,
    opening_upgrade_attempt,
    opening_upgrade_succeeded,
)
from training.self_play import SelfPlayTrainer, TrainingDecision, assign_reward_to_go
from training.upgrade_practice import upgrade_practice_positions


class FixedScores:
    def __call__(self, features):
        return HansaNNOutput(
            torch.zeros((1, ACTION_SPACE_SIZE)), torch.zeros((1, ACTION_SPACE_SIZE))
        )


def decision(seat, turn):
    return TrainingDecision(
        observation=None,
        legal_action_mask=None,
        action_index=0,
        acting_player_index=seat,
        player_reward_deltas=(0.0, 0.0, 0.0),
        immediate_reward=0.0,
        policy_tier=1,
        epsilon=0.0,
        top_k=1,
        used_epsilon=False,
        model_rank=1,
        legal_action_count=1,
        game_turn_number=turn,
    )


class OpeningUpgradeExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with redirect_stdout(StringIO()):
            [(cls.claim, cls.game)] = upgrade_practice_positions(3, 4, seed=1, count=1)

    def test_points_does_not_qualify_and_round_bound_is_seat_local(self):
        game = deepcopy(self.game)
        action = DEFAULT_ACTION_CODEC.decode(self.claim["action_index"])
        game.round_number = 3
        self.assertIsNone(opening_upgrade_attempt(game, RouteInteraction(action.route_slot, 0)))
        self.assertIsNone(opening_upgrade_attempt(game, RouteInteraction(action.route_slot, 1)))
        event = opening_upgrade_attempt(game, action)
        self.assertIsNotNone(event)
        self.assertFalse(opening_upgrade_succeeded(event, game.current_player))
        player = game.current_player
        with redirect_stdout(StringIO()):
            game.apply_ai_action(self.claim["action_index"])
        self.assertTrue(opening_upgrade_succeeded(event, player))
        self.assertFalse(opening_upgrade_succeeded(event, SimpleNamespace(actions=5)))
        game.round_number = 4
        self.assertIsNone(opening_upgrade_attempt(game, action))

    def test_extra_sequence_credit_goes_only_to_winner_on_real_decision(self):
        decisions = [decision(0, 1), decision(1, 2), decision(0, 4), decision(1, 5)]
        events = {
            0: (2, OpeningUpgrade(0, 2, "A to B", "actions", 2)),
            1: (3, OpeningUpgrade(1, 2, "C to D", "bank", 3)),
        }
        terminal = (150.0, 0.0, 0.0)
        baseline = assign_reward_to_go(decisions, terminal, 0.5)
        self.assertEqual(credit_opening_upgrades(decisions, events, (0,), 25), (events[0][1],))
        treatment = assign_reward_to_go(decisions, terminal, 0.5)
        self.assertEqual(
            [a.reward_to_go - b.reward_to_go for a, b in zip(treatment, baseline)], [12.5, 0, 25, 0]
        )
        self.assertEqual(decisions[2].immediate_reward, 25)
        self.assertEqual(terminal, (150.0, 0.0, 0.0))

    def test_extra_credit_is_off_at_zero_and_skips_missing_winners(self):
        decisions = [decision(0, 1)]
        event = OpeningUpgrade(0, 1, "A to B", "actions", 2)
        original = decisions[0]
        self.assertEqual(credit_opening_upgrades(decisions, {0: (0, event)}, (0,), 0), ())
        self.assertEqual(credit_opening_upgrades(decisions, {0: (0, event)}, (), 25), ())
        self.assertIs(decisions[0], original)

    def test_collector_rejects_bonus_outside_regular_fresh_training_before_loading(self):
        trainer = object.__new__(SelfPlayTrainer)
        for kwargs in (
            {},
            {"restrict_fresh_opening": True, "evaluation": True},
            {"restrict_fresh_opening": True, "saved_practice_rank": 1},
            {"restrict_fresh_opening": True, "map2_practice_first_action": 0},
        ):
            with self.subTest(**kwargs), self.assertRaisesRegex(ValueError, "normal fresh"):
                trainer.collect_game("not-a-real-save", opening_upgrade_bonus=25, **kwargs)

    def test_diagnostic_reports_targets_without_mutating_game(self):
        fresh = GameConfiguration(
            map_num=2, player_count=4, player_controls=human_players(4), seed=124
        ).create_game()
        for game, target, is_fresh in (
            (fresh, "Income", True),
            (self.game, self.claim["upgrade"], False),
        ):
            lines = []
            before = (game.turn_number, game.ai_action_mask())
            review_position(game, FixedScores(), fresh=is_fresh, emit=lines.append)
            self.assertTrue(
                any(
                    target.lower() in line.lower() and "raw policy logit" in line for line in lines
                ),
                lines,
            )
            self.assertEqual(game.turn_number, before[0])
            self.assertEqual(game.ai_action_mask(), before[1])
