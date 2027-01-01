"""A second trader-only Income should not waste the final paid action."""

from copy import deepcopy
from unittest import TestCase, mock

import torch

from ai.ai_model import HansaNNOutput
from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import ACTION_SPACE_SIZE
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.strategic_coach import stocked_income_alternative
from game.structured_actions import IncomeInteraction, PostInteraction
from tests import test_self_play_training as fixtures
from tests.test_strategic_coach import apply, legal, q
from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig


def setup():
    game = create_headless_game(2, 3, seed=124)
    game.round_number, game.turn_number = 2, 4
    p = game.current_player
    p.general_stock_squares += p.personal_supply_squares - 1
    p.personal_supply_squares = 1
    p.personal_supply_circles += p.general_stock_circles
    p.general_stock_circles = 0
    validate_game(game)
    return game


def income(game):
    return next(i for i in legal(game) if isinstance(CODEC.decode(i), IncomeInteraction))


class StockedIncomeTests(TestCase):
    def test_after_income_prefers_legal_progress_but_preserves_merchant_draw(self):
        game = setup()
        apply(game, income(game))
        p = game.current_player
        self.assertGreaterEqual(p.personal_supply_squares + p.personal_supply_circles, 5)
        self.assertEqual(p.actions_remaining, 1)
        idx = stocked_income_alternative(game, legal(game), q, legal)
        self.assertIsNotNone(idx)
        self.assertIsInstance(CODEC.decode(idx), PostInteraction)
        merchant = deepcopy(game)
        merchant.current_player.personal_supply_circles -= 1
        merchant.current_player.general_stock_circles += 1
        validate_game(merchant)
        self.assertIsNone(stocked_income_alternative(merchant, legal(merchant), q, legal))
        apply(game, idx)
        validate_game(game)

    def test_actual_collector_replaces_only_nonexploratory_second_income(self):
        original = setup()
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        for epsilon in (False, True):
            trainer = SelfPlayTrainer(
                model=fixtures.TinyDualHead(),
                config=TrainingConfig(
                    route_planning=True, max_actions=2, disable_move_action=False
                ),
            )
            board = deepcopy(original)
            calls = []

            def choose(_scores, indices, _tier, groups=None, semantic_q_scores=None):
                idx = next(i for i in indices if isinstance(CODEC.decode(i), IncomeInteraction))
                group = next(g for g in groups if idx in g)
                calls.append(idx)
                return ActionSelection(
                    idx, epsilon and len(calls) == 2, 1, len(groups), group, (0.0,) * len(groups)
                )

            with (
                mock.patch("training.self_play.load_game", return_value=board),
                mock.patch.object(
                    trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
                ),
                mock.patch.object(trainer, "_select_action", side_effect=choose),
                mock.patch("training.self_play.select_route_plan", return_value=None),
            ):
                result = trainer.collect_game(
                    fixtures.STATE, evaluation=True, capture_action_limit=True
                )
            self.assertEqual(len(calls), 2)
            self.assertIsInstance(CODEC.decode(result.action_trace[0]), IncomeInteraction)
            if epsilon:
                self.assertIsInstance(CODEC.decode(result.action_trace[1]), IncomeInteraction)
            else:
                self.assertIsInstance(CODEC.decode(result.action_trace[1]), PostInteraction)
                self.assertEqual(result.decisions[-1].adaptive_goal_kind, "StockedIncome")
