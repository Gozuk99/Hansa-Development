"""Avoid redundant trader-only Income when a productive legal alternative exists."""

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

    def test_first_draw_requires_extra_stock_and_no_merchant_or_grant(self):
        from map_data.map_attributes import BonusMarker

        game = setup()
        actor = game.current_player
        actor.general_stock_squares -= 7
        actor.personal_supply_squares += 7
        validate_game(game)
        self.assertEqual(actor.actions_remaining, 2)
        alternative = stocked_income_alternative(game, legal(game), q, legal, repeated=False)
        self.assertIsNotNone(alternative)
        self.assertIsInstance(CODEC.decode(alternative), PostInteraction)
        for kind in ("low_stock", "merchant", "grant"):
            with self.subTest(kind=kind):
                control = deepcopy(game)
                p = control.current_player
                if kind == "low_stock":
                    p.personal_supply_squares -= 3
                    p.general_stock_squares += 3
                elif kind == "merchant":
                    p.personal_supply_circles -= 1
                    p.general_stock_circles += 1
                else:
                    # Conservation: relocate an available marker to this player.
                    pool = control.selected_map.bonus_marker_pool
                    marker = next(x for x in pool if x in ("3Actions", "4Actions"))
                    pool.remove(marker)
                    p.bonus_markers.append(BonusMarker(marker))
                validate_game(control)
                self.assertIsNone(
                    stocked_income_alternative(control, legal(control), q, legal, repeated=False)
                )
        apply(game, alternative)
        validate_game(game)

    def test_stocked_first_draw_preserves_exchange_combo(self):
        from tests.test_promo_exchange_coach import fixture

        game = fixture(2, 3, ("4Actions",))
        p = game.current_player
        p.personal_supply_squares += p.general_stock_squares - 1
        p.general_stock_squares = 1
        p.personal_supply_circles += p.general_stock_circles
        p.general_stock_circles = 0
        validate_game(game)
        self.assertGreaterEqual(p.personal_supply_squares, 6)
        self.assertIn(income(game), legal(game))
        self.assertIsNone(
            stocked_income_alternative(game, legal(game), q, legal, repeated=False)
        )

    def test_actual_collector_first_draw_preserves_epsilon(self):
        original = setup()
        p = original.current_player
        p.general_stock_squares -= 7
        p.personal_supply_squares += 7
        validate_game(original)
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        for epsilon in (False, True):
            trainer = SelfPlayTrainer(
                model=fixtures.TinyDualHead(),
                config=TrainingConfig(
                    route_planning=True, max_actions=1, disable_move_action=False
                ),
            )

            def choose(_scores, indices, _tier, groups=None, semantic_q_scores=None):
                idx = next(i for i in indices if isinstance(CODEC.decode(i), IncomeInteraction))
                group = next(g for g in groups if idx in g)
                return ActionSelection(idx, epsilon, 1, len(groups), group, (0.0,) * len(groups))

            with (
                mock.patch("training.self_play.load_game", return_value=deepcopy(original)),
                mock.patch.object(
                    trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
                ),
                mock.patch.object(trainer, "_select_action", side_effect=choose),
                mock.patch("training.self_play.select_route_plan", return_value=None),
            ):
                result = trainer.collect_game(
                    fixtures.STATE, evaluation=True, capture_action_limit=True
                )
            if epsilon:
                self.assertIsInstance(CODEC.decode(result.action_trace[0]), IncomeInteraction)
            else:
                self.assertIsInstance(CODEC.decode(result.action_trace[0]), PostInteraction)
                self.assertEqual(result.decisions[0].adaptive_goal_kind, "StockedIncome")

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
