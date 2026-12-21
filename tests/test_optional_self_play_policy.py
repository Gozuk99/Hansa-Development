from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from ai.ai_model import HansaNNOutput
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import ACTION_SPACE_SIZE, GREEN_CITY_SLOT_START, INCOME
from game.game_info import GREEN_CITY_SKIP_INDEX, apply_replay_action
from game.game_runner import create_headless_game, replay_game
from game.structured_actions import CityInteraction
from notation.export_base import _public_outcome
from tests.test_htn_permanent_markers import play_fixture
from tests.test_self_play_training import TinyDualHead
from tools.run_curriculum_training import main, parse_args
from training.self_play import (
    ActionSelection,
    SelfPlayTrainer,
    TrainingConfig,
    apply_full_income_square_green_city_policy,
)

from tests.htn_fixtures import rules_of


class OptionalSelfPlayPolicyTests(unittest.TestCase):
    def test_cli_opt_in_and_default_checkpoint_guard(self):
        self.assertFalse(parse_args([]).full_income_square_green_city)
        self.assertTrue(
            parse_args(["--full-income-square-green-city"]).full_income_square_green_city
        )
        with self.assertRaisesRegex(SystemExit, "requires a separate run"):
            main(["--full-income-square-green-city"])

    def test_paid_income_filters_partials_but_not_tribute(self):
        game = create_headless_game(2, 3, seed=124)
        player = game.current_player
        player.general_stock_squares = 1
        player.general_stock_circles = 2
        raw = torch.tensor(game.ai_action_mask(), dtype=torch.bool)
        policy = raw.clone()
        self.assertFalse(apply_full_income_square_green_city_policy(game, policy))
        self.assertTrue(raw[INCOME.start])
        self.assertFalse(policy[INCOME.start])
        self.assertTrue(policy[INCOME.start + 2])
        game.pending_tribute_income_owners = [player]
        raw = torch.tensor(game.ai_action_mask(), dtype=torch.bool)
        policy = raw.clone()
        self.assertFalse(apply_full_income_square_green_city_policy(game, policy))
        self.assertTrue(torch.equal(policy, raw))

    def green_position(self):
        game = create_headless_game(2, 3, seed=124)
        game.waiting_for_bm_green_city = True
        return game

    def test_square_remains_and_merchant_mask_is_only_a_policy(self):
        game = self.green_position()
        square, merchant = (
            DEFAULT_ACTION_CODEC.encode(CityInteraction(GREEN_CITY_SLOT_START + slot))
            for slot in range(2)
        )
        raw = torch.tensor(game.ai_action_mask(), dtype=torch.bool)
        policy = raw.clone()
        self.assertFalse(apply_full_income_square_green_city_policy(game, policy))
        self.assertTrue(policy[square])
        self.assertTrue(raw[merchant])
        self.assertFalse(policy[merchant])
        self.assertFalse(policy[GREEN_CITY_SKIP_INDEX])

    def test_circle_only_uses_one_capped_transition_without_a_model_decision(self):
        game = self.green_position()
        player = game.current_player
        player.general_stock_squares += player.personal_supply_squares
        player.personal_supply_squares = 0
        trainer = SelfPlayTrainer(
            model=TinyDualHead(),
            config=TrainingConfig(max_actions=1, full_income_square_green_city=True),
        )
        with (
            patch("training.self_play.load_game", return_value=deepcopy(game)),
            patch.object(trainer, "_model_outputs", side_effect=AssertionError("not a model move")),
        ):
            trace = trainer.collect_game("unused")
        self.assertEqual(trace.action_trace, (GREEN_CITY_SKIP_INDEX,))
        self.assertEqual(trace.completion_reason, "action_limit")
        self.assertEqual(trace.decisions, ())
        apply_replay_action(game, trace.action_trace[0])
        self.assertFalse(game.waiting_for_bm_green_city)

    def test_skip_can_finish_on_the_last_allowed_interaction(self):
        game = self.green_position()
        player = game.current_player
        player.general_stock_squares += player.personal_supply_squares
        player.personal_supply_squares = 0
        player.score = 20
        game.check_for_game_end()
        self.assertTrue(game.game_end_pending_immediate_resolution)
        trainer = SelfPlayTrainer(
            model=TinyDualHead(),
            config=TrainingConfig(max_actions=1, full_income_square_green_city=True),
        )
        with (
            patch("training.self_play.load_game", return_value=deepcopy(game)),
            patch.object(trainer, "_model_outputs", side_effect=AssertionError("not a model move")),
        ):
            trace = trainer.collect_game("unused")
        self.assertEqual(trace.action_trace, (GREEN_CITY_SKIP_INDEX,))
        self.assertTrue(trace.completed)
        self.assertEqual(trace.completion_reason, "20_points")
        self.assertEqual(trace.decisions, ())

    def test_fixed_evaluation_never_uses_the_opt_in_policy(self):
        game = self.green_position()
        action = DEFAULT_ACTION_CODEC.encode(CityInteraction(GREEN_CITY_SLOT_START + 1))
        self.assertTrue(game.ai_action_mask()[action])
        trainer = SelfPlayTrainer(
            model=TinyDualHead(),
            config=TrainingConfig(max_actions=1, full_income_square_green_city=True),
        )
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        selected = ActionSelection(action, False, 1, int(sum(game.ai_action_mask())))
        with (
            patch("training.self_play.load_game", return_value=deepcopy(game)),
            patch.object(trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)),
            patch.object(trainer, "_select_action", return_value=selected),
            patch(
                "training.self_play.apply_full_income_square_green_city_policy",
                side_effect=AssertionError("policy in fixed evaluation"),
            ),
        ):
            trace = trainer.collect_game("unused", evaluation=True, capture_action_limit=True)
        self.assertEqual(trace.action_trace, (action,))

    def test_self_play_trace_replayer_accepts_scoped_skip(self):
        record, expected, _ = play_fixture("ClaimGreenCity", skip_green=True)
        restored = replay_game(
            record.action_trace, record.map_num, record.num_players, record.seed, **rules_of(record)
        )
        self.assertTrue(restored.game_end)
        self.assertEqual(_public_outcome(restored), _public_outcome(expected))
