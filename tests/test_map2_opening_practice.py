from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ai.ai_model import device
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import ACTION_SPACE_SIZE
from game.game_config import GameConfiguration, human_players
from game.game_runner import select_progress_action
from game.persistence import load_game, save_game
from game.structured_actions import IncomeInteraction
from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig, TrainingRunError


class FrozenOpeningQ(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.zeros(ACTION_SPACE_SIZE, device=device))

    def forward(self, observations):
        return self.scores.expand(len(observations), -1)


class Map2OpeningPracticeTests(unittest.TestCase):
    income = DEFAULT_ACTION_CODEC.encode(IncomeInteraction(0))

    def start(self, map_num=2):
        return GameConfiguration(
            map_num=map_num,
            player_count=4,
            player_controls=human_players(4),
            randomize_starting_bonus_marker_locations=True,
            seed=711001,
        ).create_game()

    def test_paired_openings_only_update_after_both_finish(self):
        trainer = SelfPlayTrainer(FrozenOpeningQ(), TrainingConfig(max_actions=1000))
        initial_weights = trainer.model.scores.detach().clone()
        initial_rng = trainer.rng.getstate()
        games = []
        with TemporaryDirectory() as directory:
            path = save_game(self.start(), Path(directory) / "opening.hansa")
            for opening in (self.income, 0):
                trainer.rng.setstate(initial_rng)
                game = load_game(path, restore_ai_model=False)
                rng = Random(991)

                def finish(scores, legal, _tier, groups=None, semantic_q_scores=None):
                    groups = groups or tuple((index,) for index in legal)
                    values = (
                        trainer._group_mean_scores(scores, groups)
                        if semantic_q_scores is None
                        else semantic_q_scores
                    )
                    action = select_progress_action(game, legal, rng)
                    position, group = next(
                        (i, group) for i, group in enumerate(groups) if action in group
                    )
                    return ActionSelection(
                        action,
                        False,
                        trainer._model_rank(values, position),
                        len(groups),
                        group,
                        values,
                    )

                with (
                    patch("training.self_play.load_game", return_value=game),
                    patch.object(trainer, "_select_action", side_effect=finish),
                ):
                    result = trainer.collect_game(path, map2_practice_first_action=opening)

                self.assertTrue(result.completed)
                first, *rest = result.decisions
                self.assertEqual((result.action_trace[0], first.action_index), (opening, opening))
                self.assertTrue(first.forced_map2_opening)
                self.assertTrue(first.receives_terminal_credit)
                self.assertTrue(first.legal_action_mask[self.income] and first.legal_action_mask[0])
                self.assertFalse(any(row.forced_map2_opening for row in rest))
                self.assertEqual(
                    {i for i, reward in enumerate(result.terminal_rewards) if reward > 0},
                    set(result.winner_indices),
                )
                games.append(result)

            trainer.config = TrainingConfig(max_actions=1)
            unfinished = trainer.collect_game(path, map2_practice_first_action=self.income)

        income, placement = games
        self.assertEqual(income.seat_tiers, placement.seat_tiers)
        self.assertTrue(
            torch.equal(income.decisions[0].observation, placement.decisions[0].observation)
        )
        self.assertTrue(
            torch.equal(
                income.decisions[0].legal_action_mask, placement.decisions[0].legal_action_mask
            )
        )
        self.assertFalse(unfinished.completed)
        self.assertEqual(unfinished.action_trace, (self.income,))
        self.assertEqual(unfinished.decisions, ())
        with self.assertRaisesRegex(TrainingRunError, "unfinished"):
            trainer.update_model((income, unfinished))
        self.assertTrue(torch.equal(trainer.model.scores, initial_weights))
        self.assertEqual(trainer.progress.training_updates, 0)
        self.assertEqual(
            sum(trainer.progress.tier_top_k_selections.values()),
            sum(len(game.decisions) - 1 for game in games),
        )
        trainer.update_model(tuple(games))
        self.assertFalse(torch.equal(trainer.model.scores, initial_weights))

    def test_default_and_evaluation_keep_normal_policy(self):
        trainer = SelfPlayTrainer(FrozenOpeningQ(), TrainingConfig(max_actions=1))
        for evaluation in (False, True):
            with (
                self.subTest(evaluation=evaluation),
                patch("training.self_play.load_game", return_value=self.start()),
                patch.object(trainer, "_select_action", wraps=trainer._select_action) as select,
            ):
                result = trainer.collect_game(
                    "in-memory", evaluation=evaluation, capture_action_limit=evaluation
                )
                select.assert_called_once()
                self.assertFalse(result.completed)
                if evaluation:
                    self.assertFalse(result.decisions[0].forced_map2_opening)

    def test_rejects_evaluation_wrong_map_or_illegal_action(self):
        trainer = SelfPlayTrainer(FrozenOpeningQ())
        with self.assertRaisesRegex(ValueError, "not allowed in evaluation"):
            trainer.collect_game(
                "in-memory", evaluation=True, map2_practice_first_action=self.income
            )
        with patch("training.self_play.load_game", return_value=self.start(map_num=1)):
            with self.assertRaisesRegex(ValueError, "four-player Map 2"):
                trainer.collect_game("in-memory", map2_practice_first_action=self.income)
        with patch("training.self_play.load_game", return_value=self.start()):
            with self.assertRaisesRegex(ValueError, "not legal"):
                trainer.collect_game("in-memory", map2_practice_first_action=-1)
