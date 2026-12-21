from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ai.ai_model import HansaNNOutput
from game.action_codec import ACTION_SPACE_SIZE
from game.persistence import save_game
from game.loaded_state_validation import validate_loaded_game
from training.near_term_win import generate_near_term_win
from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig, TrainingRunError


class NearTermWinTrainingTests(unittest.TestCase):
    def test_normal_collector_can_play_winning_moves_on_all_maps(self):
        cases = (
            (1, 11, 3, 3, (30, 29, 26)),
            (2, 8_000_098, 4, 4, (27, 26, 26, 26)),
            (3, 14_884_596, 3, 4, (29, 26, 26)),
        )
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        with TemporaryDirectory() as directory:
            for map_num, seed, players, capacity, final_scores in cases:
                with self.subTest(map_num=map_num):
                    witness = generate_near_term_win(
                        seed,
                        map_num=map_num,
                        player_count=players,
                        capacity=capacity,
                        max_attempts=1,
                    )
                    if map_num == 3:
                        # The current-rule generator proves the win, while this test also
                        # exercises default collector policy below its stock threshold.
                        # Choose a legal initial stock allocation without changing the board.
                        actor = witness.game.current_player
                        self.assertEqual(
                            (actor.general_stock_squares, actor.general_stock_circles), (8, 2)
                        )
                        actor.personal_supply_squares += actor.general_stock_squares
                        actor.general_stock_squares = 0
                        self.assertTrue(validate_loaded_game(witness.game))
                    start = save_game(witness.game, Path(directory) / f"map-{map_num}.hansa")
                    self.assertEqual(witness.game.current_player.order, 1)
                    trace = witness.action_indices

                    for completed in (True, False) if map_num == 1 else (True,):
                        limit = len(trace) if completed else len(trace) - 1
                        remaining = iter(trace)
                        with patch.object(SelfPlayTrainer, "_build_optimizer"):
                            trainer = SelfPlayTrainer(
                                model=torch.nn.Linear(1, 1),
                                config=TrainingConfig(max_actions=limit),
                            )

                        def choose(_scores, legal, *_args):
                            index = next(remaining)
                            self.assertIn(index, legal)
                            return ActionSelection(index, False, 1, len(legal))

                        # The test supplies a policy, not alternate legality or scoring.
                        with (
                            patch.object(
                                trainer,
                                "_model_outputs",
                                return_value=HansaNNOutput(scores, scores),
                            ),
                            patch.object(trainer, "_select_action", side_effect=choose),
                            patch.object(trainer, "_select_workflow_action", side_effect=choose),
                            patch("training.self_play.record_shadow_policy_metrics"),
                        ):
                            result = trainer.collect_game(start, capture_action_limit=True)

                        self.assertEqual(result.action_trace, trace[:limit])
                        self.assertEqual(result.completed, completed)
                        if completed:
                            self.assertEqual(result.final_scores, final_scores)
                            self.assertEqual(result.winner_indices, (0,))
                            self.assertEqual(result.spent_action_count, 2)
                            self.assertGreater(result.terminal_rewards[0], 0)
                            self.assertEqual(result.terminal_rewards[1:], (0.0,) * (players - 1))
                        else:
                            self.assertEqual(result.winner_indices, ())
                            self.assertEqual(result.decisions, ())
                            with self.assertRaisesRegex(TrainingRunError, "unfinished"):
                                trainer.update_model((result,))
