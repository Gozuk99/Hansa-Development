"""The playing coach must execute verified same-turn marker finishes."""

from copy import deepcopy
from unittest import TestCase, mock

from game.marker_terminal_planning import marker_finish_plan, possible_marker_finish
from game.route_planning import step_matches
from tests.test_tactical_marker_exhaustion import fixture


def legal(board):
    return tuple(i for i, allowed in enumerate(board.ai_action_mask()) if allowed)


class MarkerTerminalPlanningTests(TestCase):
    def test_all_map_player_combinations_and_held_or_new_grants(self):
        for map_num in (1, 2, 3):
            for players in (3, 4, 5):
                for kinds, held, remaining in (
                    (("4Actions", "SwapOffice", "PlaceAdjacent"), None, 2),
                    (("3Actions", "3Actions", "PlaceAdjacent"), None, 2),
                    (("Move3", "SwapOffice", "PlaceAdjacent"), "3Actions", 1),
                    (("Move3", "SwapOffice", "PlaceAdjacent"), "4Actions", 2),
                ):
                    with self.subTest(map_num=map_num, players=players, kinds=kinds, held=held):
                        game, _ = fixture(map_num, players, kinds, held=held, remaining=remaining)
                        self.assertTrue(possible_marker_finish(game))
                        before = game.projected_scores()
                        steps = marker_finish_plan(game, legal(game), legal, max_seconds=3)
                        self.assertTrue(steps)
                        self.assertEqual(game.projected_scores(), before)
                        self.assertFalse(game.game_end)
                        replay = deepcopy(game)
                        for step in steps:
                            self.assertTrue(step_matches(replay, step, legal(replay)))
                            replay.apply_ai_action(step.action_index)
                        self.assertTrue(replay.game_end)
                        self.assertTrue(replay.bonus_pool_exhausted_during_claim)
                        self.assertEqual(replay.end_the_game(), [replay.players[0]])
                        hidden = deepcopy(game)
                        hidden.selected_map.bonus_marker_pool.reverse()
                        self.assertEqual(
                            marker_finish_plan(hidden, legal(hidden), legal, max_seconds=3), steps
                        )
                        # A blocked policy step is never silently bypassed.
                        blocked = steps[-1].action_index
                        self.assertEqual(
                            marker_finish_plan(
                                game,
                                legal(game),
                                lambda b: tuple(i for i in legal(b) if i != blocked),
                                max_seconds=3,
                            ),
                            (),
                        )

    def test_no_losing_finish(self):
        game, _ = fixture(1, 3, ("3Actions", "3Actions", "PlaceAdjacent"), losing=True)
        self.assertEqual(marker_finish_plan(game, legal(game), legal), ())

    def test_real_collector_overrides_model_once_and_executes_proof(self):
        import torch

        from ai.ai_model import HansaNNOutput
        from game.action_schema import ACTION_SPACE_SIZE
        from tests import test_self_play_training as fixtures
        from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig

        game, _ = fixture(3, 5, ("4Actions", "SwapOffice", "PlaceAdjacent"))
        proof = marker_finish_plan(game, legal(game), legal)
        self.assertTrue(proof)
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        for epsilon in (False, True):
            with self.subTest(epsilon=epsilon):
                trainer = SelfPlayTrainer(
                    model=fixtures.TinyDualHead(),
                    config=TrainingConfig(
                        route_planning=True,
                        max_actions=1 if epsilon else len(proof),
                        disable_move_action=False,
                    ),
                )
                calls = []

                def choose(_scores, indices, _tier, groups=None, semantic_q_scores=None):
                    group = next(g for g in groups if proof[0].action_index not in g)
                    calls.append(group[0])
                    return ActionSelection(
                        group[0], epsilon, 1, len(groups), group, (0.0,) * len(groups)
                    )

                with (
                    mock.patch("training.self_play.load_game", return_value=deepcopy(game)),
                    mock.patch.object(
                        trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
                    ),
                    mock.patch.object(trainer, "_select_action", side_effect=choose),
                    mock.patch.object(trainer.optimizer, "step") as optimizer_step,
                ):
                    result = trainer.collect_game(
                        fixtures.STATE, evaluation=True, capture_action_limit=True
                    )
                optimizer_step.assert_not_called()
                self.assertEqual(len(calls), 1)
                self.assertEqual(result.route_plans_committed, int(not epsilon))
                self.assertEqual(result.route_plans_converted, int(not epsilon))
                self.assertEqual(result.route_plans_aborted, 0)
                if not epsilon:
                    self.assertTrue(result.completed)
                    self.assertEqual(result.action_trace, tuple(s.action_index for s in proof))
                    self.assertTrue(all(row.route_planned for row in result.decisions))
                else:
                    self.assertFalse(any(row.route_planned for row in result.decisions))
