"""First-capacity improvement: legal proof, public information, narrow eligibility."""

from copy import deepcopy
import pickle
from unittest import TestCase, mock

from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.route_planning import step_matches
from game.strategic_coach import action_route, first_actions_plan
from tests.test_adaptive_route_candidates import put, raw_legal
from tests.test_strategic_coach import apply, q


def fixture(map_num, count, holes):
    game = create_headless_game(map_num, count, seed=124)
    game.turn_number, game.round_number = count + 1, 2
    target = next(
        i
        for i, route in enumerate(game.selected_map.routes)
        if action_route(route)
        and route.region is None
        and all(post.required_shape is None for post in route.posts)
    )
    route = game.selected_map.routes[target]
    for j in range(len(route.posts) - holes):
        put(game, target, j)
    if holes == 2:
        donors = [
            i
            for i, r in enumerate(game.selected_map.routes)
            if i != target
            and r.region is None
            and len(r.posts) >= 3
            and not r.bonus_marker
            and not r.permanent_bonus_marker
            and r.posts[0].required_shape is None
        ][:2]
        for i in donors:
            put(game, i)
    validate_game(game)
    return game, target


class FirstActionsPlanTests(TestCase):
    def test_all_nine_cells_place_and_move_claim(self):
        for map_num in (1, 2, 3):
            for count in (3, 4, 5):
                for holes, method in ((1, "place"), (2, "move")):
                    with self.subTest(map=map_num, count=count, method=method):
                        game, target = fixture(map_num, count, holes)
                        original = pickle.dumps(game)
                        proof = first_actions_plan(game, raw_legal(game), q, raw_legal)
                        self.assertIsNotNone(proof)
                        self.assertEqual((proof.goal.route, proof.method), (target, method))
                        self.assertEqual(proof.paid_cost, 2)
                        self.assertEqual(proof.status, "certified")
                        self.assertEqual(pickle.dumps(game), original)
                        variant = deepcopy(game)
                        variant.selected_map.bonus_marker_pool.reverse()
                        self.assertEqual(
                            proof, first_actions_plan(variant, raw_legal(variant), q, raw_legal)
                        )
                        actor = game.current_player
                        others = [p.score for p in game.players if p is not actor]
                        for step in proof.bindings:
                            self.assertTrue(step_matches(game, step, raw_legal(game)))
                            apply(game, step.action_index)
                        self.assertEqual(actor.actions, 3)
                        self.assertEqual(actor.actions_index, 1)
                        self.assertEqual(actor.paid_actions_spent_this_turn, 2)
                        self.assertEqual(others, [p.score for p in game.players if p is not actor])

    def test_late_one_action_and_direct_claim_are_not_overridden(self):
        game, target = fixture(1, 3, 1)
        late = deepcopy(game)
        late.players[1].score = 11
        self.assertIsNone(first_actions_plan(late, raw_legal(late), q, raw_legal))
        one = deepcopy(game)
        one.current_player.actions_remaining = 1
        self.assertIsNone(first_actions_plan(one, raw_legal(one), q, raw_legal))
        direct = deepcopy(game)
        put(direct, target, len(direct.selected_map.routes[target].posts) - 1)
        self.assertIsNone(first_actions_plan(direct, raw_legal(direct), q, raw_legal))

    def test_neither_contest_nor_opponent_points_are_assumed_free(self):
        game, target = fixture(1, 3, 1)
        blocked = deepcopy(game)
        put(blocked, target, len(blocked.selected_map.routes[target].posts) - 1, seat=1)
        validate_game(blocked)
        self.assertIsNone(first_actions_plan(blocked, raw_legal(blocked), q, raw_legal))
        city = game.selected_map.routes[target].cities[0]
        opponent = game.players[1]
        office = city.offices[0]
        reserve = "general_stock_circles" if office.shape == "circle" else "general_stock_squares"
        setattr(opponent, reserve, getattr(opponent, reserve) - 1)
        office.controller = opponent
        office.color = opponent.color
        office.owner_piece_shape = office.shape
        city.get_controller()
        game.mark_observation_structure_changed()
        validate_game(game)
        self.assertIsNone(first_actions_plan(game, raw_legal(game), q, raw_legal))

    def test_actual_collector_commits_and_respects_epsilon(self):
        import torch

        from ai.ai_model import HansaNNOutput
        from game.action_schema import ACTION_SPACE_SIZE
        from tests import test_self_play_training as fixtures
        from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig

        game, _ = fixture(2, 3, 2)
        proof = first_actions_plan(game, raw_legal(game), q, raw_legal)
        self.assertIsNotNone(proof)
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        for epsilon in (False, True):
            trainer = SelfPlayTrainer(
                model=fixtures.TinyDualHead(),
                config=TrainingConfig(
                    route_planning=True,
                    max_actions=1 if epsilon else len(proof.steps),
                    disable_move_action=False,
                ),
            )
            calls = []

            def choose(_scores, indices, _tier, groups=None, semantic_q_scores=None):
                group = groups[0]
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
                self.assertEqual(tuple(result.action_trace), proof.steps)
                self.assertTrue(all(row.route_planned for row in result.decisions))
            else:
                self.assertFalse(any(row.route_planned for row in result.decisions))
