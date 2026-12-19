import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import post_contexts_by_slot
from game.game_runner import create_headless_game
from game.structured_actions import IncomeInteraction, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from tests.test_map2_opening_practice import FrozenOpeningQ
from training.self_play import (
    SelfPlayTrainer,
    TrainingConfig,
    TrainingDecision,
    opening_preference_choices,
    opening_preference_penalty,
    training_action_mask,
)


def legal_action_mask(game):
    return torch.as_tensor(game.ai_action_mask(), dtype=torch.bool)


class FreshTrainingOpeningTests(unittest.TestCase):
    def test_all_seats_both_actions_and_round_two(self):
        for count in (3, 4, 5):
            with self.subTest(players=count):
                game = create_headless_game(1, count, seed=124)
                tested = {}
                while game.round_number == 1:
                    self.assertIs(game.turn_phase, TurnPhase.ACTIONS)
                    player = game.current_player
                    base = legal_action_mask(game)
                    filtered = training_action_mask(
                        game, disable_move_action=False, restrict_fresh_opening=True
                    )
                    displacements = []
                    placements = []
                    move_pickups = []
                    for index in base.nonzero().flatten().tolist():
                        action = DEFAULT_ACTION_CODEC.decode(index)
                        if isinstance(action, IncomeInteraction):
                            self.assertFalse(filtered[index])
                        elif isinstance(action, PostInteraction):
                            owner = game.post_context(action.post_slot)[1].owner
                            if owner is None:
                                placements.append(index)
                                self.assertTrue(filtered[index])
                            elif owner is player:
                                move_pickups.append(index)
                                self.assertFalse(filtered[index])
                            else:
                                displacements.append(index)
                                self.assertEqual(bool(filtered[index]), player.order == count)
                    self.assertTrue(placements)
                    self.assertTrue(torch.equal(base, legal_action_mask(game)))
                    if player.order > 1:
                        self.assertTrue(displacements)
                    if player.paid_actions_spent_this_turn:
                        self.assertTrue(move_pickups)
                    tested[player.order] = tested.get(player.order, 0) + 1
                    game.apply_ai_action(placements[0])
                self.assertEqual(tested, dict.fromkeys(range(1, count + 1), 2))
                self.assertTrue(
                    torch.equal(
                        legal_action_mask(game),
                        training_action_mask(
                            game, disable_move_action=False, restrict_fresh_opening=True
                        ),
                    )
                )

    def test_last_seat_displacement_responses_stay_available(self):
        for count in (3, 4, 5):
            with self.subTest(players=count):
                game = create_headless_game(1, count, seed=124)
                while game.current_player.order != count:
                    action = next(
                        index
                        for index in legal_action_mask(game).nonzero().flatten().tolist()
                        if isinstance(a := DEFAULT_ACTION_CODEC.decode(index), PostInteraction)
                        and game.post_context(a.post_slot)[1].owner is None
                    )
                    game.apply_ai_action(action)
                mask = training_action_mask(
                    game, disable_move_action=False, restrict_fresh_opening=True
                )
                action = next(
                    index
                    for index in mask.nonzero().flatten().tolist()
                    if isinstance(a := DEFAULT_ACTION_CODEC.decode(index), PostInteraction)
                    and game.post_context(a.post_slot)[1].owner is not None
                )
                game.apply_ai_action(action)
                self.assertIs(game.turn_phase, TurnPhase.DISPLACEMENT)
                replay_mask = legal_action_mask(game)
                self.assertTrue(replay_mask.any())
                self.assertTrue(
                    torch.equal(
                        replay_mask,
                        training_action_mask(
                            game, disable_move_action=True, restrict_fresh_opening=True
                        ),
                    )
                )

    def test_opening_claims_keep_all_legal_outcomes(self):
        game = create_headless_game(1, 3, seed=124)
        routes = game.selected_map.routes
        slot = next(
            index
            for index, route in enumerate(routes)
            if any(city.upgrade_city_type for city in route.cities)
        )
        route = routes[slot]
        if route.bonus_marker is None:
            route.assign_map_new_bonus_marker(game.selected_map.bonus_marker_pool.pop(0))
        for post in route.posts:
            post.claim(game.current_player, "square")
            game.current_player.personal_supply_squares -= 1
        legal = [
            DEFAULT_ACTION_CODEC.encode(action)
            for action in game.get_legal_actions()
            if isinstance(action, RouteInteraction) and action.route_slot == slot
        ]
        self.assertGreater(len(legal), 1)
        mask = training_action_mask(game, disable_move_action=False, restrict_fresh_opening=True)
        self.assertTrue(mask[legal].all())

    def test_both_selectors_use_filter_and_eval_or_unspecified_start_does_not(self):
        income = DEFAULT_ACTION_CODEC.encode(IncomeInteraction(0))
        cases = (
            (0.0, False, True, False),
            (1.0, False, True, False),
            (0.0, True, True, True),
            (0.0, False, False, True),
        )
        for epsilon, evaluation, restrict, expect_income in cases:
            with self.subTest(epsilon=epsilon, evaluation=evaluation, restrict=restrict):
                model = FrozenOpeningQ()
                with torch.no_grad():
                    model.scores[income] = 100
                trainer = SelfPlayTrainer(
                    model,
                    TrainingConfig(
                        max_actions=1,
                        disable_move_action=False,
                        tier_top_k=(1, 1, 1, 1, 1),
                        tier_epsilons=(epsilon,) * 5,
                    ),
                )
                game = create_headless_game(1, 3, seed=124)
                with (
                    patch("training.self_play.load_game", return_value=game),
                    patch.object(trainer, "_select_action", wraps=trainer._select_action) as select,
                ):
                    trace = trainer.collect_game(
                        "synthetic",
                        evaluation=evaluation,
                        capture_action_limit=True,
                        restrict_fresh_opening=restrict,
                    ).action_trace
                self.assertEqual(trace[0] == income, expect_income)
                self.assertEqual(income in select.call_args.args[1], expect_income)


class OpeningPlacementPreferenceTests(unittest.TestCase):
    def test_income_and_distinct_placements_come_from_original_mask(self):
        game = create_headless_game(1, 3, seed=124)
        legal = legal_action_mask(game)
        groups, incomes = opening_preference_choices(game, legal, post_contexts_by_slot(game))
        self.assertGreater(len(groups), 2)
        self.assertTrue(any(len(group) > 1 for group in groups))
        self.assertEqual(
            incomes,
            tuple(
                index
                for index in legal.nonzero().flatten().tolist()
                if isinstance(DEFAULT_ACTION_CODEC.decode(index), IncomeInteraction)
            ),
        )
        self.assertTrue(incomes)
        restricted = training_action_mask(
            game, restrict_fresh_opening=True, disable_move_action=False
        )
        self.assertTrue(all(not restricted[index] for index in incomes))

    def test_only_income_scores_receive_direct_feedback(self):
        scores = torch.tensor([5.0, 5.0, 4.0, 3.0, 7.0, 2.0], requires_grad=True)
        loss = opening_preference_penalty(scores, ((0, 1), (2,), (3,)), (4, 5))
        loss.backward()
        self.assertEqual(scores.grad.tolist(), [0, 0, 0, 0, 0.5, 0])
        with torch.no_grad():
            scores[4] = 2
        self.assertEqual(opening_preference_penalty(scores, ((0, 1), (2,), (3,)), (4, 5)), 0)

    def test_actual_optimizer_path_moves_income_not_placements(self):
        model = FrozenOpeningQ()
        with torch.no_grad():
            model.scores[7:9] = 3
        legal = torch.zeros_like(model.scores, dtype=torch.bool)
        legal[0:4] = True
        decision = TrainingDecision(
            torch.zeros(1),
            legal,
            0,
            0,
            (0.0, 0.0, 0.0),
            0.0,
            1,
            0.0,
            2,
            False,
            1,
            4,
            reward_to_go=0.0,
            opening_placement_groups=((0, 1), (2,), (3,)),
            opening_income_indices=(7, 8),
        )
        config = TrainingConfig(policy_loss_weight=0.0, opening_placement_preference=True)
        trainer = SelfPlayTrainer(model, config)
        before = model.scores.detach().clone()
        trainer._optimize_effective_batch([decision], microbatch_size=1)
        self.assertTrue(torch.all(model.scores[7:9] < before[7:9]))
        self.assertTrue(torch.equal(model.scores[:4], before[:4]))
        with torch.no_grad():
            model.scores.copy_(before)
        off = SelfPlayTrainer(model, replace(config, opening_placement_preference=False))
        off._optimize_effective_batch([decision], microbatch_size=1)
        self.assertTrue(torch.equal(model.scores, before))

    def test_collect_only_once_per_seat_in_fresh_round_one(self):
        for enabled, evaluation, restrict, saved_rank, expected in (
            (True, False, True, None, [1, 2, 3]),
            (False, False, True, None, []),
            (True, True, True, None, []),
            (True, False, False, None, []),
            (True, False, True, 1, []),
        ):
            with self.subTest(
                enabled=enabled, evaluation=evaluation, restrict=restrict, saved_rank=saved_rank
            ):
                trainer = SelfPlayTrainer(
                    FrozenOpeningQ(),
                    TrainingConfig(max_actions=20, opening_placement_preference=enabled),
                )
                game = create_headless_game(1, 3, seed=124)
                observed = []

                def capture(game, *args):
                    self.assertEqual(game.round_number, 1)
                    self.assertEqual(game.current_player.paid_actions_spent_this_turn, 0)
                    self.assertIs(game.turn_phase, TurnPhase.ACTIONS)
                    observed.append(game.current_player.order)
                    return opening_preference_choices(game, *args)

                with (
                    patch("training.self_play.load_game", return_value=game),
                    patch("training.self_play.opening_preference_choices", side_effect=capture),
                ):
                    trainer.collect_game(
                        game if saved_rank else "synthetic",
                        evaluation=evaluation,
                        capture_action_limit=True,
                        restrict_fresh_opening=restrict,
                        saved_practice_rank=saved_rank,
                    )
                self.assertEqual(observed, expected)
