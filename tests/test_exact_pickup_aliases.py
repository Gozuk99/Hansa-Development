"""A physical pickup is one policy choice, while real shape/post choices stay distinct."""

from copy import deepcopy
import pickle
import random
import unittest

import torch

from experiments.save_search import _sample_action, search
from experiments.search_teacher import Preference, _ranked_groups, _first_action
from game.action_codec import DEFAULT_ACTION_CODEC as codec
from game.action_groups import (
    ExactPickupAliases,
    group_mean_scores,
    move_workflow_exploration_categories,
    post_contexts_by_slot,
    unmasked_action_groups,
)
from game.game_config import PlayerControl, choose_ranked_ai_action
from game.game_runner import create_headless_game, legal_action_indices
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import PieceShape, PostInteraction
from training.archive_examples import archive_example
from training.self_play import (
    PolicyTier,
    SelfPlayTrainer,
    TrainingDecision,
    _policy_semantic_groups,
    semantic_group_q_value,
    upgrade_demonstration_return_loss,
)


def maritime_board(map_num, player_count):
    game = create_headless_game(map_num, player_count, seed=101)
    actor = game.current_player
    actor.perform_upgrade("Book")
    actor.start_turn()
    for route in game.selected_map.routes:
        if not route.required_circles:
            continue
        for post in route.posts:
            if post.owner is not None or post.required_shape not in (None, "", "circle"):
                continue
            shape = "circle" if post.required_shape else "square"
            field = "general_stock_" + shape + "s"
            if not getattr(actor, field):
                field = "personal_supply_" + shape + "s"
            if not getattr(actor, field):
                continue
            setattr(actor, field, getattr(actor, field) - 1)
            post.claim(actor, shape)
            break
    validate_loaded_game(game)
    return game


def post_labels(slot):
    return tuple(codec.encode(PostInteraction(slot, shape)) for shape in PieceShape)


class ExactPickupAliasTests(unittest.TestCase):
    def test_real_maritime_boards_preserve_engine_and_all_genuine_choices(self):
        for map_num in (2, 3):
            for players in (3, 4, 5):
                with self.subTest(map_num=map_num, players=players):
                    game = maritime_board(map_num, players)
                    legal = legal_action_indices(game)
                    groups = unmasked_action_groups(game, legal)
                    self.assertCountEqual([index for group in groups for index in group], legal)
                    lookup = {index: group for group in groups for index in group}
                    pairs = 0
                    for slot, (_route_index, route, post) in enumerate(post_contexts_by_slot(game)):
                        if not route.required_circles:
                            continue
                        left, right = post_labels(slot)
                        if left not in lookup or right not in lookup:
                            continue
                        if post.owner is game.current_player:
                            pairs += 1
                            self.assertIsInstance(lookup[left], ExactPickupAliases)
                            self.assertEqual(lookup[left], (left, right))
                            self.assertIs(lookup[left], lookup[right])
                            a, b = deepcopy(game), deepcopy(game)
                            a.apply_ai_action(left)
                            b.apply_ai_action(right)
                            validate_loaded_game(a)
                            validate_loaded_game(b)
                            self.assertEqual(
                                pickle.dumps(a, protocol=4), pickle.dumps(b, protocol=4)
                            )
                            # Existing Move continuation's separate behavior remains unchanged.
                            indices = legal_action_indices(a)
                            categories = move_workflow_exploration_categories(a, indices)
                            self.assertFalse(
                                any(
                                    isinstance(g, ExactPickupAliases)
                                    for cat in categories
                                    for g in cat
                                )
                            )
                        else:
                            self.assertNotEqual(lookup[left], lookup[right])
                    self.assertGreater(pairs, 0)

    def test_live_topk_trainer_and_teacher_use_max_only_for_exact_duplicate(self):
        exact = ExactPickupAliases((0, 1))
        ordinary = (2, 3)
        groups = (exact, ordinary, (4,))
        q = torch.tensor([0.0, 10.0, 12.0, 0.0, 7.0])
        self.assertEqual(group_mean_scores(q.tolist(), groups), (10.0, 6.0, 7.0))
        rng = random.Random(124)
        action = choose_ranked_ai_action(
            list(enumerate(q.tolist())),
            PlayerControl.HARD,
            rng,
            {PlayerControl.HARD: 1},
            groups=groups,
        )
        self.assertEqual(action, 1)
        trainer = SelfPlayTrainer.__new__(SelfPlayTrainer)
        trainer.rng = random.Random(124)
        result = trainer._select_action(q, tuple(range(5)), PolicyTier(1, 1, 0.0), groups)
        self.assertEqual(result.action_index, 1)
        self.assertEqual(result.legal_action_count, 3)
        self.assertIs(result.equivalent_action_indices, exact)
        self.assertEqual(result.model_rank, 1)
        self.assertEqual(_first_action(exact, dict(enumerate(q.tolist()))), 1)
        self.assertEqual(_first_action(ordinary, dict(enumerate(q.tolist()))), 2)
        # A single real decision has one target, equally distributed over aliases.
        values = q.clone().requires_grad_()
        value = semantic_group_q_value(values, exact)
        self.assertEqual(value.item(), 10.0)
        value.backward()
        torch.testing.assert_close(values.grad, torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0]))
        mask = torch.ones(5, dtype=torch.uint8)
        sample = TrainingDecision(
            observation=torch.zeros(1),
            legal_action_mask=mask,
            action_index=1,
            acting_player_index=0,
            player_reward_deltas=(20.0, 0.0, 0.0),
            immediate_reward=20.0,
            policy_tier=1,
            epsilon=0.0,
            top_k=1,
            used_epsilon=False,
            model_rank=1,
            legal_action_count=3,
            equivalent_action_indices=exact,
            equivalent_action_groups=(exact, ordinary),
            upgrade_demonstration=True,
            upgrade_demonstration_return=20.0,
        )
        policy_groups, selected = _policy_semantic_groups(sample)
        self.assertEqual(len(policy_groups), 3)
        self.assertEqual(policy_groups[selected], exact)
        values = q.clone().requires_grad_()
        upgrade_demonstration_return_loss(values, sample).backward()
        # Both aliases share one target; average their own return errors.
        # The wider quadratic region makes the differently valued aliases
        # respond proportionally while keeping the same total lesson count.
        torch.testing.assert_close(values.grad, torch.tensor([-0.01, -0.005, 0.0, 0.0, 0.0]))

    def test_archive_and_save_search_count_each_exact_pickup_once(self):
        game = maritime_board(2, 3)
        legal = legal_action_indices(game)
        groups = unmasked_action_groups(game, legal)
        exact = next(group for group in groups if isinstance(group, ExactPickupAliases))
        selected = exact[1]
        values = {index: 10.0 if index == selected else 0.0 for index in legal}
        from types import SimpleNamespace

        ranked = _ranked_groups(game, SimpleNamespace(legal=legal), values)
        self.assertEqual(ranked[0], exact)
        example = archive_example(game, exact[0])
        self.assertEqual(example.legal_groups[example.selected_group], exact)
        self.assertIsInstance(example.legal_groups[example.selected_group], ExactPickupAliases)
        preference = Preference(example.observation.features, exact, (ranked[1][0],))
        self.assertIsInstance(preference.better, ExactPickupAliases)
        before = pickle.dumps(game, protocol=4)
        result = search(
            game,
            lambda _board, _seat, legal: {i: values.get(i, 0.0) for i in legal},
            terminal_value=lambda *_: 0.0,
            leaf_value=lambda *_: 0.0,
            action_groups=unmasked_action_groups,
            simulations=1,
            max_nodes=100,
            max_seconds=2.0,
            max_turns=1,
            seed=3,
        )
        self.assertEqual(pickle.dumps(game, protocol=4), before)
        indices = {candidate.action for candidate in result.candidates}
        self.assertIn(selected, indices)
        self.assertNotIn(exact[0], indices)
        self.assertEqual(sum(candidate.attempts for candidate in result.candidates), 1)
        self.assertEqual(
            len(result.candidates),
            len(legal) - sum(len(g) - 1 for g in groups if isinstance(g, ExactPickupAliases)),
        )

    def test_save_ordinary_singleton_still_consumes_same_rng(self):
        expected, actual = random.Random(99), random.Random(99)
        groups = ((0,), (1, 2))
        values = {0: 3.0, 1: 1.0, 2: 2.0}
        group = expected.choices(groups, weights=[1.0, 1 / (2**0.5)])[0]
        self.assertEqual(_sample_action(values, actual, groups), expected.choice(group))
        self.assertEqual(expected.getstate(), actual.getstate())


if __name__ == "__main__":
    unittest.main()
