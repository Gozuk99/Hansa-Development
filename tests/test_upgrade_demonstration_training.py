from copy import deepcopy
from dataclasses import asdict, replace
import json
import pickle
import random
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import torch

from ai.ai_model import HansaNNOutput, device
from ai.observation_encoder import ObservationEncoder
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import action_phase_selection_groups, post_contexts_by_slot
from game.action_schema import ACTION_SPACE_SIZE
from game.game_runner import create_headless_game, select_progress_action
from game.invariants import validate_game
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction, RouteInteraction
from tests import test_curriculum_training as curriculum_fixtures
from tests import test_self_play_training as sp_tests
from tests.test_self_play_training import TinyDualHead, tiny_training_decisions
from training.curriculum import StateDescriptor
from training.self_play import (
    ActionSelection,
    IncompleteGameError,
    PolicyTier,
    SelfPlayTrainer,
    TrainingConfig,
    TrainingRunError,
    UpgradeClaimRanking,
    UpgradeDemonstrationRanking,
    _upgrade_demonstration_alternatives,
    _upgrade_demonstration_ranking,
    assign_reward_to_go,
    assign_training_targets,
    upgrade_demonstration_return_loss,
    training_action_mask,
    upgrade_demonstration_preference_loss,
)
from training.upgrade_demonstrations import _move_witness, generate_upgrade_demonstration


class UpgradeDemonstrationTrainingTests(unittest.TestCase):
    def demo(self, sample, *, alternatives=((1,),)):
        return replace(
            sample,
            action_index=0,
            equivalent_action_indices=(0, 2),
            reward_to_go=455.0,
            local_training_target=None,
            upgrade_demonstration=True,
            upgrade_demonstration_return=455.0,
            upgrade_demonstration_alternative_groups=alternatives,
        )

    def trainer(self):
        model = TinyDualHead().to(device)
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
        return SelfPlayTrainer(model=model, config=TrainingConfig(seed=124))

    def test_preference_teaches_selected_aliases_without_downrating_unplayed_alternative(self):
        sample = replace(
            self.demo(tiny_training_decisions(1)[0]),
            reward_to_go=-500.0,
            local_training_target=-500.0,
        )
        q = torch.tensor([0.0, 2.0, 0.0], requires_grad=True)
        loss = upgrade_demonstration_preference_loss(q, sample)
        self.assertAlmostEqual(loss.item(), 3.0)
        loss.backward()
        self.assertTrue(torch.equal(q.grad, torch.tensor([-0.5, 0.0, -0.5])))
        self.assertEqual(sample.reward_to_go, -500.0)
        self.assertEqual(sample.local_training_target, -500.0)
        sample = self.demo(sample, alternatives=())
        q = torch.tensor([0.0, 2.0, 0.0], requires_grad=True)
        loss = upgrade_demonstration_preference_loss(q, sample)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.equal(q.grad, torch.zeros_like(q)))

    def test_complete_episode_teaches_eligible_prefix_and_only_trains_ordinary_suffix(self):
        first, no_alternative, filler, normal1, normal2 = tiny_training_decisions(5)
        first = self.demo(first)
        no_alternative = self.demo(no_alternative, alternatives=())
        filler = replace(filler, scripted_filler=True)
        trainer = self.trainer()
        episode = mock.Mock(
            completed=True, decisions=(first, no_alternative, filler, normal1, normal2)
        )
        with (
            mock.patch.object(
                trainer,
                "_optimize_upgrade_demonstration",
                wraps=trainer._optimize_upgrade_demonstration,
            ) as teach,
            mock.patch.object(
                trainer, "_optimize_effective_batch", wraps=trainer._optimize_effective_batch
            ) as ordinary,
        ):
            trainer.update_model((episode,), curriculum_maturities=("mid",))
        teach.assert_called_once()
        (eligible,) = teach.call_args.args
        self.assertEqual(len(eligible), 2)
        self.assertIs(eligible[0], first)
        self.assertIs(eligible[1], no_alternative)
        trained = [sample for call in ordinary.call_args_list for sample in call.args[0]]
        self.assertCountEqual(map(id, trained), (id(normal1), id(normal2)))
        self.assertEqual(trainer.progress.last_upgrade_demonstration_target_decisions, 2)
        self.assertEqual(trainer.progress.last_upgrade_demonstration_samples, 1)
        self.assertEqual(trainer.progress.upgrade_demonstration_updates, 1)
        self.assertEqual(first.reward_to_go, 455.0)

    def test_satisfied_preference_does_not_step_optimizer_with_momentum(self):
        trainer = self.trainer()
        sample = replace(self.demo(tiny_training_decisions(1)[0]), upgrade_demonstration_return=5.0)
        _, first_step = trainer._optimize_upgrade_demonstration((sample,))
        self.assertTrue(first_step)
        with torch.no_grad():
            trainer.model.q_head.bias[0] = 5.0
            trainer.model.q_head.bias[2] = 5.0
        before = tuple(p.detach().clone() for p in trainer.model.parameters())
        with mock.patch.object(trainer.optimizer, "step", wraps=trainer.optimizer.step) as step:
            loss, did_step = trainer._optimize_upgrade_demonstration((sample,))
        step.assert_not_called()
        self.assertFalse(did_step)
        self.assertEqual(loss, 0.0)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, trainer.model.parameters())))

    def test_actual_return_fits_all_aliases_once_in_ordinary_q_units(self):
        sample = self.demo(tiny_training_decisions(1)[0], alternatives=())
        q = torch.tensor([0.0, 900.0, 0.0], requires_grad=True)
        loss = upgrade_demonstration_return_loss(q, sample)
        self.assertAlmostEqual(loss.item(), 455.0**2 / 2000.0, places=5)
        loss.backward()
        torch.testing.assert_close(q.grad, torch.tensor([-0.2275, 0.0, -0.2275]))
        single = replace(sample, equivalent_action_indices=(0,))
        self.assertEqual(upgrade_demonstration_return_loss(q, single).item(), loss.item())
        negative = replace(sample, upgrade_demonstration_return=-100.0)
        q = torch.zeros(3, requires_grad=True)
        upgrade_demonstration_return_loss(q, negative).backward()
        torch.testing.assert_close(q.grad, torch.tensor([0.05, 0.0, 0.05]))

    def test_sequence_targets_use_same_immediate_and_terminal_rule_as_ordinary_play(self):
        decisions = tuple(
            replace(
                self.demo(sample, alternatives=()),
                acting_player_index=0,
                player_reward_deltas=(reward,),
                immediate_reward=reward,
                game_turn_number=1,
                receives_terminal_credit=True,
            )
            for sample, reward in zip(tiny_training_decisions(3), (0.0, 5.0, 450.0), strict=True)
        )
        rewards = assign_reward_to_go(decisions, (0.0,), gamma=0.99)
        self.assertEqual([d.reward_to_go for d in rewards], [0.0, 5.0, 450.0])
        self.assertEqual(
            [d.reward_to_go for d in rewards],
            [
                d.reward_to_go
                for d in assign_reward_to_go(
                    [replace(d, upgrade_demonstration=False) for d in decisions],
                    (0.0,),
                    gamma=0.99,
                )
            ],
        )
        self.assertEqual(sum(d.immediate_reward for d in rewards), 455.0)
        winners = assign_reward_to_go(decisions, (2000.0,), gamma=0.99)
        self.assertEqual([d.reward_to_go for d in winners], [2000.0, 2005.0, 2450.0])

    def test_signed_rewards_and_intervening_opponent_delta_stay_local(self):
        first, opponent, claim = tiny_training_decisions(3)
        decisions = (
            replace(
                self.demo(first),
                acting_player_index=0,
                player_reward_deltas=(-100.0, 0.0, 0.0),
                immediate_reward=-100.0,
                game_turn_number=1,
            ),
            replace(
                opponent,
                acting_player_index=1,
                player_reward_deltas=(-25.0, 0.0, 0.0),
                immediate_reward=0.0,
                game_turn_number=2,
            ),
            replace(
                self.demo(claim),
                acting_player_index=0,
                player_reward_deltas=(450.0, 0.0, 0.0),
                immediate_reward=450.0,
                game_turn_number=4,
            ),
        )
        returns = assign_reward_to_go(decisions, (0.0, 0.0, 0.0), gamma=0.99)
        self.assertEqual(returns[0].reward_to_go, -100.0)
        self.assertEqual(returns[1].reward_to_go, 0.0)
        self.assertEqual(returns[2].reward_to_go, 450.0)

    def test_teacher_does_not_override_existing_hard_movement_target(self):
        taught, skipped, ordinary = tiny_training_decisions(3)
        taught = self.demo(taught)
        skipped = replace(
            self.demo(skipped),
            local_training_target=-500.0,
            reward_to_go=-500.0,
            upgrade_demonstration_return=None,
        )
        trainer = self.trainer()
        episode = mock.Mock(completed=True, decisions=(taught, skipped, ordinary))
        with mock.patch.object(
            trainer,
            "_optimize_upgrade_demonstration",
            wraps=trainer._optimize_upgrade_demonstration,
        ) as teach:
            trainer.update_model((episode,), curriculum_maturities=("mid",))
        teach.assert_called_once_with((taught,))
        self.assertEqual(trainer.progress.last_upgrade_demonstration_hard_target_skips, 1)
        self.assertEqual(skipped.reward_to_go, -500.0)

    def test_incomplete_or_demo_only_episode_cannot_update_any_weights(self):
        first, normal = tiny_training_decisions(2)
        first = self.demo(first)
        for completed, decisions in ((False, (first, normal)), (True, (first,))):
            with self.subTest(completed=completed):
                trainer = self.trainer()
                before = tuple(p.detach().clone() for p in trainer.model.parameters())
                with mock.patch.object(
                    trainer.optimizer, "step", wraps=trainer.optimizer.step
                ) as step:
                    with self.assertRaises(TrainingRunError):
                        trainer.update_model((mock.Mock(completed=completed, decisions=decisions),))
                step.assert_not_called()
                self.assertTrue(
                    all(torch.equal(a, b) for a, b in zip(before, trainer.model.parameters()))
                )


class UpgradeDemonstrationCollectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.demo = generate_upgrade_demonstration(1, 3, 124, "fresh", "Actions", "place")

    def collect(
        self,
        *,
        actions=None,
        goal=None,
        evaluation=False,
        max_actions=2000,
        demo=None,
        first_autonomous=None,
    ):
        demo = self.demo if demo is None else demo
        game = deepcopy(demo.start_game)
        trainer = SelfPlayTrainer(
            model=TinyDualHead(),
            config=TrainingConfig(max_actions=max_actions, disable_move_action=False, seed=124),
        )
        rng = Random(124)
        autonomous = []
        rankings = []
        scores = torch.arange(ACTION_SPACE_SIZE, dtype=torch.float32).unsqueeze(0)

        def choose(values, legal_indices, tier, equivalent_groups=None, semantic_q_scores=None):
            legal = tuple(int(i) for i in legal_indices)
            groups = tuple((i,) for i in legal) if equivalent_groups is None else equivalent_groups
            values_by_group = (
                trainer._group_mean_scores(values, groups)
                if semantic_q_scores is None
                else tuple(semantic_q_scores)
            )
            if first_autonomous is not None and len(autonomous) == len(demo.collector_actions):
                self.assertIn(first_autonomous, legal)
                index = first_autonomous
            else:
                index = select_progress_action(game, legal, rng)
            selected = next(pos for pos, group in enumerate(groups) if index in group)
            autonomous.append(index)
            rankings.append((groups, values_by_group, tier.top_k))
            return ActionSelection(
                index,
                False,
                trainer._model_rank(values_by_group, selected),
                len(groups),
                groups[selected],
                values_by_group,
            )

        with (
            mock.patch("training.self_play.load_game", return_value=game),
            mock.patch.object(
                trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
            ),
            mock.patch.object(trainer, "_select_action", side_effect=choose),
            mock.patch.object(trainer.optimizer, "step") as update,
        ):
            result = trainer.collect_game(
                "unused",
                evaluation=evaluation,
                capture_action_limit=True,
                restrict_fresh_opening=True,
                upgrade_demonstration_actions=demo.collector_actions
                if actions is None
                else actions,
                upgrade_demonstration_goal=(
                    (demo.actor_index, demo.ability, demo.track_before, demo.track_after)
                    if goal is None
                    else goal
                ),
                upgrade_demonstration_secondary=(
                    (demo.secondary_ability, demo.secondary_route_slot, demo.secondary_action_index)
                    if demo.secondary_action_index is not None
                    else None
                ),
            )
        update.assert_not_called()
        return result, autonomous, rankings

    def test_teacher_prefix_then_legal_autonomous_suffix_finishes_game(self):
        result, choices, rankings = self.collect()
        prefix = self.demo.collector_actions
        length = len(prefix)
        self.assertTrue(result.completed, result.completion_reason)
        self.assertEqual(result.action_trace[:length], self.demo.action_trace)
        self.assertGreater(len(result.action_trace), length)
        suffix_length = len(result.action_trace) - length
        self.assertEqual(result.action_trace[length:], tuple(choices[-suffix_length:]))
        ordinary_returns = assign_training_targets(
            result.decisions, result.terminal_rewards, gamma=0.99
        )
        for step, (decision, (actor, index, teach)) in enumerate(zip(result.decisions, prefix)):
            self.assertEqual((decision.acting_player_index, decision.action_index), (actor, index))
            self.assertIs(decision.upgrade_demonstration, teach)
            self.assertIs(decision.scripted_filler, not teach)
            ranking = decision.upgrade_demonstration_ranking
            if not teach:
                self.assertIsNone(decision.upgrade_demonstration_return)
                self.assertFalse(decision.upgrade_demonstration_alternative_groups)
                self.assertIsNone(ranking)
                continue
            if decision.local_training_target is not None:
                self.assertIsNone(decision.upgrade_demonstration_return)
            else:
                self.assertAlmostEqual(
                    decision.upgrade_demonstration_return, ordinary_returns[step].reward_to_go
                )
            self.assertIsNotNone(ranking)
            groups, values, top_k = rankings[step]
            group_position = next(i for i, group in enumerate(groups) if index in group)
            actual = values[group_position]
            expected_rank = sum(value > actual for value in values)
            expected_rank += 1 + sum(value == actual for value in values[:group_position])
            self.assertEqual(
                (ranking.step, ranking.actor, ranking.action_index), (step + 1, actor + 1, index)
            )
            self.assertEqual(ranking.model_rank, expected_rank)
            self.assertEqual(ranking.model_rank, decision.model_rank)
            self.assertEqual(ranking.is_goal_claim, step + 1 == length)
            self.assertAlmostEqual(ranking.chosen_q, actual)
            effective_k = min(top_k or len(groups), len(groups))
            self.assertEqual(ranking.legal_group_count, len(groups))
            self.assertEqual(ranking.effective_top_k, effective_k)
            self.assertEqual(ranking.top_k_eligible, expected_rank <= effective_k)
            alternatives = [value for i, value in enumerate(values) if i != group_position]
            if alternatives:
                self.assertAlmostEqual(ranking.best_alternative_q, max(alternatives))
                self.assertAlmostEqual(ranking.q_gap, actual - max(alternatives))
            else:
                self.assertIsNone(ranking.best_alternative_q)
                self.assertIsNone(ranking.q_gap)
        self.assertTrue(
            any(
                d.upgrade_demonstration_ranking is not None
                and d.upgrade_demonstration_ranking.model_rank > 1
                for d in result.decisions[:length]
            ),
            "Scripted teaching must not pretend the model ranked every move first",
        )
        self.assertTrue(
            all(
                not d.upgrade_demonstration
                and not d.scripted_filler
                and d.upgrade_demonstration_return is None
                and d.upgrade_demonstration_ranking is None
                for d in result.decisions[length:]
            )
        )

    def test_move_witness_teaches_both_real_donors_and_goal_drops_not_restorations(self):
        demo = generate_upgrade_demonstration(1, 3, 124, "mid", "Actions", "move")
        game = deepcopy(demo.start_game)
        taught, pickups, drops = [], [], []
        for actor, index, teach in demo.collector_actions:
            action = DEFAULT_ACTION_CODEC.decode(index)
            if isinstance(action, PostInteraction):
                _, post = game.post_context(action.post_slot)
                records = pickups if post.owner is game.players[actor] else drops
                records.append((action.post_slot, teach))
            if teach:
                taught.append(action)
            game.apply_ai_action(index)
        self.assertGreaterEqual(len(pickups), 2)
        self.assertEqual(len(pickups), len(drops))
        for i, ((origin, pickup_taught), (destination, drop_taught)) in enumerate(
            zip(pickups, drops, strict=True)
        ):
            self.assertEqual(pickup_taught, i < 2)
            self.assertEqual(drop_taught, i < 2)
            if i < 2:
                self.assertNotEqual(origin, destination)
                self.assertIs(
                    game.post_context(destination)[0], game.selected_map.routes[demo.route_slot]
                )
            else:
                self.assertEqual(origin, destination)
        self.assertEqual(len(taught), 5)
        self.assertIsInstance(taught[-1], RouteInteraction)

    def test_one_hole_move_fallback_requires_unavailable_direct_place(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        for slot in (0, 1, 3):
            game.post_context(slot)[1].claim(player, "square")
            player.general_stock_squares -= 1
        validate_game(game)
        claim = RouteInteraction(0, 3)
        # An ordinary legal Place would be just as fast: no forced lesson.
        self.assertIn(PostInteraction(2, PieceShape.TRADER), game.get_legal_actions())
        self.assertIsNone(_move_witness(game, 0, 3, 2, claim, Random(124)))
        # A generated scarcity state conserves both shapes without
        # manufacturing a free piece or a forced wasted movement.
        for shape in ("square", "circle"):
            ps, gs = f"personal_supply_{shape}s", f"general_stock_{shape}s"
            setattr(player, gs, getattr(player, gs) + getattr(player, ps))
            setattr(player, ps, 0)
        validate_game(game)
        trial, records = _move_witness(game, 0, 3, 2, claim, Random(124))
        self.assertEqual(trial.players[0].book, 3)
        self.assertEqual(len(records), 5)
        self.assertEqual([teach for _, _, teach in records], [True, False, True, False, True])
        self.assertEqual(records[0][1], 3)
        self.assertEqual(records[2][1], 2)
        validate_game(trial)

    def test_displacement_responses_receive_no_teacher_return(self):
        demo = generate_upgrade_demonstration(1, 3, 124, "mid", "Actions", "displace")
        result, _, _ = self.collect(demo=demo)
        self.assertTrue(result.completed, result.completion_reason)
        prefix = result.decisions[: len(demo.collector_actions)]
        responders = [d for d in prefix if d.acting_player_index != demo.actor_index]
        self.assertTrue(responders)
        self.assertTrue(all(d.scripted_filler for d in responders))
        self.assertTrue(all(d.upgrade_demonstration_return is None for d in responders))
        self.assertTrue(
            any(
                d.upgrade_demonstration_return is not None
                for d in prefix
                if d.acting_player_index == demo.actor_index
            )
        )

    def test_dual_claim_ranking_keeps_second_upgrade_visible_but_autonomous(self):
        demo = generate_upgrade_demonstration(
            1, 3, 124, "mid", "Actions", "place", dual_upgrade=True
        )
        result, choices, rankings = self.collect(
            demo=demo, first_autonomous=demo.secondary_action_index
        )
        length = len(demo.collector_actions)
        self.assertTrue(result.completed, result.completion_reason)
        self.assertEqual(result.action_trace[:length], demo.action_trace)
        self.assertNotIn(demo.secondary_action_index, demo.action_trace)
        self.assertEqual(result.action_trace[length], demo.secondary_action_index)
        self.assertEqual(choices[length], demo.secondary_action_index)
        teacher = result.decisions[length - 1]
        ranking = teacher.upgrade_demonstration_ranking
        self.assertTrue(ranking.is_goal_claim)
        planned = [claim for claim in ranking.other_upgrade_claims if claim.is_planned_secondary]
        self.assertEqual(len(planned), 1)
        alternative = planned[0]
        self.assertEqual(alternative.action_index, demo.secondary_action_index)
        self.assertEqual(alternative.ability.lower(), demo.secondary_ability.lower())
        self.assertEqual(
            tuple(alternative.route),
            tuple(
                c.name
                for c in demo.start_game.selected_map.routes[demo.secondary_route_slot].cities
            ),
        )
        groups, scores, top_k = rankings[length - 1]
        position = next(i for i, group in enumerate(groups) if demo.secondary_action_index in group)
        secondary_q = scores[position]
        secondary_rank = 1 + sum(s > secondary_q for s in scores)
        secondary_rank += sum(s == secondary_q for s in scores[:position])
        self.assertEqual(alternative.model_rank, secondary_rank)
        self.assertAlmostEqual(alternative.q, secondary_q)
        self.assertAlmostEqual(alternative.q_gap_from_goal, secondary_q - ranking.chosen_q)
        self.assertEqual(alternative.ranked_above_goal, secondary_rank < ranking.model_rank)
        self.assertEqual(
            alternative.top_k_eligible, secondary_rank <= min(top_k or len(groups), len(groups))
        )
        self.assertNotIn(groups[position], teacher.upgrade_demonstration_alternative_groups)
        next_decision = result.decisions[length]
        self.assertEqual(next_decision.action_index, demo.secondary_action_index)
        self.assertEqual(next_decision.acting_player_index, demo.actor_index)
        self.assertEqual(next_decision.game_turn_number, teacher.game_turn_number)
        self.assertFalse(next_decision.upgrade_demonstration)
        self.assertFalse(next_decision.scripted_filler)
        self.assertIsNone(next_decision.upgrade_demonstration_ranking)

    def test_teacher_cannot_enter_evaluation_or_play_wrong_actor_or_illegal_index(self):
        with self.assertRaisesRegex(ValueError, "ordinary training game"):
            self.collect(evaluation=True)
        first_actor, first_index, first_teach = self.demo.collector_actions[0]
        rest = self.demo.collector_actions[1:]
        with self.assertRaises(IncompleteGameError):
            self.collect(actions=(((first_actor + 1) % 3, first_index, False), *rest))
        with self.assertRaises(IncompleteGameError):
            self.collect(actions=((first_actor, -1, first_teach), *rest))
        with self.assertRaises(IncompleteGameError):
            demo = self.demo
            self.collect(
                goal=(demo.actor_index, demo.ability, demo.track_before + 1, demo.track_after + 1)
            )

    def test_incomplete_prefix_never_produces_training_decisions(self):
        result, _, _ = self.collect(max_actions=len(self.demo.collector_actions) - 1)
        self.assertFalse(result.completed)
        self.assertEqual(result.completion_reason, "action_limit")
        self.assertEqual(result.decisions, ())

    def test_extended_income_displace_prefix_receives_verified_teacher_returns(self):
        demo = generate_upgrade_demonstration(
            1,
            3,
            50124 + 20 * 100003,
            "end",
            "Actions",
            "displace",
            attacker_shape="circle",
            defender_shape="square",
            extended_setup=True,
        )
        result, _, _ = self.collect(demo=demo)
        self.assertTrue(result.completed, result.completion_reason)
        first, second = result.decisions[:2]
        self.assertEqual(first.upgrade_demonstration_ranking.action_category, "income")
        self.assertEqual(second.upgrade_demonstration_ranking.action_category, "displace")
        for decision in (first, second):
            self.assertTrue(decision.upgrade_demonstration)
            self.assertFalse(decision.scripted_filler)
            self.assertIsNone(decision.local_training_target)
            self.assertEqual(decision.upgrade_demonstration_return, decision.reward_to_go)
        self.assertTrue(
            all(
                d.upgrade_demonstration_return is None
                for d in result.decisions[: len(demo.collector_actions)]
                if d.scripted_filler
            )
        )


class UpgradeRankingCSVTests(unittest.TestCase):
    def test_only_taught_training_prefix_is_serialized_and_evaluation_is_blank(self):
        ranking = UpgradeDemonstrationRanking(
            step=2,
            turn=3,
            actor=1,
            phase="actions",
            action_category="place",
            action_index=7,
            tier=1,
            model_rank=3,
            legal_group_count=4,
            top_k=2,
            effective_top_k=2,
            top_k_eligible=False,
            chosen_q=1.5,
            best_alternative_q=4.0,
            q_gap=-2.5,
            is_goal_claim=True,
        )
        filler, taught, ordinary = tiny_training_decisions(3)
        trajectory = curriculum_fixtures.completed_trajectory()
        trajectory.decisions = (
            replace(filler, scripted_filler=True),
            replace(taught, upgrade_demonstration=True, upgrade_demonstration_ranking=ranking),
            ordinary,
            replace(ordinary, route_planned=True, upgrade_demonstration_ranking=ranking),
            replace(
                ordinary, adaptive_goal_source="teacher", upgrade_demonstration_ranking=ranking
            ),
        )
        descriptor = StateDescriptor(
            curriculum_fixtures.VALIDATION_STATE,
            None,
            1,
            3,
            124,
            "mid+upgrade_demo_actions_place",
            upgrade_demonstration_actions=((1, 0, False), (0, 7, True)),
            upgrade_demonstration_goal=(0, "Actions", 0, 1),
        )
        with TemporaryDirectory() as folder:
            runner = curriculum_fixtures.CurriculumTrainingTests().runner(Path(folder))
            stage = runner.config.stages[0]
            row = runner._trajectory_row(trajectory, descriptor, stage, "training", 0, None, 1)
            self.assertEqual(
                json.loads(row["upgrade_demonstration_rankings"]),
                json.loads(json.dumps([asdict(ranking)])),
            )
            ordinary_descriptor = replace(
                descriptor,
                scenario="mid",
                upgrade_demonstration_actions=(),
                upgrade_demonstration_goal=None,
            )
            row = runner._trajectory_row(
                trajectory, ordinary_descriptor, stage, "training", 0, None, 1
            )
            self.assertIsNone(row["upgrade_demonstration_rankings"])
            row = runner._trajectory_row(trajectory, descriptor, stage, "evaluation", 0, None, 1)
            self.assertIsNone(row["upgrade_demonstration_rankings"])

    def test_dual_csv_records_only_the_eligible_next_same_turn_autonomous_choice(self):
        secondary = UpgradeClaimRanking(
            ability="Bank",
            route=("A", "B"),
            action_index=2,
            model_rank=1,
            q=4.0,
            q_gap_from_goal=2.5,
            ranked_above_goal=True,
            top_k_eligible=True,
            is_planned_secondary=True,
        )
        ranking = UpgradeDemonstrationRanking(
            step=2,
            turn=3,
            actor=1,
            phase="actions",
            action_category="claim",
            action_index=7,
            tier=1,
            model_rank=3,
            legal_group_count=4,
            top_k=2,
            effective_top_k=2,
            top_k_eligible=False,
            chosen_q=1.5,
            best_alternative_q=4.0,
            q_gap=-2.5,
            is_goal_claim=True,
            other_upgrade_claims=(secondary,),
        )
        filler, taught, ordinary = tiny_training_decisions(3)
        trajectory = curriculum_fixtures.completed_trajectory()
        descriptor = StateDescriptor(
            curriculum_fixtures.VALIDATION_STATE,
            None,
            1,
            3,
            124,
            "mid+upgrade_demo_actions_place_dual_bank",
            upgrade_demonstration_actions=((1, 0, False), (0, 7, True)),
            upgrade_demonstration_goal=(0, "Actions", 0, 1),
            upgrade_demonstration_secondary=("Bank", 1, 2),
        )
        with TemporaryDirectory() as folder:
            runner = curriculum_fixtures.CurriculumTrainingTests().runner(Path(folder))
            stage = runner.config.stages[0]
            for action, actor, turn, legal, planned, adaptive, expected in (
                (2, 0, 3, True, False, None, True),
                (1, 0, 3, True, False, None, False),
                (1, 0, 3, False, False, None, None),
                (2, 0, 4, True, False, None, None),
                (2, 1, 3, True, False, None, None),
                (2, 0, 3, True, True, None, None),
                (2, 0, 3, True, False, "teacher", None),
                (2, 0, 3, True, False, "learned", None),
            ):
                with self.subTest(
                    action=action,
                    actor=actor,
                    turn=turn,
                    legal=legal,
                    planned=planned,
                    adaptive=adaptive,
                ):
                    mask = ordinary.legal_action_mask.clone()
                    mask[2] = legal
                    trajectory.decisions = (
                        replace(filler, scripted_filler=True),
                        replace(
                            taught,
                            upgrade_demonstration=True,
                            upgrade_demonstration_ranking=ranking,
                        ),
                        replace(
                            ordinary,
                            action_index=action,
                            acting_player_index=actor,
                            game_turn_number=turn,
                            legal_action_mask=mask,
                            route_planned=planned,
                            adaptive_goal_source=adaptive,
                        ),
                    )
                    row = runner._trajectory_row(
                        trajectory, descriptor, stage, "training", 0, None, 1
                    )
                    (goal,) = json.loads(row["upgrade_demonstration_rankings"])
                    self.assertIs(goal["planned_secondary_chosen_next"], expected)
                    self.assertEqual(
                        goal["other_upgrade_claims"], json.loads(json.dumps([asdict(secondary)]))
                    )


class UpgradeDemonstrationAlternativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.examples = (
            generate_upgrade_demonstration(1, 3, 127, "fresh", "Privilege", "place"),
            generate_upgrade_demonstration(1, 3, 128, "fresh", "Actions", "place"),
        )

    @staticmethod
    def decision_state(demo, *, final=False):
        game = deepcopy(demo.start_game)
        step = (
            len(demo.collector_actions) - 1
            if final
            else next(i for i, (_, _, teach) in enumerate(demo.collector_actions) if teach)
        )
        for _, index, _ in demo.collector_actions[:step]:
            game.apply_ai_action(index)
        actor, selected, teach = demo.collector_actions[step]
        if not teach:
            raise AssertionError("Expected an actual demonstration interaction")
        observation = ObservationEncoder().build(game)
        contexts = post_contexts_by_slot(game)
        mask = training_action_mask(
            game,
            disable_move_action=False,
            base_mask=observation.legal_action_mask,
            post_contexts=contexts,
            restrict_fresh_opening=True,
        )
        legal = tuple(mask.nonzero(as_tuple=False).flatten().tolist())
        groups = action_phase_selection_groups(game, legal, contexts) or tuple(
            (index,) for index in legal
        )
        position = next(i for i, group in enumerate(groups) if selected in group)
        return game, observation, mask, groups, position, actor, selected

    def test_identical_fresh_states_do_not_rank_one_valid_upgrade_lesson_against_the_other(self):
        first, second = self.examples
        state_a, state_b = map(self.decision_state, self.examples)
        game_a, observation_a, mask_a, groups_a, i_a, actor_a, index_a = state_a
        game_b, observation_b, mask_b, groups_b, i_b, actor_b, index_b = state_b
        self.assertEqual(observation_a.features.numel(), 4869)
        self.assertTrue(torch.equal(observation_a.features, observation_b.features))
        self.assertTrue(torch.equal(mask_a, mask_b))
        self.assertEqual(groups_a, groups_b)
        self.assertEqual((actor_a, actor_b), (0, 0))
        self.assertEqual(groups_a[i_a], (42, 43, 44))
        self.assertEqual(groups_b[i_b], (98, 99, 100))

        alternatives_a = _upgrade_demonstration_alternatives(
            game_a, groups_a, i_a, first.route_slot
        )
        alternatives_b = _upgrade_demonstration_alternatives(
            game_b, groups_b, i_b, second.route_slot
        )
        self.assertTrue(alternatives_a)
        self.assertTrue(alternatives_b)
        self.assertNotIn(groups_b[i_b], alternatives_a)
        self.assertNotIn(groups_a[i_a], alternatives_b)

        # Both valuable choices can be preferred to unproductive alternatives
        # without forcing mutually contradictory rankings on one observation.
        q_values = torch.zeros(ACTION_SPACE_SIZE)
        q_values[list(groups_a[i_a])] = 5.0
        q_values[list(groups_b[i_b])] = 5.0
        for observation, mask, selected, aliases, alternatives in (
            (observation_a, mask_a, index_a, groups_a[i_a], alternatives_a),
            (observation_b, mask_b, index_b, groups_b[i_b], alternatives_b),
        ):
            sample = replace(
                tiny_training_decisions(1)[0],
                observation=observation.features,
                legal_action_mask=mask,
                action_index=selected,
                equivalent_action_indices=aliases,
                upgrade_demonstration=True,
                upgrade_demonstration_alternative_groups=alternatives,
            )
            self.assertEqual(upgrade_demonstration_preference_loss(q_values, sample).item(), 0.0)

        # Diagnostic ranks still compare against ALL legal choices, even if
        # a legitimate competing upgrade route is excluded from supervision.
        grouped_scores = [0.0] * len(groups_a)
        grouped_scores[i_a], grouped_scores[i_b] = 1.0, 5.0
        selection = ActionSelection(
            index_a, False, 2, len(groups_a), groups_a[i_a], tuple(grouped_scores)
        )
        ranking = _upgrade_demonstration_ranking(
            game_a, 1, actor_a, PolicyTier(1, 2, 0.0), selection, i_a
        )
        self.assertEqual(ranking.legal_group_count, len(groups_a))
        self.assertEqual(ranking.model_rank, 2)
        self.assertEqual(ranking.chosen_q, 1.0)
        self.assertEqual(ranking.best_alternative_q, 5.0)
        self.assertEqual(ranking.q_gap, -4.0)
        self.assertTrue(ranking.top_k_eligible)

    def test_final_goal_claim_can_still_compare_against_ordinary_nonclaim_choices(self):
        for demo in self.examples:
            with self.subTest(ability=demo.ability):
                game, _, _, groups, position, _, selected = self.decision_state(demo, final=True)
                self.assertIsInstance(DEFAULT_ACTION_CODEC.decode(selected), RouteInteraction)
                alternatives = _upgrade_demonstration_alternatives(
                    game, groups, position, demo.route_slot, goal_claim=True
                )
                self.assertTrue(alternatives)
                self.assertTrue(
                    all(
                        isinstance(
                            DEFAULT_ACTION_CODEC.decode(index), (PostInteraction, IncomeInteraction)
                        )
                        or DEFAULT_ACTION_CODEC.decode(index)
                        == RouteInteraction(demo.route_slot, 0)
                        for group in alternatives
                        for index in group
                    )
                )
                self.assertNotIn(groups[position], alternatives)

    @staticmethod
    def manual_goal_state(map_num, prefix, selected):
        game = create_headless_game(map_num, 3, seed=124)
        game.set_interactive_errors(False)
        for index in prefix:
            assert game.ai_action_mask()[index]
            game.apply_ai_action(index)
            validate_game(game)
        observation = ObservationEncoder().build(game)
        mask = training_action_mask(
            game, disable_move_action=False, base_mask=observation.legal_action_mask
        )
        legal = tuple(mask.nonzero(as_tuple=False).flatten().tolist())
        groups = action_phase_selection_groups(game, legal) or tuple((index,) for index in legal)
        position = next(i for i, group in enumerate(groups) if selected in group)
        return game, groups, position

    def test_fresh_manual_goal_claims_rank_only_proved_useless_same_route_body(self):
        fixtures = (
            (1, (0, 1, 7, 8, 18, 19, 2), 376, 256, (301, 20, 308, 32), 500),
            (2, (37, 38, 43, 44, 48, 49, 39), 421, 267, (576, 322, 40, 326, 45), 650),
            (2, (37, 38, 43, 44, 48, 49, 39), 420, 267, (322, 40, 326, 45), 500),
            (3, (64, 65, 47, 48, 35, 36, 66), 460, 277, (327, 49, 319, 28, 737, 257), 500),
        )
        for map_num, prefix, selected, body, tail, expected in fixtures:
            with self.subTest(map=map_num, selected=selected):
                game, groups, position = self.manual_goal_state(map_num, prefix, selected)
                action = DEFAULT_ACTION_CODEC.decode(selected)
                original = pickle.dumps(game)
                original_rng = random.getstate()
                alternatives = _upgrade_demonstration_alternatives(
                    game, groups, position, action.route_slot, goal_claim=True
                )
                self.assertEqual(pickle.dumps(game), original)
                self.assertEqual(random.getstate(), original_rng)
                self.assertIn((body,), alternatives)
                self.assertEqual(
                    [
                        group
                        for group in alternatives
                        if isinstance(DEFAULT_ACTION_CODEC.decode(group[0]), RouteInteraction)
                    ],
                    [(body,)],
                )
                # All three seats complete two legitimate rounds. The ranking
                # addition changes neither the actual chosen claim nor its reward.
                fresh = create_headless_game(map_num, 3, seed=124)
                fresh.set_interactive_errors(False)
                trace = (*prefix, selected, *tail)
                useful = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
                    fresh, trace
                )
                self.assertEqual(useful.decisions[len(prefix)].immediate_reward, expected)
                self.assertEqual(useful.decisions[len(prefix)].setup_claim_eligible, True)
                bad_tail = tail[1:] if selected == 421 else tail
                bad = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
                    fresh, (*prefix, body, *bad_tail)
                )
                self.assertEqual(bad.decisions[len(prefix)].immediate_reward, -200)
                self.assertFalse(bad.decisions[len(prefix)].setup_claim_eligible)

    def test_goal_claim_never_ranks_body_that_scores_gains_marker_or_ends_game(self):
        prefix = (0, 1, 7, 8, 18, 19, 2)
        for benefit in ("own_points", "marker", "end"):
            with self.subTest(benefit=benefit):
                game, groups, position = self.manual_goal_state(1, prefix, 376)
                route = game.selected_map.routes[0]
                if benefit == "marker":
                    route.assign_map_new_bonus_marker(game.selected_map.bonus_marker_pool.pop())
                else:
                    player = game.players[0 if benefit == "own_points" else 1]
                    office = route.cities[0].offices[0]
                    office.controller = player
                    office.color = player.color
                    office.owner_piece_shape = office.shape
                    player.general_stock_squares -= 1
                    if benefit == "end":
                        player.score = 19
                validate_game(game)
                alternatives = _upgrade_demonstration_alternatives(
                    game, groups, position, 0, goal_claim=True
                )
                self.assertNotIn((256,), alternatives)

    def test_body_ranking_only_raises_demonstrated_upgrade_not_other_valid_choice(self):
        prefix = (37, 38, 43, 44, 48, 49, 39)
        game, groups, position = self.manual_goal_state(2, prefix, 420)
        alternatives = _upgrade_demonstration_alternatives(
            game, groups, position, 11, goal_claim=True
        )
        sample = replace(
            tiny_training_decisions(1)[0],
            action_index=420,
            equivalent_action_indices=(420,),
            upgrade_demonstration=True,
            upgrade_demonstration_alternative_groups=alternatives,
        )
        scores = torch.zeros(ACTION_SPACE_SIZE)
        scores[267] = 10  # Worthless body.
        scores[421] = 100  # Actual Actions upgrade, also valuable.
        scores.requires_grad_()
        loss = upgrade_demonstration_preference_loss(scores, sample)
        self.assertEqual(loss.item(), 11)
        loss.backward()
        self.assertEqual(scores.grad[420].item(), -1)
        self.assertEqual(scores.grad[267].item(), 0)
        self.assertEqual(scores.grad[421].item(), 0)
        self.assertEqual(torch.count_nonzero(scores.grad).item(), 1)
