"""Track advances are telemetry only, with no credit for generated or forced upgrades."""

from copy import deepcopy
import csv
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import torch

from ai.ai_model import HansaNNOutput
from game.action_schema import ACTION_SPACE_SIZE
from game.game_runner import create_headless_game, select_progress_action
from game.invariants import validate_game
from map_data.constants import (
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    PRIVILEGE_COLORS,
)
from map_data.map_attributes import BonusMarker
from tests import test_self_play_training as fixtures
from tools.chart_training_results import build_dashboard, read_results
from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig
from training.upgrade_demonstrations import generate_upgrade_demonstration


def tracks(player):
    # Independent expected-state reading, including duplicate displayed track values.
    return (
        player.actions_index,
        BANK_MAX_VALUES.index(player.bank),
        BOOK_OF_KNOWLEDGE_MAX_VALUES.index(player.book),
        PRIVILEGE_COLORS.index(player.privilege),
        player.keys_index,
    )


class TrainableProbe(fixtures.TinyDualHead):
    def forward(self, observations):
        return super().forward(observations[:, :3])


class EarnedUpgradeReportingTests(unittest.TestCase):
    def collect(self, state, *, prefix=(), demo=None, suppress_telemetry=False, learn=False):
        game = deepcopy(state)
        trainer = SelfPlayTrainer(
            model=TrainableProbe(),
            config=TrainingConfig(seed=124, max_actions=2500, disable_move_action=False),
        )
        with torch.no_grad():
            for parameter in trainer.model.parameters():
                parameter.fill_(0.1)
        rng = Random(124)
        scores = torch.arange(ACTION_SPACE_SIZE, dtype=torch.float32).unsqueeze(0)
        trace = []
        expected = [[0] * 5 for _ in game.players]
        original_apply = game._apply_prevalidated_ai_action

        def apply(index, mask):
            before = tuple(tracks(player) for player in game.players)
            actor = game.active_player
            original_apply(index, mask)
            after = tuple(tracks(player) for player in game.players)
            trace.append(index)
            for seat, (old, new) in enumerate(zip(before, after)):
                if len(trace) <= len(demo.collector_actions if demo else ()):
                    continue
                delta = tuple(b - a for a, b in zip(old, new))
                if any(delta):
                    self.assertEqual(seat, actor)
                for ability, count in enumerate(delta):
                    expected[seat][ability] += count

        def choose(values, legal_indices, tier, equivalent_groups=None, semantic_q_scores=None):
            legal = tuple(int(i) for i in legal_indices)
            groups = tuple((i,) for i in legal) if equivalent_groups is None else equivalent_groups
            values_by_group = (
                trainer._group_mean_scores(values, groups)
                if semantic_q_scores is None
                else tuple(semantic_q_scores)
            )
            index = (
                prefix[len(trace)]
                if len(trace) < len(prefix)
                else select_progress_action(game, legal, rng)
            )
            self.assertIn(index, legal)
            selected = next(pos for pos, group in enumerate(groups) if index in group)
            return ActionSelection(
                index,
                False,
                trainer._model_rank(values_by_group, selected),
                len(groups),
                groups[selected],
                values_by_group,
            )

        kwargs = {}
        if demo:
            kwargs = {
                "upgrade_demonstration_actions": demo.collector_actions,
                "upgrade_demonstration_goal": (
                    demo.actor_index,
                    demo.ability,
                    demo.track_before,
                    demo.track_after,
                ),
            }

        from contextlib import nullcontext

        with (
            mock.patch("training.self_play.load_game", return_value=game),
            mock.patch.object(game, "_apply_prevalidated_ai_action", side_effect=apply),
            mock.patch.object(
                trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
            ),
            mock.patch.object(trainer, "_select_action", side_effect=choose),
            mock.patch("training.self_play._record_earned_upgrades")
            if suppress_telemetry
            else nullcontext(),
        ):
            result = trainer.collect_game("unused", capture_action_limit=True, **kwargs)
        self.assertTrue(result.completed, result.completion_reason)
        self.assertEqual(tuple(trace), result.action_trace)
        if not suppress_telemetry:
            self.assertEqual(result.earned_upgrades_by_seat, tuple(map(tuple, expected)))
        if learn:
            loss = trainer.update_model((result,), curriculum_maturities=("fresh",))
            return result, trainer, loss
        return result

    def test_completed_games_across_all_maps_omit_lesson_and_generated_levels(self):
        for map_num, ability, stage, mode in (
            (1, "Actions", "fresh", "place"),
            (2, "Bank", "mid", "displace"),
            (3, "Book", "early", "move"),
        ):
            with self.subTest(map=map_num):
                demo = generate_upgrade_demonstration(map_num, 3, 124, stage, ability, mode)
                forced = self.collect(demo.start_game, demo=demo)
                ordinary = self.collect(demo.start_game, prefix=demo.action_trace)
                self.assertEqual(forced.action_trace[: len(demo.action_trace)], demo.action_trace)
                self.assertEqual(ordinary.action_trace[: len(demo.action_trace)], demo.action_trace)
                # Full actual game-state verification happens inside collect.
                self.assertGreater(sum(map(sum, ordinary.earned_upgrades_by_seat)), 0)

    def test_duplicate_displayed_actions_step_and_unearned_start_levels(self):
        game = create_headless_game(1, 3, seed=124)
        actor = game.current_player
        actor.perform_upgrade("Actions")
        actor.start_turn()
        actor.perform_upgrade("Bank")
        self.assertEqual((actor.actions, actor.actions_index), (3, 1))
        game.selected_map.bonus_marker_pool.remove("UpgradeAbility")
        actor.bonus_markers.append(BonusMarker("UpgradeAbility", owner=actor))
        game.apply_ai_action(594)
        validate_game(game)
        choice = next(
            720 + i
            for i, city in enumerate(game.selected_map.upgrade_cities)
            if city.upgrade_type == "Actions"
        )
        trial = deepcopy(game)
        trial.apply_ai_action(choice)
        self.assertEqual((trial.current_player.actions, trial.current_player.actions_index), (3, 2))
        result = self.collect(game, prefix=(choice,))
        self.assertGreaterEqual(result.earned_upgrades_by_seat[0][0], 1)
        self.assertLessEqual(result.earned_upgrades_by_seat[0][1], len(BANK_MAX_VALUES) - 2)

    def test_permanent_marker_counts_only_real_privilege_advance(self):
        for maxed in (False, True):
            with self.subTest(maxed=maxed):
                game = fixtures.SelfPlayTrainingTests()._permanent_claim_fixture(3, "+1Priv")
                if maxed:
                    for _ in range(3):
                        game.current_player.perform_upgrade("Privilege")
                result = self.collect(game, prefix=(258,))
                count = result.earned_upgrades_by_seat[0][3]
                if maxed:
                    self.assertEqual(count, 0)
                else:
                    self.assertGreaterEqual(count, 1)

    def test_telemetry_does_not_change_choice_or_reward(self):
        demo = generate_upgrade_demonstration(1, 3, 124, "fresh", "Actions", "place")
        first, measured, measured_loss = self.collect(demo.start_game, demo=demo, learn=True)
        control, unmeasured, control_loss = self.collect(
            demo.start_game, demo=demo, suppress_telemetry=True, learn=True
        )
        self.assertEqual(measured_loss, control_loss)
        self.assertEqual(measured.rng.getstate(), unmeasured.rng.getstate())
        self.assertGreater(measured.progress.training_updates, 0)
        for name, weight in measured.model.state_dict().items():
            self.assertTrue(torch.equal(weight, unmeasured.model.state_dict()[name]))
        for key, state in measured.optimizer.state_dict()["state"].items():
            for field, value in state.items():
                self.assertTrue(
                    torch.equal(value, unmeasured.optimizer.state_dict()["state"][key][field])
                )
        self.assertEqual(first.action_trace, control.action_trace)
        self.assertEqual(first.seat_tiers, control.seat_tiers)
        self.assertEqual(first.final_scores, control.final_scores)
        self.assertEqual(first.terminal_rewards, control.terminal_rewards)
        self.assertEqual(
            [d.reward_to_go for d in first.decisions],
            [d.reward_to_go for d in control.decisions],
        )
        self.assertTrue(
            all(
                torch.equal(a.legal_action_mask, b.legal_action_mask)
                for a, b in zip(first.decisions, control.decisions)
            )
        )

    def test_historical_blank_unknown_measured_zero_and_eval_separate(self):
        zero = [[0] * 5 for _ in range(3)]
        measured = [[1, 0, 2, 0, 1], [0] * 5, [0, 1, 0, 1, 0]]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "results.csv"
            fields = (
                "game#",
                "batch#",
                "run",
                "scenario",
                "player_count",
                "tier_to_seat_assignments",
                "completion_reason",
                "earned_upgrades_by_seat",
            )
            with path.open("w", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(fields)
                writer.writerows(
                    (
                        (1, 100, "training_fresh", "", 3, "[1,3,5]", "normal", ""),
                        (
                            2,
                            101,
                            "training_fresh",
                            "",
                            3,
                            "[3,5,1]",
                            "normal",
                            json.dumps(measured),
                        ),
                        (3, 102, "training_early", "", 3, "[1,3,5]", "normal", json.dumps(zero)),
                        (
                            4,
                            101,
                            "evaluation_fresh",
                            "",
                            3,
                            "[1,3,5]",
                            "normal",
                            json.dumps(measured),
                        ),
                        (
                            5,
                            102,
                            "training_end",
                            "",
                            3,
                            "[1,3,5]",
                            "action_limit",
                            json.dumps(measured),
                        ),
                    )
                )
            rows, series, counts = read_results(path, 100)
            groups = counts["earned_upgrade_groups"]
            self.assertEqual(counts["earned_upgrade_coverage"]["training", "unknown"], 1)
            self.assertEqual(counts["earned_upgrade_coverage"]["training", "known"], 2)
            self.assertEqual(groups["training", "overall", "all", "All players"]["player_games"], 6)
            self.assertEqual(groups["training", "stage_tier", "fresh", "T3"]["totals"], measured[0])
            self.assertEqual(groups["evaluation", "tier", "all", "T1"]["totals"], measured[0])
            self.assertEqual(groups["training", "stage", "early", "Early"]["totals"], [0] * 5)
            self.assertNotIn(("training", "stage", "end", "End"), groups)
            html = build_dashboard(rows, series, counts, path)
            self.assertIn("Measured 2 completed games; 1 historical/unknown excluded", html)
            self.assertIn("Measured 1 completed games; 0 historical/unknown excluded", html)
            self.assertIn("By starting stage and tier", html)
            self.assertEqual(counts["earned_upgrade_batches"]["training", 101]["player_games"], 3)
            self.assertEqual(
                counts["earned_upgrade_batches"]["evaluation", 101]["totals"], [1, 1, 2, 1, 1]
            )
            self.assertNotIn("All-stage ability averages by batch", html)
            self.assertIn("data-overview-stage", html)
            self.assertIn("data-overview-metric", html)
            self.assertIn("<th>Players counted</th>", html)
            self.assertIn("<strong>2.00 avg</strong><br><span>6 total</span>", html)
            self.assertNotIn("<th>Player-games</th>", html)
