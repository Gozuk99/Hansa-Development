"""Pairing, completion, and candidate output for explicit saved practice."""

from contextlib import redirect_stderr
import io
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from game.game_config import GameConfiguration
from game.game_runner import create_headless_game
from game.structured_actions import IncomeInteraction
from tools import train_saved_positions as cli
from training.practice_positions import save_practice_position
from training.self_play import SelfPlayTrainer, TrainingConfig


class FixedScores(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.zeros(768))

    def forward(self, observations):
        return self.scores.expand(len(observations), -1)


class SavedPracticeTests(unittest.TestCase):
    def test_real_collector_forces_distinct_groups_and_does_not_change_start(self):
        game = create_headless_game(1, 3, 101)
        trainer = SelfPlayTrainer(FixedScores(), TrainingConfig(max_actions=1))
        actions = []
        for rank in (1, 2):
            trainer.rng.seed(124)
            run = trainer.collect_game(game, saved_practice_rank=rank, saved_practice_top_k=2)
            self.assertFalse(run.completed)
            actions.append(run.action_trace[0])
        self.assertNotEqual(*actions)
        self.assertEqual(game.current_player.paid_actions_spent_this_turn, 0)
        with self.assertRaisesRegex(ValueError, "training rank"):
            trainer.collect_game(game, evaluation=True, saved_practice_rank=1)

    def fixture(self, completed, action, *, winner=(0,)):
        return SimpleNamespace(
            completed=completed,
            decisions=(object(),) if completed else (),
            action_trace=(action,),
            winner_indices=winner,
            completion_reason="game_end" if completed else "action_limit",
        )

    def test_only_full_pairs_train_and_each_arm_shares_seed(self):
        draws, trained, log = [], [], []
        rng = Random()
        results = iter(
            (
                self.fixture(True, 10),
                self.fixture(False, 11),
                self.fixture(True, 12),
                self.fixture(True, 13),
            )
        )

        def collect(_game, *, saved_practice_rank, saved_practice_top_k):
            draws.append((rng.random(), saved_practice_rank, saved_practice_top_k))
            return next(results)

        trainer = SimpleNamespace(rng=rng, collect_game=collect, update_model=trained.append)
        groups = cli.practice(
            trainer, [("a", object()), ("b", object())], choices=2, seed=124, show=log.append
        )
        self.assertEqual(groups, 1)
        self.assertEqual([[x.action_trace[0] for x in group] for group in trained], [[12, 13]])
        self.assertEqual(
            [draw[0] for draw in draws], [Random(124).random()] * 2 + [Random(125).random()] * 2
        )
        self.assertTrue(any("1/2 finished; no training" in line for line in log))

    def test_cli_rejects_explicit_display_only_duplicate_before_loading_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = GameConfiguration(seed=101)
            first = save_practice_position(config.create_game(), stage="early", root=root)
            quiet = config.create_game()
            quiet.set_interactive_errors(False)
            other = save_practice_position(quiet, stage="early", root=root)
            self.assertNotEqual(first, other)
            candidate = root / "candidate.pth"
            with (
                patch("training.practice_positions.PRACTICE_ROOT", root),
                patch.object(cli.SelfPlayTrainer, "from_checkpoint") as load,
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                cli.main(
                    [
                        "--checkpoint",
                        str(root / "never-opened.pth"),
                        "--output",
                        str(candidate),
                        str(first),
                        str(other),
                    ]
                )
            self.assertIn("same saved position was selected twice", errors.getvalue())
            load.assert_not_called()
            self.assertFalse(candidate.exists())

    def test_cli_rejects_legacy_britannia_midturn_before_loading_model(self):
        game = create_headless_game(
            3, 3, 101, explicit_bonus_end_turn=False, britannia_rules_version=0
        )
        income = next(a for a in game.get_legal_actions() if isinstance(a, IncomeInteraction))
        game.apply_structured_action(income)
        self.assertEqual(game.current_player.paid_actions_spent_this_turn, 1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = save_practice_position(game, stage="early", root=root)
            original = path.read_bytes()
            candidate = root / "candidate.pth"
            with (
                patch("training.practice_positions.PRACTICE_ROOT", root),
                patch.object(cli.SelfPlayTrainer, "from_checkpoint") as load,
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                cli.main(
                    [
                        "--checkpoint",
                        str(root / "never-opened.pth"),
                        "--output",
                        str(candidate),
                        str(path),
                    ]
                )
            self.assertIn(path.name, errors.getvalue())
            self.assertIn("Cannot change Britannia rules midway through a turn", errors.getvalue())
            load.assert_not_called()
            self.assertFalse(candidate.exists())
            self.assertEqual(path.read_bytes(), original)

    def test_unfiltered_pool_uses_selection_seed_but_explicit_filters_keep_order(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "candidate.pth"
            args = [
                "--checkpoint",
                "source.pth",
                "--output",
                str(output),
                "--pool",
                "manual",
                "--seed",
                "321",
            ]
            with patch.object(cli, "select_practice_positions", return_value=[]) as select:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cli.main(args)
                self.assertEqual(select.call_args.kwargs["selection_seed"], 321)
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cli.main([*args, "--map", "2"])
                self.assertIsNone(select.call_args.kwargs["selection_seed"])

    def test_cli_requires_new_output_and_publishes_only_finished_candidate(self):
        def write_candidate(path):
            path.write_bytes(b"synthetic candidate")
            return path

        trainer = SimpleNamespace(model=SimpleNamespace(save_model=write_candidate))
        game = create_headless_game(1, 3, 101)
        with TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source.pth"
            source.write_bytes(b"untouched checkpoint")
            output = base / "candidate.pth"
            args = ["--checkpoint", str(source), "--output", str(output), "fresh-board.hansa"]
            with (
                patch.object(
                    cli,
                    "load_practice_position",
                    return_value=(game, {"payload_sha256": "fixture"}),
                ),
                patch.object(cli, "verify_practice_disjoint") as held_out,
                patch.object(cli.SelfPlayTrainer, "from_checkpoint", return_value=trainer) as load,
                patch.object(cli, "practice", side_effect=(0, 1)),
            ):
                with self.assertRaises(SystemExit):
                    cli.main(args)
                self.assertFalse(output.exists())
                cli.main(args)
                self.assertEqual(output.read_bytes(), b"synthetic candidate")
                with self.assertRaises(SystemExit):
                    cli.main(args)
                self.assertEqual(source.read_bytes(), b"untouched checkpoint")
                self.assertEqual(load.call_count, 2)
                self.assertEqual(held_out.call_count, 2)
