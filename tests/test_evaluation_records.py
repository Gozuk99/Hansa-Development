from contextlib import redirect_stdout
from dataclasses import replace
import gzip
from io import StringIO
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch

from ai.ai_model import HansaNN
from game.action_validation import state_fingerprint
from game.game_config import GameConfiguration, PlayerControl
from game.game_info import Game
from game.persistence import load_game, save_game
from tests.action_helpers import evaluation_state
from tests.test_curriculum_training import (
    FakeTrainer,
    TestRunner,
    deadlocked_trajectory,
    completed_trajectory,
)
from tools.review_evaluation import _turn_summary, main, review, suggestions, summarize
from tools.run_curriculum_training import parse_args
from training.curriculum import CurriculumConfig, StateDescriptor
from training.evaluation_records import load_evaluation_record, save_evaluation_record
from training.self_play import SelfPlayTrainer, TrainingConfig


class TurnSummaryTests(unittest.TestCase):
    def test_counts_exact_repeats_for_the_same_seat_in_fully_seen_turns(self):
        self.assertEqual(
            _turn_summary(
                [
                    (31, 0, 0, "actions", 600),
                    (32, 1, 1, "actions", 700),
                    (32, 1, 0, "displacement", 202),
                    (33, 0, 0, "actions", 600),
                    (34, 1, 1, "actions", 700),
                    (34, 1, 0, "displacement", 202),
                    (35, 0, 0, "actions", 600),
                ]
            ),
            {
                "turns_with_interactions": 5,
                "fully_observed_turns": 3,
                "repeated_turn_sequences": 1,
            },
        )


class EvaluationRecordTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.archive = self.root / "records"

    def runner(self, trainer):
        return TestRunner(
            trainer,
            CurriculumConfig(training_games_per_batch=1, update_batch_size=1),
            checkpoint_path=self.root / "checkpoint.pth",
            playable_model_path=self.root / "playable.pth",
            csv_path=self.root / "results.csv",
            temporary_directory=self.root / "states",
            failure_directory=self.root / "failures",
            evaluation_suite_directory=self.root / "evaluation",
            backup_directory=self.root / "backups",
            evaluation_record_directory=self.archive,
        )

    def test_cli_default_records_only_evaluations_and_can_be_disabled(self):
        self.assertFalse(parse_args([]).no_evaluation_records)
        self.assertTrue(parse_args(["--no-evaluation-records"]).no_evaluation_records)
        trainer = FakeTrainer()
        self.runner(trainer).run()
        self.assertEqual(trainer.evaluation_calls, [False, True])
        paths = list(self.archive.glob("batch-*/*.json.gz"))
        self.assertEqual(len(paths), 1)
        record, _ = load_evaluation_record(paths[0])
        self.assertEqual(record["game"], 2)
        self.assertEqual(record["batch"], 1)
        self.assertEqual(record["run"], "evaluation_mid_late_end")

    def test_retry_keeps_only_accepted_trace_and_actual_seed(self):
        trainer = FakeTrainer()
        runner = self.runner(trainer)
        runner.batch_number = 1
        with patch.object(
            trainer, "collect_game", side_effect=[deadlocked_trajectory(), completed_trajectory()]
        ):
            rows, _, incomplete = runner._collect_evaluation(runner.config.stages[0], self.root)
        self.assertEqual(incomplete, 1)
        (path,) = self.archive.glob("batch-*/*.json.gz")
        record, _ = load_evaluation_record(path)
        self.assertEqual(record["retry_count"], 1)
        self.assertEqual(record["action_seed"], rows[0]["action_seed"])
        self.assertEqual(record["completion_reason"], "normal")

    def test_record_failure_does_not_change_training_or_prevent_checkpoint(self):
        trainer = FakeTrainer()
        runner = self.runner(trainer)
        messages = []
        runner.progress_callback = messages.append
        with patch("training.curriculum.save_evaluation_record", side_effect=OSError("disk full")):
            runner.run()
        self.assertTrue(any("disk full" in line for line in messages))
        self.assertEqual(trainer.update_calls, 1)
        self.assertTrue(runner.checkpoint_path.exists())
        self.assertIn("evaluation_", runner.csv_path.read_text(encoding="utf-8"))

    def test_recording_is_passive_and_replay_starts_from_exact_saved_position(self):
        trainer = SelfPlayTrainer(
            model=HansaNN(), config=TrainingConfig(seed=234, disable_move_action=False)
        )
        runner = self.runner(trainer)
        runner.batch_number = 1
        start = evaluation_state("map1_3p_near_score")
        runner.evaluation_record_directory = None
        _, baseline, _ = runner._collect_evaluation(runner.config.stages[0], self.root)
        self.assertFalse(self.archive.exists())
        before = trainer.rng.getstate(), random.getstate(), torch.get_rng_state()
        runner.evaluation_record_directory = self.archive
        rows, recorded, _ = runner._collect_evaluation(runner.config.stages[0], self.root)
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0].action_trace, baseline[0].action_trace)
        self.assertEqual(recorded[0].final_scores, baseline[0].final_scores)
        self.assertEqual(trainer.rng.getstate(), before[0])
        self.assertEqual(random.getstate(), before[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), before[2]))
        (path,) = self.archive.glob("batch-*/*.json.gz")
        record, game = load_evaluation_record(path)
        self.assertEqual(record["action_trace"], list(recorded[0].action_trace))
        self.assertEqual(game.turn_number, load_game(start).turn_number)
        self.assertGreater(game.turn_number, 1)
        final = review(path, emit=lambda _: None)
        self.assertTrue(final.game_end)
        self.assertEqual([p.final_score for p in final.players], record["scores"])
        summary = summarize(path)
        self.assertEqual(summary["completion_reason"], record["completion_reason"])
        self.assertEqual(summary["interactions"], len(record["action_trace"]))
        self.assertGreaterEqual(summary["turns_with_interactions"], 1)
        self.assertLessEqual(summary["turns_with_interactions"], summary["interactions"])
        partial = review(path, step=1, emit=lambda _: None)
        game.apply_ai_action(record["action_trace"][0])
        self.assertEqual(state_fingerprint(partial), state_fingerprint(game))
        with self.assertRaisesRegex(ValueError, "Step"):
            review(path, step=-1, emit=lambda _: None)
        save_evaluation_record(self.archive, start, recorded[0], {**rows[0], "game#": 99})
        self.assertEqual(len(list((self.archive / "starts").glob("*.hansa"))), 1)
        self.assertEqual(len(list(self.archive.glob("batch-*/*.json.gz"))), 2)

    def test_suggestions_are_legal_and_do_not_advance_the_board(self):
        game = load_game(evaluation_state("map1_3p_near_score"))
        before = state_fingerprint(game)
        model = HansaNN()
        ranked = suggestions(game, model, 5)
        self.assertEqual(len(ranked), 5)
        self.assertEqual(ranked, sorted(ranked, key=lambda item: -item[1]))
        legal = game.ai_action_mask()
        for group, _ in ranked:
            self.assertTrue(all(legal[index] for index in group))
        self.assertEqual(before, state_fingerprint(game))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_partial_fresh_game_is_not_reported_as_a_win(self):
        start = evaluation_state("map3_5p_fresh_mixed")
        trainer = SelfPlayTrainer(
            model=HansaNN(), config=TrainingConfig(max_actions=3, disable_move_action=False)
        )
        trajectory = trainer.collect_game(start, evaluation=True, capture_action_limit=True)
        self.assertEqual(trajectory.completion_reason, "action_limit")
        runner = self.runner(trainer)
        row = runner._trajectory_row(
            trajectory,
            StateDescriptor(start, None, 3, 5, 124, evaluation_set="fresh"),
            runner.config.stages[0],
            "evaluation",
            0,
            None,
            1,
        )
        game = load_game(start)
        game.configuration = replace(
            game.configuration,
            player_controls=(PlayerControl.EASY,) + (PlayerControl.HUMAN,) * 4,
        )
        start = save_game(game, self.root / "ai-seat.hansa")
        path = save_evaluation_record(self.archive, start, trajectory, row)
        messages = []
        model_path = self.root / "requested.pth"
        model_path.touch()
        with (
            patch.object(GameConfiguration, "_load_ai_model", side_effect=AssertionError),
            patch("ai.ai_model.HansaNN") as model,
            patch("tools.review_evaluation.suggestions", return_value=[]) as rank,
            redirect_stdout(StringIO()) as output,
        ):
            game = review(path, emit=messages.append)
            main([str(path)])
            model.assert_not_called()
            self.assertIn("unfinished", output.getvalue())
            main([str(path), "--step", "0", "--top", "2", "--model", str(model_path)])
        model.assert_called_once_with()
        model.return_value.load_model.assert_called_once_with(model_path)
        self.assertIs(rank.call_args.args[1], model.return_value)
        self.assertFalse(game.game_end)
        self.assertIn("unfinished", messages[-1])
        self.assertNotIn("winners", messages[-1])
        self.assertEqual(len(messages), len(trajectory.action_trace) + 2)

    def test_load_uses_verified_start_even_if_original_is_replaced(self):
        self.runner(FakeTrainer()).run()
        (path,) = self.archive.glob("batch-*/*.json.gz")
        (start,) = (self.archive / "starts").glob("*.hansa")
        original = start.read_bytes()
        expected = load_game(start, restore_ai_model=False)
        expected.set_interactive_errors(False)
        replacement = save_game(Game(2, 4, seed=42), self.root / "replacement.hansa")
        replacement_bytes = replacement.read_bytes()

        def replace_original_then_load(verified_path, *, restore_ai_model):
            self.assertNotEqual(verified_path, start)
            start.write_bytes(replacement_bytes)
            self.assertEqual(verified_path.read_bytes(), original)
            self.assertFalse(restore_ai_model)
            return load_game(verified_path, restore_ai_model=restore_ai_model)

        with patch("training.evaluation_records.load_game", side_effect=replace_original_then_load):
            _, game = load_evaluation_record(path, restore_ai_model=False)
        self.assertEqual(start.read_bytes(), replacement_bytes)
        self.assertEqual(state_fingerprint(game), state_fingerprint(expected))

    def test_corrupt_or_incompatible_archives_fail_before_loading_the_save(self):
        self.runner(FakeTrainer()).run()
        (path,) = self.archive.glob("batch-*/*.json.gz")
        original = path.read_bytes()
        record = json.loads(gzip.decompress(original))
        with patch("training.evaluation_records.load_game") as load:
            for field, value, message in (
                ("action_schema_version", -1, "incompatible action schema"),
                ("action_trace", [], "checksum mismatch"),
            ):
                with self.subTest(field=field):
                    path.write_bytes(gzip.compress(json.dumps({**record, field: value}).encode()))
                    with self.assertRaisesRegex(ValueError, message):
                        load_evaluation_record(path)
            path.write_bytes(original)
            (start,) = (self.archive / "starts").glob("*.hansa")
            start.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "starting save checksum mismatch"):
                load_evaluation_record(path)
            load.assert_not_called()
