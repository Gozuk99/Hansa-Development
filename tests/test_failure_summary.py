"""Failure review uses actual actions and the checked final board, not model guesses."""

import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from game.game_info import GREEN_CITY_SKIP_INDEX, apply_replay_action
from game.game_runner import create_headless_game, legal_action_indices, select_progress_action
from game.persistence import save_game
from tools.review_evaluation import summarize_failure


class FailureSummaryTests(unittest.TestCase):
    def test_retry_group_without_action_trace_is_not_a_replayable_failure(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "diagnostics.json").write_text(
                json.dumps({"failure_kind": "training_retry_exhaustion", "attempts": []}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "interaction-limit failure"):
                summarize_failure(folder)

    def test_replays_limit_and_refuses_changed_board_or_other_error(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            game = create_headless_game(3, 5, seed=124)
            save_game(game, folder / "source_state.hansa")
            game.set_interactive_errors(False)
            rng = Random(124)
            trace = []
            for _ in range(24):
                index = select_progress_action(game, legal_action_indices(game), rng)
                game.apply_ai_action(index)
                trace.append(index)
            self.assertFalse(game.game_end)
            save_game(game, folder / "latest_state.hansa")
            details = {
                "failure_kind": "interaction_limit",
                "map": 3,
                "player_count": 5,
                "turn_number": game.turn_number,
                "recorded_interactions": len(trace),
            }
            diagnostic = folder / "diagnostics.json"
            diagnostic.write_text(json.dumps(details), encoding="utf-8")
            (folder / "action_trace.json").write_text(json.dumps(trace), encoding="utf-8")

            before = {path.name: path.read_bytes() for path in folder.iterdir()}
            result = summarize_failure(folder)
            self.assertEqual(result["interactions"], len(trace))
            self.assertEqual(sum(result["interactions_by_phase"].values()), len(trace))
            self.assertGreater(result["turns_with_interactions"], 1)
            self.assertTrue(result["observable_board_match"])
            self.assertEqual(result["projected_scores"], list(game.projected_scores()))
            self.assertEqual(
                {path.name: path.read_bytes() for path in folder.iterdir()},
                before,
            )

            game.rng.random()
            save_game(game, folder / "latest_state.hansa")
            with self.assertRaisesRegex(ValueError, "saved observable board"):
                summarize_failure(folder)

            details["failure_kind"] = "no_replacement_route"
            diagnostic.write_text(json.dumps(details), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "interaction-limit failure"):
                summarize_failure(folder)

    def test_training_only_green_skip_is_replayed_without_a_model(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            game = create_headless_game(2, 3, seed=124)
            game.waiting_for_bm_green_city = True
            player = game.current_player
            player.general_stock_squares += player.personal_supply_squares
            player.personal_supply_squares = 0
            self.assertFalse(game.ai_action_mask()[GREEN_CITY_SKIP_INDEX])
            save_game(game, folder / "source_state.hansa")
            apply_replay_action(game, GREEN_CITY_SKIP_INDEX)
            self.assertFalse(game.game_end)
            save_game(game, folder / "latest_state.hansa")
            (folder / "diagnostics.json").write_text(
                json.dumps(
                    {
                        "failure_kind": "interaction_limit",
                        "map": 2,
                        "player_count": 3,
                        "turn_number": game.turn_number,
                        "recorded_interactions": 1,
                    }
                ),
                encoding="utf-8",
            )
            (folder / "action_trace.json").write_text(
                json.dumps([GREEN_CITY_SKIP_INDEX]), encoding="utf-8"
            )
            result = summarize_failure(folder)
            self.assertTrue(result["observable_board_match"])
            self.assertEqual(result["interactions"], 1)
            self.assertEqual(result["ordinary_actions"], {})
