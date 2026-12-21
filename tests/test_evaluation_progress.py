"""Verify progress summaries using real engine interactions and trusted temporary records."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_runner import create_headless_game, legal_action_indices, select_progress_action
from game.persistence import save_game
from game.structured_actions import IncomeInteraction, PostInteraction
from tools.review_evaluation import (
    _progress_events,
    _progress_snapshot,
    summarize,
    summarize_failure,
)
from training.evaluation_records import save_evaluation_record


def _record(folder, start, game, trace, *, scores=None):
    trajectory = SimpleNamespace(
        seat_tiers=(1,) * len(game.players),
        final_scores=tuple(game.projected_scores() if scores is None else scores),
        winner_indices=(),
        action_trace=trace,
    )
    row = {
        "batch#": 1,
        "game#": 1,
        "run": "evaluation_fresh",
        "scenario": "",
        "map": game.map_num,
        "player_count": len(game.players),
        "evaluation_suite_version": 11,
        "state_seed": game.seed,
        "action_seed": 124,
        "retry_count": 0,
        "completion_reason": "action_limit",
    }
    return save_evaluation_record(folder, start, trajectory, row)


class EvaluationProgressTests(unittest.TestCase):
    def test_interior_income_and_placement_turns_and_archive_verification(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            folder = Path(directory)
            game = create_headless_game(1, 3, seed=124)
            start = save_game(game, folder / "start.hansa")
            trace = []
            for _ in range(7):
                choices = [
                    (index, DEFAULT_ACTION_CODEC.decode(index))
                    for index in legal_action_indices(game)
                ]
                if game.current_player_index == 1:
                    index = next(
                        i for i, action in choices if isinstance(action, IncomeInteraction)
                    )
                else:
                    index = next(
                        i
                        for i, action in choices
                        if isinstance(action, PostInteraction)
                        and game.post_context(action.post_slot)[1].owner is None
                    )
                game.apply_ai_action(index)
                trace.append(index)
            self.assertEqual(game.turn_number, 4)
            path = _record(folder / "records", start, game, trace)
            before = {file: file.read_bytes() for file in folder.rglob("*") if file.is_file()}
            result = summarize(path)
            self.assertEqual(result["completion_reason"], "action_limit")
            self.assertEqual(result["fully_observed_turns"], 2)
            self.assertEqual(result["fully_observed_turns_without_progress"], 1)
            self.assertEqual(result["longest_run_without_progress"], 1)
            self.assertEqual(
                result["fully_observed_turns_with_progress_by_kind"]["route_occupancy_increased"], 1
            )
            self.assertEqual(
                {file: file.read_bytes() for file in folder.rglob("*") if file.is_file()}, before
            )
            bad = _record(folder / "records", start, game, trace, scores=[999] * 3)
            with self.assertRaisesRegex(ValueError, "scores or winners differ"):
                summarize(bad)

    def test_failure_and_evaluation_share_progress_criteria(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            folder = Path(directory)
            game = create_headless_game(1, 3, seed=124)
            start = save_game(game, folder / "source_state.hansa")
            rng = Random(124)
            trace = []
            for _ in range(24):
                index = select_progress_action(game, legal_action_indices(game), rng)
                game.apply_ai_action(index)
                trace.append(index)
            self.assertFalse(game.game_end)
            save_game(game, folder / "latest_state.hansa")
            (folder / "diagnostics.json").write_text(
                json.dumps(
                    {
                        "failure_kind": "interaction_limit",
                        "map": game.map_num,
                        "player_count": len(game.players),
                        "turn_number": game.turn_number,
                        "recorded_interactions": len(trace),
                    }
                ),
                encoding="utf-8",
            )
            (folder / "action_trace.json").write_text(json.dumps(trace), encoding="utf-8")
            evaluation = summarize(_record(folder / "records", start, game, trace))
            failure = summarize_failure(folder)
            for field in (
                "fully_observed_turns",
                "fully_observed_turns_with_progress_by_kind",
                "fully_observed_turns_without_progress",
                "longest_run_without_progress",
                "repeated_turn_sequences",
                "repeated_route_layouts_on_next_same_seat_turn",
            ):
                self.assertEqual(evaluation[field], failure[field])
            counts = evaluation["fully_observed_turns_with_progress_by_kind"]
            self.assertGreater(counts["route_claimed"], 0)
            self.assertGreater(counts["office_established"], 0)
            self.assertGreater(counts["marker_inventory_changed"], 0)

    def test_keys_track_step_counts_when_multiplier_does_not_change(self):
        with redirect_stdout(StringIO()):
            game = create_headless_game(1, 3, seed=124)
            player = game.current_player
            player.upgrade_keys()
            before = _progress_snapshot(game)
            multiplier = player.keys
            player.upgrade_keys()
            self.assertEqual(player.keys, multiplier)
            events = _progress_events(before, _progress_snapshot(game), False)
            self.assertTrue(events["ability_advanced"])
            self.assertFalse(events["prestige_changed"])
