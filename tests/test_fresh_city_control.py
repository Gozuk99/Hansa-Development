from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from game.game_runner import create_headless_game, run_game
from game.persistence import save_game
from tools.fresh_city_control import count_winner_city_control
from training.evaluation_records import save_evaluation_record


class FreshCityControlTests(unittest.TestCase):
    def test_counts_only_completed_fresh_games_and_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            start = create_headless_game(1, 3, seed=124)
            snapshot = save_game(start, root / "fresh.hansa")
            result = run_game(1, 3, seed=124)
            finished = result.replay_record()
            for action in finished.action_trace:
                start.apply_ai_action(action)
            winners = start.end_the_game()
            record = SimpleNamespace(
                seat_tiers=(1, 1, 1),
                final_scores=result.final_scores,
                winner_indices=tuple(player.order - 1 for player in winners),
                action_trace=result.action_trace,
            )
            row = {
                "batch#": 1,
                "game#": 1,
                "run": "evaluation_fresh",
                "scenario": "",
                "map": 1,
                "player_count": 3,
                "evaluation_suite_version": 11,
                "state_seed": 124,
                "action_seed": 124,
                "retry_count": 0,
                "completion_reason": "normal",
            }
            path = save_evaluation_record(root / "archive", snapshot, record, row)
            save_evaluation_record(
                root / "archive",
                snapshot,
                record,
                {**row, "game#": 2, "run": "evaluation_mid_late_end"},
            )
            save_evaluation_record(
                root / "archive",
                snapshot,
                record,
                {**row, "game#": 3, "completion_reason": "action_limit"},
            )

            report = count_winner_city_control(path.parent, 1, 3)
            self.assertEqual(report["matched_games"], 1)
            self.assertEqual(
                report["winner_controlled_games"],
                {
                    city.name: int(city.determine_controller() in winners)
                    for city in start.selected_map.cities
                },
            )
            self.assertEqual(count_winner_city_control(path.parent, 1, 4)["matched_games"], 0)

            save_evaluation_record(root / "archive", snapshot, record, {**row, "action_seed": 125})
            with self.assertRaisesRegex(ValueError, "Duplicate evaluation game 1"):
                count_winner_city_control(path.parent, 1, 3)
