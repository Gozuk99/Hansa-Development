"""Only actual new connections during a completed trajectory are reported."""

import copy
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from game.action_codec import DEFAULT_ACTION_CODEC
from game.structured_actions import RouteInteraction
from game.invariants import validate_game
from tests import test_earned_upgrade_reporting as fixtures
from tests import test_curriculum_training as curriculum_fixtures
from training.curriculum import StateDescriptor
from training.evaluation_records import save_evaluation_record
from training.targeted_state_generator import EndGameScenario, GenerationRequest, generate_state


class EarnedEastWestReportingTests(unittest.TestCase):
    def test_actual_claim_reports_earned_award_not_starting_award(self):
        for m in (1, 2, 3):
            with self.subTest(map=m):
                with mock.patch("training.targeted_state_generator.pause_training"):
                    generated = generate_state(
                        GenerationRequest(
                            59110 + 10 * m + 3,
                            EndGameScenario.EAST_WEST,
                            m,
                            3,
                            use_mission_cards=False,
                            use_emperors_favour=False,
                            use_promo_markers=False,
                            immediate_finish=True,
                            east_west_path_length="long",
                            prepared_route_full=True,
                        )
                    )
                game = generated.game
                actor = game.current_player
                prior = next(p for p in game.players if p is not actor)
                # A generated board may already have awarded another player.
                game.players_who_completed_east_west.add(prior)
                game.east_west_completed_count = len(game.players_who_completed_east_west)
                actor.score = 19
                validate_game(game)
                choice = None
                for action in game.get_legal_actions():
                    if not isinstance(action, RouteInteraction) or action.interaction_slot not in (
                        1,
                        2,
                    ):
                        continue
                    branch = copy.deepcopy(game)
                    branch.apply_structured_action(action)
                    if branch.players[actor.order - 1] in branch.players_who_completed_east_west:
                        choice = DEFAULT_ACTION_CODEC.encode(action)
                        break
                self.assertIsNotNone(choice)
                result = fixtures.EarnedUpgradeReportingTests().collect(game, prefix=(choice,))
                self.assertEqual(
                    result.earned_east_west_awards_by_seat,
                    tuple(int(p is actor) for p in game.players),
                )
                self.assertTrue(result.completed)

    def test_output_distinguishes_missing_zero_and_earned(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "results.csv"
            path.write_text(
                "game#,batch#,run_type,latest_loss\n1,1,training,123\n", encoding="utf-8"
            )
            runner = curriculum_fixtures.CurriculumTrainingTests().runner(
                root, curriculum_fixtures.FakeTrainer()
            )
            descriptor = StateDescriptor(curriculum_fixtures.VALIDATION_STATE, None, 1, 3, 1, "end")
            rows = []
            for number, awarded, complete, run in (
                (2, (0, 0, 0), True, "training"),
                (3, (1, 0, 1), True, "evaluation"),
                (4, (1, 0, 0), False, "training"),
            ):
                trajectory = curriculum_fixtures.completed_trajectory()
                trajectory.completed = complete
                if not complete:
                    trajectory.completion_reason = "action_limit"
                    trajectory.winner_indices = ()
                trajectory.earned_east_west_awards_by_seat = awarded
                trajectory.optional_goal_stats = {
                    "prestige_points_by_seat": (7, 0, 0) if number == 3 else (0, 0, 0),
                    "tiles_by_seat": (("+1Action",), (), ()) if number == 3 else ((), (), ()),
                    "mission_points_change_by_seat": (6, -1, 0)
                    if number == 3
                    else (None, None, None),
                }
                trajectory.observed_full_player_turns = 8
                trajectory.longest_claimless_player_turn_streak = 5
                trajectory.longest_all_move_player_turn_streak = 3
                row = runner._trajectory_row(
                    trajectory, descriptor, runner.config.stages[0], run, 0, None, number
                )
                rows.append(row)
                if number == 3:
                    archive = save_evaluation_record(
                        root / "records", descriptor.path, trajectory, row
                    )
                    payload = json.loads(gzip.decompress(archive.read_bytes()))
                    self.assertEqual(payload["earned_east_west_awards"], 2)
                    self.assertEqual(payload["earned_east_west_awards_by_seat"], [1, 0, 1])
                    self.assertEqual(
                        payload["optional_goal_stats"]["prestige_points_by_seat"], [7, 0, 0]
                    )
                    self.assertEqual(payload["longest_all_move_player_turn_streak"], 3)
            runner._append_csv(rows)
            with path.open(newline="", encoding="utf-8") as f:
                actual = list(csv.DictReader(f))
            self.assertEqual([r["earned_east_west_awards"] for r in actual], ["", "0", "2", ""])
            self.assertEqual(actual[2]["earned_east_west_awards_by_seat"], "[1,0,1]")
            self.assertEqual(actual[3]["earned_east_west_awards_by_seat"], "")
            self.assertEqual([r["earned_prestige_points"] for r in actual], ["", "0", "7", ""])
            self.assertEqual([r["earned_action_tiles"] for r in actual], ["", "0", "1", ""])
            self.assertEqual([r["mission_points_change"] for r in actual], ["", "", "5", ""])
            self.assertEqual(
                [r["longest_all_move_player_turn_streak"] for r in actual], ["", "3", "3", ""]
            )


if __name__ == "__main__":
    unittest.main()
