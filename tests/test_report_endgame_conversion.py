from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.structured_actions import RouteInteraction
from tools.report_endgame_conversion import batch_result, conversion_result, main
from training.balanced_state_generator import EndingCondition
from training.near_term_win import generate_near_term_win


def record_from_actions(start, actions):
    game = deepcopy(start)
    for player in game.players:
        player.messages_enabled = False
    for action in actions:
        game.apply_ai_action(action)
    return {
        "action_trace": actions,
        "completion_reason": "normal" if game.game_end else "action_limit",
        "scores": (
            [player.final_score for player in game.players]
            if game.game_end
            else list(game.projected_scores())
        ),
        "winner_seats": [player.order for player in game.end_the_game()] if game.game_end else [],
    }


class ReportEndgameConversionTests(unittest.TestCase):
    def position(self, seed, ending):
        witness = generate_near_term_win(seed, ending_condition=ending, max_attempts=1)
        for player in witness.game.players:
            player.messages_enabled = False
        return witness

    def test_real_engine_finishes_are_three_distinct_conversions(self):
        cases = (
            (14_000_042, EndingCondition.NEAR_SCORE, "score"),
            (10, EndingCondition.NEAR_BONUS_MARKERS, "bonus_markers"),
            (8, EndingCondition.NEAR_COMPLETED_CITIES, "full_cities"),
        )
        for seed, ending, trigger in cases:
            with self.subTest(ending=ending):
                witness = self.position(seed, ending)
                record = record_from_actions(witness.game, witness.action_indices)
                result = conversion_result(record, witness.game)
                self.assertEqual(result["status"], "converted")
                self.assertEqual(result["paid_actions_after_start"], 2)
                self.assertEqual(result["ending_triggers"], [trigger])
                self.assertEqual(result["winner_seats"], [result["starting_seat"]])

    def test_claiming_points_without_filling_the_last_city_is_unfinished(self):
        witness = self.position(8, EndingCondition.NEAR_COMPLETED_CITIES)
        claim_points = DEFAULT_ACTION_CODEC.encode(RouteInteraction(witness.target_route_slot, 0))
        actions = (*witness.action_indices[:-1], claim_points)
        result = conversion_result(record_from_actions(witness.game, actions), witness.game)
        self.assertEqual(result["status"], "unfinished")
        self.assertFalse(result["same_turn"])
        self.assertIsNone(result["paid_actions_after_start"])
        self.assertEqual(result["winner_seats"], [])
        self.assertEqual(result["ending_triggers"], [])

    def test_finishing_in_two_actions_for_another_seat_is_a_miss(self):
        witness = self.position(8, EndingCondition.NEAR_COMPLETED_CITIES)
        witness.game.players[1].score = 17
        record = record_from_actions(witness.game, witness.action_indices)
        result = conversion_result(record, witness.game)
        self.assertEqual(result["status"], "miss")
        self.assertEqual(result["paid_actions_after_start"], 2)
        self.assertEqual(result["winner_seats"], [2])
        self.assertEqual(result["ending_triggers"], ["full_cities"])

    def test_wrong_recorded_winner_is_rejected(self):
        witness = self.position(8, EndingCondition.NEAR_COMPLETED_CITIES)
        record = record_from_actions(witness.game, witness.action_indices)
        record["winner_seats"] = [2]
        with self.assertRaisesRegex(ValueError, "winners differ"):
            conversion_result(record, witness.game)

    def test_cli_does_not_load_model_and_prints_one_json_report(self):
        witness = self.position(10, EndingCondition.NEAR_BONUS_MARKERS)
        record = record_from_actions(witness.game, witness.action_indices)
        output = io.StringIO()
        with (
            patch(
                "tools.report_endgame_conversion.load_evaluation_record",
                return_value=(record, witness.game),
            ) as load,
            redirect_stdout(output),
        ):
            main(["game-1-known.json.gz"])
        load.assert_called_once_with(Path("game-1-known.json.gz"), restore_ai_model=False)
        self.assertEqual(json.loads(output.getvalue())["status"], "converted")


class BatchConversionTests(unittest.TestCase):
    def report_inputs(self, statuses, *, duplicate=False, wrong_batch=False):
        folder = Path("batch-7")
        paths = [folder / f"game-{n}-example.json.gz" for n in range(1, len(statuses) + 1)]
        records = [
            ({"game": 1 if duplicate else n, "batch": 8 if wrong_batch else 7}, {"status": status})
            for n, status in enumerate(statuses, 1)
        ]
        return folder, paths, records

    def test_batch_cli_keeps_misses_and_unfinished_separate(self):
        folder, paths, records = self.report_inputs(("converted", "miss", "unfinished"))
        output = io.StringIO()
        with (
            patch.object(Path, "glob", return_value=reversed(paths)),
            patch("tools.report_endgame_conversion._read_result", side_effect=records) as read,
            redirect_stdout(output),
        ):
            main(["--batch", str(folder)])
        report = json.loads(output.getvalue())
        self.assertEqual(report["archived_games"], 3)
        self.assertEqual(report["completed_games"], 2)
        self.assertEqual(report["converted"], 1)
        self.assertEqual(report["misses"], 1)
        self.assertEqual(report["unfinished_games"], 1)
        self.assertEqual(report["conversion_rate_among_completed"], 0.5)
        self.assertEqual([game["record"] for game in report["games"]], [p.name for p in paths])
        self.assertEqual([call.args[0] for call in read.call_args_list], paths)

    def test_no_completed_games_has_no_rate(self):
        folder, paths, records = self.report_inputs(("unfinished",))
        with (
            patch.object(Path, "glob", return_value=paths),
            patch("tools.report_endgame_conversion._read_result", side_effect=records),
        ):
            result = batch_result(folder)
        self.assertEqual(result["unfinished_games"], 1)
        self.assertIsNone(result["conversion_rate_among_completed"])

    def test_mixed_batches_and_duplicate_game_numbers_are_rejected(self):
        for kwargs in ({"duplicate": True}, {"wrong_batch": True}):
            with self.subTest(**kwargs):
                folder, paths, records = self.report_inputs(("converted", "miss"), **kwargs)
                with (
                    patch.object(Path, "glob", return_value=paths),
                    patch("tools.report_endgame_conversion._read_result", side_effect=records),
                    self.assertRaisesRegex(ValueError, "wrong batch or duplicate game number"),
                ):
                    batch_result(folder)
