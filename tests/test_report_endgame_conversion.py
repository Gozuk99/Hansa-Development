from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import GREEN_CITY_SLOT_START, green_city_catalogue
from game.loaded_state_validation import validate_loaded_game
from game.persistence import save_game
from game.structured_actions import CityInteraction, RouteInteraction
from tests.near_term_fixtures import shared_near_term_win
from tests.test_tactical_green_city import fixture as green_city_fixture
from tools.evaluation_suite import suite_fingerprint
from tools.report_endgame_conversion import batch_result, conversion_result, main
from training.balanced_state_generator import EndingCondition
from training.evaluation_records import save_evaluation_record
from training.near_term_win import generate_near_term_win

from tests.htn_fixtures import rules_of


def record_from_actions(start, actions):
    game = deepcopy(start)
    for player in game.players:
        player.messages_enabled = False
    for action in actions:
        game.apply_ai_action(action)
    return {
        "action_trace": actions,
        **rules_of(start),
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
        witness = shared_near_term_win(seed, ending_condition=ending, max_attempts=1)
        for player in witness.game.players:
            player.messages_enabled = False
        return witness

    def test_locked_batch_refuses_missing_duplicate_or_changed_starts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "archive"
            batch = archive / "batch-1"
            entries = []
            runs = []
            for number, seed in enumerate((8, 10), 1):
                ending = (EndingCondition.NEAR_COMPLETED_CITIES, EndingCondition.NEAR_BONUS_MARKERS)
                witness = self.position(seed, ending[number - 1])
                start = witness.game
                start_path = save_game(start, root / f"position-{number}.hansa")
                meta = root / f"position-{number}.json"
                meta.write_text("{}", encoding="utf-8")
                entries.append(
                    {
                        "name": start_path.stem,
                        "save_file": start_path.name,
                        "metadata_file": meta.name,
                        "scenario": "endgame",
                        "map_num": start.map_num,
                        "player_count": len(start.players),
                        "seed": start.seed + 100,
                        "setup_seed": start.seed,
                        "starting_seat": start.current_player.order,
                    }
                )
                # One newly tagged fixture and one older untagged fixture.
                if number == 1:
                    entries[-1]["ending_condition"] = "near_completed_cities"
                runs.append((start, start_path, witness.action_indices))

            def publish(number, run, actions=None, *, wrong_seed=False, **overrides):
                start, start_path, full_line = run
                actions = full_line if actions is None else actions
                record = record_from_actions(start, actions)
                return save_evaluation_record(
                    archive,
                    start_path,
                    SimpleNamespace(
                        action_trace=actions,
                        final_scores=record["scores"],
                        winner_indices=[seat - 1 for seat in record["winner_seats"]],
                        seat_tiers=[None] * len(start.players),
                        **rules_of(start),
                    ),
                    {
                        "batch#": 1,
                        "game#": number,
                        "run": "evaluation_mid_late_end",
                        "scenario": "endgame",
                        "map": start.map_num,
                        "player_count": len(start.players),
                        "evaluation_suite_version": 1,
                        "state_seed": start.seed + 100 + int(wrong_seed),
                        "action_seed": None,
                        "retry_count": 0,
                        "completion_reason": record["completion_reason"],
                        **overrides,
                    },
                )

            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(entries), encoding="utf-8")
            pinned = suite_fingerprint(root, entries)[0]
            options = {"manifest": manifest, "suite_sha256": pinned}
            publish(1, runs[0])
            with self.assertRaisesRegex(ValueError, "found 1 of 2"):
                batch_result(batch, **options)
            first_second = publish(2, runs[1], wrong_seed=True)
            with self.assertRaisesRegex(ValueError, "mismatched locked start"):
                batch_result(batch, **options)
            first_second.unlink()
            for field, header, wrong_value in (
                ("map_num", {"map": 3}, 3),
                ("player_count", {"player_count": 4}, 4),
                ("setup_seed", {}, -1),
            ):
                with self.subTest(field=field):
                    original = entries[1][field]
                    entries[1][field] = wrong_value
                    manifest.write_text(json.dumps(entries), encoding="utf-8")
                    wrong_pin = suite_fingerprint(root, entries)[0]
                    mislabeled = publish(2, runs[1], **header)
                    with self.assertRaisesRegex(ValueError, "mismatched locked start"):
                        batch_result(batch, manifest=manifest, suite_sha256=wrong_pin)
                    mislabeled.unlink()
                    entries[1][field] = original
            manifest.write_text(json.dumps(entries), encoding="utf-8")
            second = publish(2, runs[1])
            out = io.StringIO()
            with redirect_stdout(out):
                main(["--batch", str(batch), "--manifest", str(manifest), "--suite-sha256", pinned])
            report = json.loads(out.getvalue())
            self.assertEqual(report["expected_starts"], 2)
            self.assertIn("not a measure of model performance", report["diagnostic"])
            self.assertEqual(report["conversion_rate_among_completed"], 1)
            grouped = report["by_intended_ending_condition"]
            self.assertEqual(set(grouped), {"near_completed_cities", "unknown"})
            for group in grouped.values():
                self.assertEqual(group["completed_games"], 1)
                self.assertEqual(group["converted"], 1)
                self.assertEqual(group["conversion_rate_among_completed"], 1)
            self.assertEqual(report["games"][1]["intended_ending_condition"], "unknown")
            self.assertEqual(report["games"][1]["ending_triggers"], ["bonus_markers"])
            duplicate = publish(3, runs[0])
            with self.assertRaisesRegex(ValueError, "duplicate or mismatched"):
                batch_result(batch, **options)
            duplicate.unlink()
            second.unlink()
            publish(2, runs[1], ())
            incomplete = batch_result(batch, **options)
            self.assertIsNone(incomplete["conversion_rate_among_completed"])
            groups = incomplete["by_intended_ending_condition"]
            self.assertEqual(groups["unknown"]["unfinished_games"], 1)
            self.assertIsNone(groups["unknown"]["conversion_rate_among_completed"])
            self.assertEqual(groups["near_completed_cities"]["conversion_rate_among_completed"], 1)
            entries[0]["ending_condition"] = "invalid"
            manifest.write_text(json.dumps(entries), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid locked endgame ending_condition"):
                batch_result(
                    batch, manifest=manifest, suite_sha256=suite_fingerprint(root, entries)[0]
                )
            entries[0]["ending_condition"] = "near_completed_cities"
            manifest.write_text(json.dumps(entries), encoding="utf-8")
            meta.write_text('{"changed":true}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pinned SHA-256"):
                batch_result(batch, **options)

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

    def test_britannia_win_requires_collecting_the_final_marker(self):
        witness = generate_near_term_win(
            88, map_num=3, ending_condition=EndingCondition.NEAR_BONUS_MARKERS, max_attempts=1
        )
        start = witness.game
        self.assertEqual(start.projected_scores(), (32, 29, 32))
        self.assertFalse(start.selected_map.bonus_marker_pool)
        route = start.selected_map.routes[witness.target_route_slot]
        self.assertEqual([city.name for city in route.cities], ["Coventry", "Nottingham"])

        record = record_from_actions(start, witness.action_indices)
        result = conversion_result(record, deepcopy(start))
        self.assertEqual(result["status"], "converted")
        self.assertEqual(result["paid_actions_after_start"], 2)
        self.assertEqual(result["ending_triggers"], ["bonus_markers"])
        self.assertEqual(result["winner_seats"], [1])
        self.assertEqual(record["scores"], [33, 29, 32])

        start.selected_map.bonus_marker_pool.append(route.bonus_marker.type)
        route.bonus_marker = None
        route.has_bonus_marker = False
        validate_loaded_game(start)
        record = record_from_actions(start, witness.action_indices)
        result = conversion_result(record, start)
        self.assertEqual(result["status"], "unfinished")
        self.assertEqual(result["ending_triggers"], [])
        self.assertEqual(result["winner_seats"], [])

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


class ArchivedConversionTests(unittest.TestCase):
    def test_real_batch_distinguishes_follow_ups_and_engine_winners_on_all_maps(self):
        cases = (
            (1, 14_000_042, EndingCondition.NEAR_SCORE, "score"),
            (2, 20, EndingCondition.NEAR_SCORE, "score"),
            (2, 0, EndingCondition.NEAR_BONUS_MARKERS, "bonus_markers"),
            (2, 5, EndingCondition.NEAR_COMPLETED_CITIES, "full_cities"),
            (3, 2, EndingCondition.NEAR_SCORE, "score"),
            (3, 30, EndingCondition.NEAR_COMPLETED_CITIES, "full_cities"),
        )
        records = []
        for map_num, seed, ending, trigger in cases:
            make_witness = shared_near_term_win if map_num == 1 else generate_near_term_win
            witness = make_witness(seed, map_num=map_num, ending_condition=ending, max_attempts=1)
            start = witness.game
            actor = start.current_player.order
            records.append((start, witness.action_indices, "converted", 2, [actor], [trigger]))

        sacrifice = shared_near_term_win(
            8, ending_condition=EndingCondition.NEAR_COMPLETED_CITIES, max_attempts=1
        )
        tied = sacrifice.game
        tied.players[1].score += 3
        # The Minden claim gives seat 2 a point, but seat 3 wins the final 29–29 tie.
        replay = deepcopy(tied)
        for index in sacrifice.action_indices[:-1]:
            replay.apply_ai_action(index)
        rival = replay.players[1]
        score_before_claim = rival.score
        replay.apply_ai_action(sacrifice.action_indices[-1])
        self.assertEqual(rival.score, score_before_claim + 1)
        self.assertEqual([player.final_score for player in replay.players], [25, 29, 29])
        self.assertLess(replay.players[2].actions_index, rival.actions_index)
        records.append((tied, sacrifice.action_indices, "converted", 2, [3], ["full_cities"]))
        loss = deepcopy(tied)
        loss.players[1].score += 1
        records.append((loss, sacrifice.action_indices, "miss", 2, [2], ["full_cities"]))

        green, route, target = green_city_fixture(9)
        claim = RouteInteraction(green.selected_map.routes.index(route), 2)
        green_choice = CityInteraction(
            GREEN_CITY_SLOT_START
            + green_city_catalogue(green.selected_map.cities).index((target, "square"))
        )
        claim_index, green_index = map(DEFAULT_ACTION_CODEC.encode, (claim, green_choice))
        # The tenth full city triggers the ending, but the free green office must resolve.
        records.append((green, (claim_index,), "unfinished", 1, [], []))
        records.append((green, (claim_index, green_index), "converted", 1, [1], ["full_cities"]))

        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "archive"
            expected = {}
            for number, (start, indices, status, paid, winners, triggers) in enumerate(records, 1):
                record = record_from_actions(start, indices)
                self.assertEqual(record["winner_seats"], winners)
                trajectory = SimpleNamespace(
                    action_trace=indices,
                    final_scores=record["scores"],
                    winner_indices=[seat - 1 for seat in winners],
                    seat_tiers=[None] * len(start.players),
                    **rules_of(start),
                )
                start_file = save_game(start, root / f"start-{number}.hansa")
                output = save_evaluation_record(
                    archive,
                    start_file,
                    trajectory,
                    {
                        "batch#": 1,
                        "game#": number,
                        "run": "synthetic",
                        "scenario": "endgame",
                        "map": start.map_num,
                        "player_count": len(start.players),
                        "evaluation_suite_version": None,
                        "state_seed": start.seed,
                        "action_seed": None,
                        "retry_count": 0,
                        "completion_reason": record["completion_reason"],
                    },
                )
                expected[output.name] = (status, paid, winners, triggers)

            output = io.StringIO()
            with redirect_stdout(output):
                main(["--batch", str(archive / "batch-1")])

        report = json.loads(output.getvalue())
        self.assertEqual(report["archived_games"], 10)
        self.assertEqual(report["completed_games"], 9)
        self.assertEqual(report["converted"], 8)
        self.assertEqual(report["misses"], 1)
        self.assertEqual(report["unfinished_games"], 1)
        self.assertAlmostEqual(report["conversion_rate_among_completed"], 8 / 9)
        for game in report["games"]:
            with self.subTest(record=game["record"]):
                self.assertTrue(game["same_turn"])
                self.assertEqual(
                    (
                        game["status"],
                        game["paid_actions_after_start"],
                        game["winner_seats"],
                        game["ending_triggers"],
                    ),
                    expected[game["record"]],
                )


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
        self.assertNotIn("by_intended_ending_condition", report)
        self.assertEqual([game["record"] for game in report["games"]], [p.name for p in paths])
        self.assertEqual([call.args[0] for call in read.call_args_list], paths)

    def test_locked_groups_use_intended_condition_including_misses_and_unfinished(self):
        cases = (
            ("near_bonus_markers", "converted", ["score"]),
            ("near_bonus_markers", "miss", ["full_cities"]),
            ("near_score", "unfinished", []),
            ("near_completed_cities", "converted", ["full_cities"]),
            ("unknown", "miss", ["bonus_markers"]),
        )
        folder = Path("batch-7")
        paths, starts, records, results = [], {}, [], []
        for number, (condition, status, triggers) in enumerate(cases, 1):
            path = folder / f"game-{number}-example.json.gz"
            paths.append(path)
            source = f"start-{number}.hansa"
            digest = str(number)
            starts[digest] = (source, 1, 3, number, number + 100, 1), condition
            records.append(
                (
                    {
                        "game": number,
                        "batch": 7,
                        "start_sha256": digest,
                        "source": source,
                        "map": 1,
                        "player_count": 3,
                        "state_seed": number,
                        "scenario": "endgame",
                        "run": "evaluation_mid_late_end",
                    },
                    SimpleNamespace(
                        seed=number + 100,
                        map_num=1,
                        players=[None] * 3,
                        current_player=SimpleNamespace(order=1),
                    ),
                )
            )
            results.append({"status": status, "ending_triggers": triggers})
        with (
            patch.object(Path, "glob", return_value=paths),
            patch("tools.report_endgame_conversion._locked_starts", return_value=starts),
            patch("tools.report_endgame_conversion.load_evaluation_record", side_effect=records),
            patch("tools.report_endgame_conversion.conversion_result", side_effect=results),
        ):
            report = batch_result(folder, manifest=Path("manifest.json"), suite_sha256="pin")
        grouped = report["by_intended_ending_condition"]
        self.assertEqual(grouped["near_bonus_markers"]["completed_games"], 2)
        self.assertEqual(grouped["near_bonus_markers"]["misses"], 1)
        self.assertEqual(grouped["near_bonus_markers"]["conversion_rate_among_completed"], 0.5)
        self.assertEqual(grouped["near_score"]["unfinished_games"], 1)
        self.assertIsNone(grouped["near_score"]["conversion_rate_among_completed"])
        self.assertEqual(grouped["near_completed_cities"]["conversion_rate_among_completed"], 1)
        self.assertEqual(grouped["unknown"]["conversion_rate_among_completed"], 0)
        self.assertEqual(report["completed_games"], 4)
        self.assertIsNone(report["conversion_rate_among_completed"])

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
