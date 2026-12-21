from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from game.game_runner import create_headless_game, run_game
from game.persistence import save_game
from tools.fresh_city_control import count_winner_city_control, main
from training.evaluation_records import save_evaluation_record

from tests.htn_fixtures import rules_of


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
                **rules_of(result),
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

            mismatched = save_evaluation_record(
                root / "archive",
                snapshot,
                record,
                {**row, "game#": 4, "evaluation_suite_version": 10},
            )
            with self.assertRaisesRegex(ValueError, "multiple suite versions"):
                count_winner_city_control(path.parent, 1, 3)
            mismatched.unlink()

            save_evaluation_record(root / "archive", snapshot, record, {**row, "action_seed": 125})
            with self.assertRaisesRegex(ValueError, "Duplicate evaluation game 1"):
                count_winner_city_control(path.parent, 1, 3)

    def test_tile_filter_uses_exact_starting_pool_and_preserves_default_population(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "archive"
            selected = None
            marker_layouts = []
            for i, (favour, missions) in enumerate(
                ((True, False), (False, False), (False, True)), start=1
            ):
                options = {"use_emperors_favour": favour, "use_mission_cards": missions}
                seed = 123 + i
                start = create_headless_game(1, 3, seed=seed, **options)
                marker_layouts.append(
                    [
                        f"{slot}={route.bonus_marker.type}"
                        for slot, route in enumerate(start.selected_map.routes)
                        if route.bonus_marker is not None
                    ]
                )
                if favour:
                    selected = start.tile_pool[:]
                snapshot = save_game(start, root / f"fresh-{i}.hansa")
                result = run_game(1, 3, seed=seed, **options)
                for action in result.action_trace:
                    start.apply_ai_action(action)
                path = save_evaluation_record(
                    archive,
                    snapshot,
                    SimpleNamespace(
                        seat_tiers=(1, 1, 1),
                        final_scores=result.final_scores,
                        winner_indices=tuple(player.order - 1 for player in start.end_the_game()),
                        action_trace=result.action_trace,
                        **rules_of(result),
                    ),
                    {
                        "batch#": 1,
                        "game#": i,
                        "run": "evaluation_fresh",
                        "scenario": "",
                        "map": 1,
                        "player_count": 3,
                        "evaluation_suite_version": 11,
                        "state_seed": seed,
                        "action_seed": seed,
                        "retry_count": 0,
                        "completion_reason": "normal",
                    },
                )

            unfiltered = count_winner_city_control(path.parent, 1, 3)
            self.assertEqual(unfiltered["matched_games"], 3)
            self.assertEqual(unfiltered["suite_version"], 11)
            self.assertIsNone(unfiltered["starting_tiles"])
            self.assertIsNone(unfiltered["starting_markers"])
            self.assertEqual(
                unfiltered["marker_layout_cohorts"],
                sorted(
                    ({"markers": markers, "matched_games": 1} for markers in marker_layouts),
                    key=lambda record: record["markers"],
                ),
            )
            self.assertEqual(
                count_winner_city_control(path.parent, 1, 3, starting_tiles=[])["matched_games"],
                2,
            )
            output = StringIO()
            arguments = [str(path.parent), "--map", "1", "--players", "3"]
            for tile in reversed(selected):
                arguments.extend(("--tile", tile))
            with redirect_stdout(output):
                main(arguments)
            report = json.loads(output.getvalue())
            self.assertEqual(report["batch"], "batch-1")
            self.assertEqual(report["matched_games"], 1)
            self.assertEqual(report["starting_tiles"], sorted(selected))
            self.assertNotIn("mission", output.getvalue().lower())
            markers = marker_layouts[1]
            marker_args = [
                option for marker in reversed(markers) for option in ("--marker", marker)
            ]
            output = StringIO()
            with redirect_stdout(output):
                main([str(path.parent), "--map", "1", "--players", "3", *marker_args])
            report = json.loads(output.getvalue())
            self.assertEqual(report["starting_markers"], markers)
            self.assertEqual(report["matched_games"], 1)
            with redirect_stdout(StringIO()) as output:
                main([*arguments, *marker_args])
            self.assertEqual(json.loads(output.getvalue())["matched_games"], 0)
            with self.assertRaisesRegex(ValueError, "complete starting tile pool"):
                count_winner_city_control(path.parent, 1, 3, starting_tiles=selected[:1])
