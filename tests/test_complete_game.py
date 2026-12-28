import contextlib
import io
import json
import unittest
from unittest.mock import patch

from game.action_schema import action_schema_metadata
from game.game_info import Game
from game.game_runner import ReplayRecord, run_game
from map_data.map_attributes import Map
from notation.htn import HTNError, parse
from notation.replay import replay
from run_headless_game import main


class CompleteGameTests(unittest.TestCase):
    def test_known_seed_finishes_and_is_deterministic(self):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(
                Game, "get_legal_actions", autospec=True, side_effect=Game.get_legal_actions
            ) as legal,
        ):
            first = run_game(map_num=2, num_players=3, seed=124)
            second = run_game(map_num=2, num_players=3, seed=124)
        self.assertEqual(legal.call_count, first.action_count + second.action_count)
        self.assertEqual(first.terminal_reason, "game_end")
        self.assertEqual(first.action_trace, second.action_trace)
        self.assertEqual(first.final_scores, second.final_scores)

    def test_headless_cli_accepts_a_game_finishing_at_its_action_limit(self):
        with contextlib.redirect_stdout(io.StringIO()):
            reference = run_game(map_num=2, num_players=3, seed=126)
        args = ["run_headless_game.py", "--map", "2", "--players", "3", "--seed", "126"]
        for limit, complete in (
            (reference.action_count - 1, False),
            (reference.action_count, True),
        ):
            with (
                self.subTest(limit=limit),
                patch("sys.argv", [*args, "--max-actions", str(limit)]),
                contextlib.redirect_stdout(io.StringIO()) as output,
                contextlib.redirect_stderr(io.StringIO()) as error,
            ):
                if complete:
                    main()
                    self.assertIn(f"Actions: {limit}", output.getvalue())
                    self.assertIn("Terminal reason: game_end", output.getvalue())
                    self.assertIn(f"Final scores: {reference.final_scores}", output.getvalue())
                else:
                    with self.assertRaises(SystemExit) as stopped:
                        main()
                    self.assertEqual(stopped.exception.code, 1)
                    self.assertIn(f"did not finish within {limit} actions", error.getvalue())
                    self.assertNotIn("Final scores:", output.getvalue())

    def test_headless_cli_exports_the_previous_mixed_return_failure(self):
        from tests.htn_fixtures import rules_of

        args = ["run_headless_game.py", "--map", "1", "--players", "3", "--seed", "126"]
        with contextlib.redirect_stdout(io.StringIO()):
            reference = run_game(map_num=1, num_players=3, seed=126)
        with (
            patch("sys.argv", [*args, "--export-htn", "unused.htn"]),
            patch("run_headless_game.write_htn") as write_htn,
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()) as error,
        ):
            main()
        self.assertIn("Terminal reason: game_end", output.getvalue())
        self.assertIn(f"Final scores: {reference.final_scores}", output.getvalue())
        self.assertEqual(error.getvalue(), "")
        write_htn.assert_called_once()
        imported = replay(parse(write_htn.call_args.args[1]), **rules_of(reference)).game
        self.assertTrue(imported.game_end)
        self.assertEqual(tuple(p.final_score for p in imported.players), reference.final_scores)

    def test_headless_cli_reports_completed_game_when_htn_cannot_export(self):
        args = ["run_headless_game.py", "--map", "1", "--players", "3", "--seed", "126"]
        with (
            patch("sys.argv", [*args, "--export-htn", "unused.htn"]),
            patch(
                "run_headless_game.export_base_game",
                side_effect=HTNError("Unsupported Move: every piece returned to its original post"),
            ),
            patch("run_headless_game.write_htn") as write_htn,
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()) as error,
            self.assertRaises(SystemExit) as stopped,
        ):
            main()
        self.assertEqual(stopped.exception.code, 1)
        self.assertIn("Terminal reason: game_end", output.getvalue())
        self.assertIn("Final scores:", output.getvalue())
        self.assertIn("HTN export failed:", error.getvalue())
        self.assertIn("every piece returned to its original post", error.getvalue())
        write_htn.assert_not_called()

    def test_replay_preserves_optional_setup(self):
        supply = [
            marker
            for marker, count in Map.STANDARD_BONUS_MARKER_SUPPLY.items()
            for _ in range(count)
        ]
        supply[-1] = "BlockTradeRoute"
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_game(
                map_num=1,
                num_players=3,
                seed=124,
                use_mission_cards=True,
                use_emperors_favour=True,
                bonus_marker_supply=iter(supply),
            )
            record = ReplayRecord.from_dict(
                json.loads(json.dumps(result.replay_record().to_dict()))
            )
            self.assertTrue(record.use_mission_cards)
            self.assertTrue(record.use_emperors_favour)
            self.assertEqual(record.bonus_marker_supply, tuple(supply))
            with patch.object(
                Game, "get_legal_actions", autospec=True, side_effect=Game.get_legal_actions
            ) as legal:
                game = record.replay()
            self.assertEqual(legal.call_count, len(record.action_trace))
        self.assertTrue(game.game_end)
        self.assertTrue(game.use_mission_cards)
        self.assertTrue(game.use_emperors_favour)
        self.assertEqual(tuple(player.final_score for player in game.players), result.final_scores)

    def test_replay_reads_legacy_record_with_default_setup(self):
        data = {
            **action_schema_metadata(),
            "map_num": 2,
            "num_players": 3,
            "seed": 124,
            "action_trace": [],
        }
        self.assertEqual(ReplayRecord.from_dict(data), ReplayRecord(2, 3, 124, ()))

    def test_complete_smoke_games_cover_each_map_and_player_count(self):
        cases = (
            (1, 3, 124),
            (2, 4, 125),
            (3, 5, 125),
        )
        for map_num, num_players, seed in cases:
            with self.subTest(map_num=map_num, num_players=num_players, seed=seed):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = run_game(map_num, num_players, seed)
                self.assertEqual(result.terminal_reason, "game_end")


if __name__ == "__main__":
    unittest.main()
