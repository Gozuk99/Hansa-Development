"""Verify opt-in #71 practice generation without training or model loading."""

from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from tools import generate_training_states as cli
from training.practice_positions import load_practice_position
from training.practice_selection import select_practice_positions
from training.targeted_state_generator import StateGenerationError


BASE_ARGS = [
    "--near-term-win-practice",
    "--map",
    "1",
    "--players",
    "3",
    "--scenario",
    "near_score",
    "--seed",
    "10",
]


class NearTermPracticeCLITests(unittest.TestCase):
    def test_cli_saves_verified_engine_witness_in_managed_end_stage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save = partial(cli._save_near_term_win_practice, root=root)
            args = [
                "--near-term-win-practice",
                "--map",
                "3",
                "--players",
                "5",
                "--scenario",
                "near_score",
                "--seed",
                "960035116",
            ]
            with (
                patch.object(cli, "_save_near_term_win_practice", new=save),
                redirect_stdout(StringIO()) as output,
            ):
                cli.main(args)
            report = json.loads(output.getvalue())
            self.assertEqual(report["training_readiness"], "not_verified")
            self.assertIn("hide early placements", report["warning"])
            self.assertIn("hide Move", report["warning"])
            self.assertIn("Existing practice pools do not select", report["warning"])
            self.assertEqual(len(report["saved"]), 1)
            saved = report["saved"][0]
            self.assertEqual(saved["requested_seed"], 960_035_116)
            self.assertEqual(saved["setup_seed"], 961_035_119)
            path = Path(saved["path"])
            self.assertEqual(path.parent, root / "near_term_wins" / "map3" / "5p")
            self.assertTrue(path.name.startswith("end-"))
            game, metadata = load_practice_position(path, root=root)
            self.assertEqual(metadata["stage"], "end")
            self.assertEqual(metadata["source"], "near_term_wins")
            self.assertFalse(select_practice_positions(pool="move_claims", root=root))
            self.assertFalse(select_practice_positions(pool="all", root=root))
            with self.assertRaisesRegex(ValueError, "Choose a practice pool"):
                select_practice_positions(pool="near_term_wins", root=root)
            discovery = metadata["discovery"]
            self.assertEqual(discovery["ending_condition"], "near_score")
            self.assertEqual(discovery["setup_seed"], game.seed)
            actor = game.current_player
            paid = actor.paid_actions_spent_this_turn
            actor.messages_enabled = False
            for index in discovery["proof_action_indices"]:
                self.assertIs(game.current_player, actor)
                self.assertIn(DEFAULT_ACTION_CODEC.decode(index), game.get_legal_actions())
                game.apply_ai_action(index)
            self.assertTrue(game.game_end)
            self.assertEqual(game.end_the_game(), [actor])
            self.assertEqual(actor.paid_actions_spent_this_turn - paid, 2)

    def test_preflights_all_generation_actual_seeds_and_held_out_overlap_before_save(self):
        args = cli.parse_args([*BASE_ARGS, "--count", "2", "--held-out-suite", "private-suite"])
        first = SimpleNamespace(
            game=SimpleNamespace(
                map_num=1, players=[None] * 3, seed=100, current_player=SimpleNamespace(order=1)
            ),
            target_route_slot=0,
            action_indices=(1, 2),
        )
        second = SimpleNamespace(
            game=SimpleNamespace(
                map_num=1, players=[None] * 3, seed=101, current_player=SimpleNamespace(order=2)
            ),
            target_route_slot=1,
            action_indices=(3, 4),
        )
        cases = (
            ([first, StateGenerationError("no witness")], None, "no witness"),
            ([first, first], None, "repeat an actual setup seed"),
            ([first, second], ValueError("held-out eval"), "held-out eval"),
        )
        for generated, guard_error, message in cases:
            with (
                self.subTest(message=message),
                patch.object(cli, "generate_near_term_win", side_effect=generated) as generate,
                patch.object(cli, "verify_practice_disjoint", side_effect=guard_error) as guard,
                patch.object(cli, "save_near_term_win_practice_position") as save,
            ):
                with self.assertRaisesRegex((ValueError, StateGenerationError), message):
                    cli._save_near_term_win_practice(args)
                save.assert_not_called()
                self.assertEqual(generate.call_count, 2)
                self.assertTrue(
                    all(
                        call.kwargs["include_upgrade_distractor"]
                        for call in generate.call_args_list
                    )
                )
                if guard_error is None:
                    guard.assert_not_called()
                else:
                    guard.assert_called_once()
                    self.assertEqual(
                        [game.seed for game in guard.call_args.args[0]], [100, 101]
                    )
                    self.assertEqual(guard.call_args.args[1], [Path("private-suite")])

    def test_incompatible_cli_flags_fail_before_generation(self):
        conflicts = (
            ("--eval",),
            ("--fresh-eval",),
            ("--map2-opening-practice",),
            ("--upgrade-claim-practice",),
            ("--output", "somewhere-else"),
            ("--mission-cards", "on"),
            ("--emperors-favour", "on"),
            ("--promo-markers", "on"),
            ("--immediate-finish",),
            ("--prepared-route", "full"),
            ("--east-west-path-length", "short"),
            ("--scenario", "east_west"),
            ("--map", "random"),
            ("--players", "random"),
            ("--count", "0"),
            ("--count", "6"),
            ("--seed", "-1"),
        )
        with patch.object(cli, "generate_near_term_win") as generate:
            for flags in conflicts:
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    cli.main([*BASE_ARGS, *flags])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli.main(BASE_ARGS[:-2])
            with self.assertRaises(SystemExit):
                cli.main(["--held-out-suite", "private-suite"])
        generate.assert_not_called()
        self.assertEqual(cli.parse_args([]).seed, 1)
        with redirect_stdout(StringIO()) as output, self.assertRaises(SystemExit) as exited:
            cli.parse_args(["--help"])
        self.assertEqual(exited.exception.code, 0)
        self.assertIn("training readiness not verified", " ".join(output.getvalue().split()))


if __name__ == "__main__":
    unittest.main()
