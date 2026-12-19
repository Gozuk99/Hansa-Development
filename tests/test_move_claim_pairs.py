import contextlib
from io import StringIO
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.structured_actions import ControlInteraction, PostInteraction
from tools import check_move_claim_pairs as cli
from tools.check_move_claim_pairs import CASES, DEFAULT_PRACTICE_SEED, main, verify_pair
from tools.generate_move_claim_early import board_fingerprint, generate_case
from training.practice_selection import select_practice_positions


class MoveClaimPairsTests(unittest.TestCase):
    def test_fixtures_replay_both_branches_and_repeat_exactly(self):
        first = [verify_pair(case) for case in CASES]
        self.assertEqual(first, [verify_pair(case) for case in CASES])
        self.assertEqual({pair["phase"] for pair in first}, {"early", "mid", "late"})
        self.assertEqual({pair["map"] for pair in first}, {1, 2, 3})
        self.assertEqual(len({pair["trace_id"] for pair in first}), len(first))
        for pair in first:
            self.assertEqual(pair["move_and_claim"][0], pair["other_move"][0])
            self.assertNotEqual(pair["move_and_claim"][1], pair["other_move"][1])

    def test_no_matching_board_rejects_invalid_trace(self):
        board, seats, seed, phase, _, suffix = CASES[1]
        with self.assertRaisesRegex(ValueError, "expected phase"):
            verify_pair((board, seats, seed, phase, (), suffix))

    def test_cli_outputs_only_requested_pair_and_refuses_unknown_seed(self):
        seed = CASES[0][2]
        with contextlib.redirect_stdout(StringIO()) as result:
            main(["--seed", str(seed)])
        manifest = json.loads(result.getvalue())
        self.assertEqual(manifest["purpose"], "move_claim_diagnostic")
        self.assertEqual([pair["setup_seed"] for pair in manifest["pairs"]], [seed])
        with contextlib.redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            main(["--seed", "0"])
        self.assertEqual(error.exception.code, 2)

    def test_early_pairs_cover_each_map_and_player_count(self):
        fingerprints = set()
        for board in (1, 2, 3):
            for seats in (3, 4, 5):
                with self.subTest(board=board, seats=seats):
                    seed = DEFAULT_PRACTICE_SEED + 1
                    case = generate_case(board, seats, seed)
                    self.assertEqual(case, generate_case(board, seats, seed))
                    game, pair = cli._verify_pair(case)
                    self.assertLessEqual(game.round_number, 3)
                    self.assertEqual(pair["leader_points"], 0)
                    self.assertEqual(pair["control"], "other_route")
                    self.assertTrue(
                        all(
                            isinstance(
                                DEFAULT_ACTION_CODEC.decode(index),
                                (PostInteraction, ControlInteraction),
                            )
                            for index in pair["prefix"]
                        )
                    )
                    fingerprints.add(board_fingerprint(game))
        self.assertEqual(len(fingerprints), 9)

    def test_different_seeds_produce_different_piece_layouts(self):
        seed = DEFAULT_PRACTICE_SEED + 1
        games = [cli._verify_pair(generate_case(2, 4, value))[0] for value in (seed, seed + 1)]
        self.assertNotEqual(board_fingerprint(games[0]), board_fingerprint(games[1]))

    def test_missing_cells_are_reported_without_fallback_or_writes(self):
        with (
            patch.object(cli, "select_practice_positions", return_value=[]),
            patch.object(cli, "generate_case", return_value=None) as generate,
            patch.object(cli, "verify_practice_disjoint"),
            patch.object(cli, "save_move_claim_practice_position") as write,
        ):
            result = cli.save_practice_pairs(count=2)
        self.assertEqual(result["saved"], [])
        self.assertEqual(len(result["missing"]), 9)
        self.assertTrue(all(cell["found"] == 0 for cell in result["missing"]))
        self.assertEqual(generate.call_count, 9 * 2 * cli.ATTEMPTS_PER_POSITION)
        write.assert_not_called()

    def test_practice_requires_explicit_flag(self):
        with patch.object(cli, "save_move_claim_practice_position") as write:
            with contextlib.redirect_stdout(StringIO()):
                main([])
            write.assert_not_called()

    def test_managed_writes_only_enter_opt_in_pool(self):
        with TemporaryDirectory() as root:
            report = cli.save_practice_pairs(root=root)
            self.assertEqual(len(report["saved"]), 9)
            self.assertEqual(report["missing"], [])
            self.assertEqual(report, cli.save_practice_pairs(root=root))
            self.assertEqual(select_practice_positions(pool="all", root=root), [])
            rows = select_practice_positions(pool="move_claims", root=root)
            self.assertEqual({str(path) for path, _ in rows}, set(report["saved"]))
            self.assertEqual(len({board_fingerprint(game) for _, game in rows}), 9)

    def test_overlap_rejection_happens_before_any_write(self):
        with (
            patch.object(cli, "select_practice_positions", return_value=[]),
            patch.object(
                cli, "verify_practice_disjoint", side_effect=ValueError("held-out overlap")
            ),
            patch.object(cli, "save_move_claim_practice_position") as write,
            self.assertRaisesRegex(ValueError, "held-out overlap"),
        ):
            cli.save_practice_pairs()
        write.assert_not_called()
