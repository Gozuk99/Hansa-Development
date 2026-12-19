import contextlib
from io import StringIO
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import check_move_claim_pairs as cli
from tools.check_move_claim_pairs import CASES, PRACTICE_CASES, main, verify_pair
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

    def test_practice_seeds_are_distinct_and_verified(self):
        diagnostics = {verify_pair(case)["setup_seed"] for case in CASES}
        practice = {verify_pair(case)["setup_seed"] for case in PRACTICE_CASES}
        self.assertFalse(diagnostics & practice)
        self.assertEqual(len(practice), len(PRACTICE_CASES))

    def test_practice_requires_explicit_flag(self):
        with patch.object(cli, "save_move_claim_practice_position") as write:
            with contextlib.redirect_stdout(StringIO()):
                main([])
            write.assert_not_called()

    def test_managed_writes_only_enter_opt_in_pool(self):
        with TemporaryDirectory() as root:
            paths = cli.save_practice_pairs(root=root)
            self.assertEqual(len(paths), len(PRACTICE_CASES))
            self.assertEqual(paths, cli.save_practice_pairs(root=root))
            self.assertEqual(select_practice_positions(pool="all", root=root), [])
            rows = select_practice_positions(pool="move_claims", root=root)
            self.assertEqual({str(path) for path, _ in rows}, set(paths))
            self.assertEqual({game.seed for _, game in rows}, {case[2] for case in PRACTICE_CASES})
