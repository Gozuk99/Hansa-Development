import contextlib
from copy import deepcopy
from functools import cache
from io import StringIO
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import (
    action_phase_selection_groups,
    move_workflow_exploration_categories,
    post_contexts_by_slot,
)
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    ControlInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase
from training.self_play import (
    legal_normal_move_pickup_post_slots,
    move1_scaffold_action_mask,
    training_action_mask,
    training_move_scaffold_action_families,
)
from tools import check_move_claim_pairs as cli
from tools.check_move_claim_pairs import CASES, DEFAULT_PRACTICE_SEED, main, verify_pair
from tools.generate_move_claim_early import (
    MAX_REGIONAL_INTERACTIONS,
    MAX_REGIONAL_ROUND,
    board_fingerprint,
    generate_case,
    generate_regional_case,
    regional_transitions,
)
from training.practice_selection import select_practice_positions


# Corrected Britannia rules change the generated prefix; this seed still
# covers every regional transition and incompatible pickup destinations.
REGIONAL_COVERAGE_SEED = 922803
REGIONAL_HELD_OUT_SEED = 922806
# Cache only the immutable trace tuple; each test still replays its own game.
cached_regional_case = cache(generate_regional_case)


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

    def assert_regional_training_mask(self, game, trace):
        """Replay the actual training mask/scaffold and semantic action representatives."""
        for disable_move_action in (False, True):
            branch = deepcopy(game)
            contexts = post_contexts_by_slot(branch)
            capacity = None
            for step, index in enumerate(trace):
                mask = training_action_mask(
                    branch,
                    disable_move_action=disable_move_action,
                    move_general_stock_threshold=3,
                    post_contexts=contexts,
                )
                indices = tuple(mask.nonzero(as_tuple=False).flatten().tolist())
                if step == 0:
                    capacity = min(
                        branch.current_player.book,
                        len(
                            legal_normal_move_pickup_post_slots(
                                indices, contexts, branch.current_player
                            )
                        ),
                    )
                    self.assertEqual(capacity, 2)
                if branch.turn_phase is TurnPhase.MOVE_PIECES:
                    categories = move_workflow_exploration_categories(
                        branch, indices, post_contexts=contexts
                    )
                    pickups, placements = training_move_scaffold_action_families(
                        1,
                        len(branch.current_player.holding_pieces),
                        step >= 3,
                        capacity,
                        categories,
                        evaluation=False,
                    )
                    mask = move1_scaffold_action_mask(mask, pickups, placements)
                    if pickups and placements:
                        categories = (pickups,)
                    groups = tuple(group for category in categories for group in category)
                else:
                    groups = action_phase_selection_groups(branch, indices, contexts)
                self.assertTrue(mask[index], (step, index, disable_move_action))
                if groups:
                    self.assertIn(index, [group[0] for group in groups])
                branch.apply_ai_action(index)

    def test_regional_practice_earns_access_and_covers_supported_transitions(self):
        saved = []

        def capture(game, *, stage, discovery, root):
            self.assertEqual(stage, "early")
            self.assertIsNone(root)
            validate_loaded_game(game)
            saved.append((game, discovery))
            return discovery["trace_id"]

        with (
            patch.object(cli, "select_practice_positions", return_value=[]),
            patch.object(cli, "generate_regional_case", side_effect=cached_regional_case),
            patch.object(cli, "save_move_claim_practice_position", side_effect=capture),
        ):
            report = cli.save_practice_pairs(seed=REGIONAL_COVERAGE_SEED, britannia_regional=True)
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["training_readiness"], "not_verified")
        self.assertEqual(len(saved), 10)
        seed = cli.DEFAULT_REGIONAL_PRACTICE_SEED
        self.assertEqual(
            generate_regional_case(3, seed, "Wales", "Wales"),
            generate_regional_case(3, seed, "Wales", "Wales"),
        )
        self.assertEqual(
            {(row["players"], row["origin_region"], row["target_region"]) for _, row in saved},
            {
                (seats, origin, target or "England")
                for seats in (3, 4, 5)
                for origin, target in regional_transitions(seats)
            },
        )
        self.assertEqual(len({row["board_fingerprint"] for _, row in saved}), 10)
        self.assertEqual(len({(row["players"], row["setup_seed"]) for _, row in saved}), 10)
        self.assertEqual(
            {DEFAULT_ACTION_CODEC.decode(row["move_and_claim"][2]).shape for _, row in saved},
            {PieceShape.TRADER, PieceShape.MERCHANT},
        )
        self.assertTrue(any(row["incompatible_pickups"] for _, row in saved))
        for game, row in saved:
            with self.subTest(row=row["trace_id"]):
                self.assertEqual(row["setup_kind"], "regional_permission")
                self.assertLessEqual(row["round_number"], MAX_REGIONAL_ROUND)
                self.assertEqual(row["round_number"], game.round_number)
                self.assertLessEqual(len(row["prefix"]), MAX_REGIONAL_INTERACTIONS)
                self.assertTrue(all(not p.score and not p.actions_index for p in game.players))
                self.assertTrue(
                    any(
                        isinstance(DEFAULT_ACTION_CODEC.decode(i), RouteInteraction)
                        for i in row["prefix"]
                    )
                )
                self.assertEqual(row["movement_witness"], "book2_full_capacity_zero_general_stock")
                self.assertEqual(len(row["move_and_claim"]), 5)
                self.assertEqual(len(row["other_move"]), 4)
                self.assert_regional_training_mask(game, row["move_and_claim"])
                self.assert_regional_training_mask(game, row["other_move"])
                dest = row["incompatible_target_post"]
                for index in row["incompatible_pickups"]:
                    pickup = DEFAULT_ACTION_CODEC.decode(index)
                    branch = deepcopy(game)
                    self.assertIn(pickup, branch.get_legal_actions())
                    branch.apply_structured_action(pickup)
                    self.assertNotIn(
                        PostInteraction(dest, pickup.shape), branch.get_legal_actions()
                    )

    def test_regional_save_rejects_heldout_before_any_write(self):
        with (
            patch.object(cli, "select_practice_positions", return_value=[]),
            patch.object(cli, "generate_regional_case", side_effect=cached_regional_case),
            patch(
                "training.practice_overlap.verified_holdout",
                return_value=(frozenset({(3, 3, REGIONAL_HELD_OUT_SEED)}), None),
            ),
            patch.object(cli, "save_move_claim_practice_position") as write,
            self.assertRaisesRegex(ValueError, "belongs to held-out eval"),
        ):
            cli.save_practice_pairs(seed=REGIONAL_COVERAGE_SEED, britannia_regional=True)
        write.assert_not_called()

    def test_regional_option_requires_save_and_excludes_unsupported_scotland(self):
        with contextlib.redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            main(["--britannia-regional"])
        self.assertEqual(error.exception.code, 2)
        with self.assertRaisesRegex(ValueError, "supported"):
            generate_regional_case(3, 922800, "Scotland", None)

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
