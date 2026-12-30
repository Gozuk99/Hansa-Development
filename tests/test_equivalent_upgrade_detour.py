"""Manual fresh openings and completed proofs of equivalent upgrade detours."""

import unittest

from game.game_runner import create_headless_game
from map_data.map_attributes import BonusMarker
from game.loaded_state_validation import validate_loaded_game
from tests import test_self_play_training as sp_tests
from training.linked_setup_credit import allocate_linked_credits


class EquivalentUpgradeDetourTests(unittest.TestCase):
    FRESH_UPGRADE_CLAIM = 50 + 450
    # Winning claim retains actual VP, ordinary claim, and released piece.
    WINNING_UPGRADE_CLAIM = 100 + 50 + 25
    LATE_FREE_UPGRADE = 25 + 750 / 20

    # Four complete, manually played rounds and the first two seats of round 5.
    # Players choose Actions / Bank / Book, then additional real upgrades.
    PREFIX = (
        37,
        38,
        40,
        41,
        66,
        67,
        39,
        421,
        37,
        42,
        424,
        68,
        462,
        576,
        38,
        39,
        576,
        40,
        576,
        66,
        420,
        85,
        86,
        41,
        42,
        67,
        68,
        87,
        490,
        576,
        425,
        0,
        1,
    )
    BOOK_TRANSFER = (66, 67, 68, 69, 70, 71)

    def game(self):
        game = create_headless_game(2, 3, seed=124)
        game.set_interactive_errors(False)
        return game

    def collect(self, game, sequence, completed=False):
        return sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, sequence, completed=completed, evaluation=not completed
        )

    def test_manual_equivalent_detour_preserves_direct_reward_and_placements(self):
        direct = self.collect(self.game(), self.PREFIX + (462, 66))
        detour = self.collect(self.game(), self.PREFIX + self.BOOK_TRANSFER + (464,))
        self.assertEqual(direct.spent_action_count, detour.spent_action_count)
        direct_claim = direct.decisions[len(self.PREFIX)]
        detour_claim = detour.decisions[-1]
        self.assertEqual(
            (direct_claim.immediate_reward, detour_claim.immediate_reward),
            (self.FRESH_UPGRADE_CLAIM, self.FRESH_UPGRADE_CLAIM),
        )
        self.assertEqual(direct_claim.setup_claim_receipts, detour_claim.setup_claim_receipts)
        self.assertEqual(tuple(row[0] for row in detour_claim.setup_claim_receipts), (19, 25, 26))
        self.assertEqual(
            allocate_linked_credits(direct.decisions),
            allocate_linked_credits(detour.decisions),
        )
        self.assertTrue(detour_claim.receives_terminal_credit)
        self.assertTrue(all(not row.receives_terminal_credit for row in detour.decisions[-7:-1]))

    def test_different_upgrade_retains_move_teaching(self):
        # Move from the complete Book route to a genuinely different,
        # previously emptied Privilege route.
        result = self.collect(self.game(), self.PREFIX + (66, 67, 68, 85, 86, 87, 490))
        self.assertEqual(result.decisions[-1].immediate_reward, self.FRESH_UPGRADE_CLAIM + 250)
        self.assertEqual(result.decisions[-1].setup_claim_receipts[0][1], "move")
        self.assertTrue(all(row.receives_terminal_credit for row in result.decisions[-7:]))

    def test_delayed_claim_does_not_apply_immediate_detour_proof(self):
        result = self.collect(
            self.game(),
            self.PREFIX + self.BOOK_TRANSFER + (72, 37, 38, 39, 2, 576, 40, 464),
        )
        self.assertEqual(result.decisions[-1].immediate_reward, self.FRESH_UPGRADE_CLAIM)
        self.assertEqual(result.decisions[-1].setup_claim_receipts[0][1], "move")
        start = len(self.PREFIX)
        self.assertTrue(
            all(row.receives_terminal_credit for row in result.decisions[start : start + 6])
        )

    def completed_fixture(self, different_points):
        game = self.game()
        actor = game.current_player
        actor.perform_upgrade("Book")
        source = game.selected_map.routes[21]
        destination = game.selected_map.routes[22]
        for post in source.posts:
            post.claim(actor, "square")
            actor.general_stock_squares -= 1
        city = destination.cities[1] if different_points else source.cities[1]
        office = city.offices[0]
        office.controller = actor
        office.owner_piece_shape = "square"
        office.color = actor.color
        actor.personal_supply_squares -= 1
        actor.score = 19
        validate_loaded_game(game)
        return game

    def test_pre_staged_source_has_no_invented_credit_and_winner_move_excluded(self):
        result = self.collect(
            self.completed_fixture(False), self.BOOK_TRANSFER + (464,), completed=True
        )
        self.assertEqual(result.winner_indices, (0,))
        self.assertEqual(result.decisions[-1].immediate_reward, self.WINNING_UPGRADE_CLAIM)
        self.assertEqual(result.decisions[-1].setup_claim_receipts, ())
        self.assertTrue(all(row.reward_to_go == 0 for row in result.decisions[:-1]))
        self.assertTrue(all(not row.receives_terminal_credit for row in result.decisions[:-1]))

    def test_marker_budget_does_not_restore_detour_credit(self):
        game = self.completed_fixture(False)
        actor = game.current_player
        game.selected_map.bonus_marker_pool.remove("3Actions")
        actor.bonus_markers.append(BonusMarker("3Actions", owner=actor))
        validate_loaded_game(game)
        # One normal Place, one redundant paid Move, then the marker-funded
        # winning upgrade. Only the third paid action uses marker capacity.
        result = self.collect(game, (595, 0, *self.BOOK_TRANSFER, 464), completed=True)
        self.assertEqual(result.spent_action_count, 3)
        self.assertEqual(result.terminal_rewards, (2550, 0, 0))
        self.assertAlmostEqual(result.decisions[0].immediate_reward, 50 / 3)
        self.assertTrue(result.decisions[0].receives_terminal_credit)
        self.assertTrue(all(row.reward_to_go == 0 for row in result.decisions[2:-1]))
        self.assertFalse(any(row.receives_terminal_credit for row in result.decisions[2:-1]))
        self.assertEqual(result.decisions[-1].immediate_reward, self.WINNING_UPGRADE_CLAIM)
        self.assertEqual(result.decisions[-1].setup_claim_receipts, ())

    def with_markers(self, game, *types):
        for name in types:
            game.selected_map.bonus_marker_pool.remove(name)
            game.current_player.bonus_markers.append(BonusMarker(name, owner=game.current_player))
        validate_loaded_game(game)
        return game

    def test_interleaved_grants_do_not_restore_equivalent_detour_credit(self):
        for names, grants in (
            (("3Actions",), (595,)),
            (("4Actions",), (596,)),
            (("3Actions", "4Actions"), (595, 596)),
        ):
            for before in (True, False):
                with self.subTest(names=names, before=before):
                    game = self.with_markers(self.completed_fixture(False), *names)
                    direct = self.collect(game, (*grants, 462), completed=True)
                    sequence = (
                        (*grants, *self.BOOK_TRANSFER, 464)
                        if before
                        else (*self.BOOK_TRANSFER, *grants, 464)
                    )
                    result = self.collect(game, sequence, completed=True)
                    self.assertEqual(result.terminal_rewards, direct.terminal_rewards)
                    self.assertEqual(result.final_scores, direct.final_scores)
                    self.assertEqual(result.move_claim_conversions, 0)
                    self.assertEqual(result.linked_setup_credit_total, 0.0)
                    self.assertEqual(
                        result.decisions[-1].immediate_reward, self.WINNING_UPGRADE_CLAIM
                    )
                    self.assertTrue(result.decisions[-1].receives_terminal_credit)
                    for row in result.decisions[:-1]:
                        self.assertEqual(row.immediate_reward, 0)
                        self.assertEqual(row.reward_to_go, 0)
                        self.assertFalse(row.receives_terminal_credit)

    def test_verified_move3_noops_do_not_restore_detour_credit(self):
        for opponent_post, marker_workflow, names in (
            (None, (593, 736), ("Move3",)),
            (16, (593, 16, 736, 16), ("Move3",)),
            (16, (593, 16, 736, 18), ("Move3",)),
            (16, (595, 593, 16, 736, 16, 596), ("Move3", "3Actions", "4Actions")),
        ):
            with self.subTest(workflow=marker_workflow):
                game = self.with_markers(self.completed_fixture(False), *names)
                if opponent_post is not None:
                    opponent = game.players[1]
                    game.post_context(opponent_post)[1].claim(opponent, "square")
                    opponent.personal_supply_squares -= 1
                validate_loaded_game(game)
                result = self.collect(
                    game, (*self.BOOK_TRANSFER, *marker_workflow, 464), completed=True
                )
                self.assertEqual(result.move_claim_conversions, 0)
                self.assertEqual(result.linked_setup_credit_total, 0)
                self.assertEqual(result.decisions[-1].immediate_reward, self.WINNING_UPGRADE_CLAIM)
                self.assertTrue(result.decisions[-1].receives_terminal_credit)
                self.assertTrue(all(row.reward_to_go == 0 for row in result.decisions[:-1]))
                self.assertFalse(any(row.receives_terminal_credit for row in result.decisions[:-1]))

    def test_meaningful_move3_relocation_still_invalidates_detour_proof(self):
        for source, shape, destination in ((16, "square", 20), (3, "circle", 5)):
            with self.subTest(source=source, shape=shape, destination=destination):
                game = self.with_markers(self.completed_fixture(False), "Move3")
                opponent = game.players[1]
                game.post_context(source)[1].claim(opponent, shape)
                if shape == "square":
                    opponent.personal_supply_squares -= 1
                else:
                    opponent.personal_supply_circles -= 1
                    source += 121
                    destination += 121
                validate_loaded_game(game)
                result = self.collect(
                    game,
                    (*self.BOOK_TRANSFER, 593, source, 736, destination, 464),
                    completed=True,
                )
                self.assertEqual(result.move_claim_conversions, 1)
                self.assertAlmostEqual(result.linked_setup_credit_total, 25, places=10)
                self.assertEqual(
                    result.decisions[-1].immediate_reward, self.WINNING_UPGRADE_CLAIM + 250
                )
                self.assertTrue(all(row.receives_terminal_credit for row in result.decisions))

    def test_side_effectful_ability_marker_clears_detour_proof(self):
        game = self.with_markers(self.completed_fixture(False), "UpgradeAbility")
        result = self.collect(game, (*self.BOOK_TRANSFER, 594, 724, 464), completed=True)
        self.assertEqual(result.move_claim_conversions, 1)
        self.assertEqual(
            result.decisions[-2].immediate_reward, self.LATE_FREE_UPGRADE
        )  # Bank advance.
        self.assertEqual(result.decisions[-1].immediate_reward, self.WINNING_UPGRADE_CLAIM + 250)
        self.assertAlmostEqual(result.linked_setup_credit_total, 25, places=10)
        self.assertTrue(all(row.receives_terminal_credit for row in result.decisions[:6]))

    def test_later_paid_action_clears_detour_proof_after_grant(self):
        game = self.with_markers(self.completed_fixture(False), "3Actions")
        result = self.collect(game, (*self.BOOK_TRANSFER, 595, 576, 464), completed=True)
        self.assertEqual(result.move_claim_conversions, 0)  # Not an immediate paid combo.
        self.assertAlmostEqual(result.linked_setup_credit_total, 25, places=10)
        self.assertTrue(all(row.receives_terminal_credit for row in result.decisions[:6]))

    def test_real_marker_or_extra_endpoint_gain_remains_move_claim(self):
        for extra_marker in (False, True):
            with self.subTest(extra_marker=extra_marker):
                game = self.with_markers(self.completed_fixture(not extra_marker), "3Actions")
                if extra_marker:
                    game.selected_map.bonus_marker_pool.remove("4Actions")
                    game.selected_map.routes[22].assign_map_new_bonus_marker("4Actions")
                    validate_loaded_game(game)
                # The source does not end the game when only the target pays a VP.
                direct = self.collect(game, (595, 462), completed=extra_marker)
                result = self.collect(game, (*self.BOOK_TRANSFER, 595, 464), completed=True)
                self.assertEqual(result.move_claim_conversions, 1)
                self.assertAlmostEqual(result.linked_setup_credit_total, 25, places=10)
                self.assertGreater(result.final_scores[0], direct.final_scores[0])
                self.assertGreater(
                    result.decisions[-1].immediate_reward, direct.decisions[-1].immediate_reward
                )
                self.assertTrue(all(row.receives_terminal_credit for row in result.decisions[:6]))

    def test_same_upgrade_but_extra_endpoint_point_is_not_an_equivalent_detour(self):
        result = self.collect(
            self.completed_fixture(True), self.BOOK_TRANSFER + (464,), completed=True
        )
        self.assertEqual(result.winner_indices, (0,))
        self.assertEqual(result.decisions[-1].immediate_reward, self.WINNING_UPGRADE_CLAIM + 250)
        self.assertEqual(result.decisions[-1].setup_claim_receipts[0][1], "move")
        self.assertTrue(all(row.receives_terminal_credit for row in result.decisions[:-1]))


if __name__ == "__main__":
    unittest.main()
