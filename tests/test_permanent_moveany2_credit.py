"""Only actual retained own MoveAny2 setup shares a useful paid claim's pool."""

from copy import deepcopy
import unittest

from game.action_groups import post_contexts_by_slot
from game.game_runner import create_headless_game
from game.invariants import validate_game
from tests import test_self_play_training as sp_tests
from tests.test_map3_equal_place_exceptions import occupy_office
from tests.test_move_marker_destinations import add_piece
from training.linked_setup_credit import linked_credits


def fixture(map_num, *, paid=False, losing=True, variant="own"):
    game = create_headless_game(map_num, 4, seed=124)
    player, rival, other = game.players[:3]
    player.score = 19
    if map_num == 2:
        player.perform_upgrade("Privilege")
        player.perform_upgrade("Book")
        occupy_office(game.selected_map.routes[13].cities[0], player)
        marker = game.selected_map.routes[1]
        if losing:
            rival.score = 19
            for name in ("Lubeck", "Danzig", "Belgard", "Anklam", "Stettin", "Waren"):
                occupy_office(next(c for c in game.selected_map.cities if c.name == name), rival)
                if rival.general_stock_squares < 0:
                    rival.general_stock_squares += 1
                    rival.personal_supply_squares -= 1
        donor = (0, 16)
    else:
        player.perform_upgrade("Privilege")
        player.perform_upgrade("Privilege")
        occupy_office(game.selected_map.routes[14].cities[1], player)
        player.refresh_map3_priv_actions(game)
        marker = game.selected_map.routes[38]
        if losing:
            rival.score = 19
            occupy_office(game.selected_map.routes[14].cities[0], rival)
            rival.refresh_map3_priv_actions(game)
        donor = (38, 57)
    if not paid:
        for post in marker.posts:
            add_piece(post, player, post.required_shape or "square")
        contexts = post_contexts_by_slot(game)
        if variant == "own":
            for slot in donor:
                add_piece(contexts[slot][2], player, "square")
        elif variant == "mixed":
            add_piece(contexts[38][2], player, "square")
            add_piece(contexts[57][2], rival, "square")
            add_piece(contexts[46][2], player, "square")
        elif variant == "rivals":
            for slot in (45, 46):
                add_piece(contexts[slot][2], player, "square")
            for slot in (38, 39, 40):
                add_piece(contexts[slot][2], rival, "square")
            for slot in (47, 48, 49):
                add_piece(contexts[slot][2], other, "square")
        elif variant == "noop":
            for slot in (45, 46, 38, 39):
                add_piece(contexts[slot][2], player, "square")
    validate_game(game)
    return game


class PermanentMoveAny2CreditTests(unittest.TestCase):
    def collect(self, game, trace, *, completed=True):
        trial = deepcopy(game)
        for index in trace:
            self.assertTrue(trial.ai_action_mask()[index], (index, trial.turn_phase))
            trial.apply_ai_action(index)
            validate_game(trial)
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, trace, completed=completed, evaluation=False
        )
        return trial, result, linked_credits(result.decisions)

    def test_matched_losing_free_and_paid_claims(self):
        for map_num, free, paid, score, immediate in (
            (
                2,
                (257, 0, 16, 43, 44, 323),
                (43, 44, 20, 21, 30, 31, 33, 34, 323),
                (26, 36, 0, 0),
                450,
            ),
            (
                3,
                (294, 38, 57, 45, 46, 328),
                (45, 46, 87, 88, 98, 99, 100, 101, 328),
                (27, 29, 0, 0),
                550,
            ),
        ):
            for normal, trace, expected in (
                (False, free, {1: 6.25, 2: 6.25, 3: 6.25, 4: 6.25}),
                (True, paid, {0: 12.5, 1: 12.5}),
            ):
                with self.subTest(map=map_num, paid=normal):
                    game, result, amounts = self.collect(fixture(map_num, paid=normal), trace)
                    self.assertEqual(game.projected_scores(), score)
                    self.assertEqual(result.terminal_rewards[0], 0)
                    self.assertEqual(result.decisions[-1].immediate_reward, immediate)
                    self.assertEqual(amounts, expected)
                    for i, amount in expected.items():
                        self.assertEqual(result.decisions[i].immediate_reward, 0)
                        self.assertEqual(result.decisions[i].reward_to_go, amount)
                    if not normal:
                        self.assertEqual(
                            result.decisions[-1].setup_claim_receipts,
                            ((1, "permanent_move", (1, 2, 3, 4)),),
                        )
                        self.assertEqual(result.decisions[0].reward_to_go, 0)

    def test_mixed_owners_only_own_retained_pair(self):
        game = fixture(3, variant="mixed")
        _, result, amounts = self.collect(game, (294, 38, 57, 45, 58, 328))
        self.assertEqual(amounts, {1: 12.5, 3: 12.5})
        self.assertEqual(
            result.decisions[-1].setup_claim_receipts, ((1, "permanent_move", (1, 3)),)
        )

    def test_real_rival_blocking_preserves_terminal_without_own_linked_reward(self):
        _, result, amounts = self.collect(
            fixture(3, losing=False, variant="rivals"), (294, 38, 47, 47, 38, 328)
        )
        self.assertTrue(all(d.receives_terminal_credit for d in result.decisions))
        self.assertEqual(amounts, {})

    def test_same_route_restore_still_noop(self):
        _, result, amounts = self.collect(
            fixture(3, losing=False, variant="noop"), (294, 38, 39, 39, 38, 328)
        )
        self.assertFalse(any(d.receives_terminal_credit for d in result.decisions[:5]))
        self.assertEqual([d.local_training_target for d in result.decisions[1:5]], [-1000] * 4)
        self.assertEqual(amounts, {})

    def test_abandoned_marker_relocations_are_not_taught_for_other_claim(self):
        trace = (294, 38, 57, 41, 42, 45, 87, 88, 98, 99, 100, 101, 46, 328)
        _, result, amounts = self.collect(fixture(3), trace)
        self.assertEqual(
            result.decisions[-1].setup_claim_receipts, ((5, "place", (5,)), (12, "place", (12,)))
        )
        self.assertEqual(amounts, {5: 12.5, 12: 12.5})

    def test_one_real_claim_shares_cap_with_paid_and_response_workflows(self):
        game = create_headless_game(3, 4, seed=124)
        actor = game.current_player
        actor.score = 19
        actor.perform_upgrade("Privilege")
        actor.perform_upgrade("Privilege")
        occupy_office(game.selected_map.routes[19].cities[1], actor)
        for post in game.selected_map.routes[38].posts:
            add_piece(post, actor, post.required_shape or "square")
        add_piece(post_contexts_by_slot(game)[59][2], actor, "square")
        validate_game(game)
        trace = (53, 57, 87, 88, 98, 99, 57, 54, 55, 100, 294, 59, 736, 56, 334)
        trial, result, amounts = self.collect(game, trace)
        self.assertEqual(trial.projected_scores(), (33, 0, 0, 0))
        self.assertEqual(
            result.decisions[-1].setup_claim_receipts,
            ((0, "place", (0,)), (7, "response", (7, 8)), (11, "permanent_move", (11, 13))),
        )
        self.assertEqual(amounts, {0: 25 / 3, 7: 25 / 6, 8: 25 / 6, 11: 25 / 6, 13: 25 / 6})
        self.assertAlmostEqual(sum(amounts.values()), 25)

    def test_distinct_claims_cannot_reuse_one_retained_pair(self):
        game = fixture(3, losing=False)
        player = game.current_player
        player.score = 18
        contexts = post_contexts_by_slot(game)
        contexts[57][2].reset_post()
        contexts[59][2].claim(player, "square")
        add_piece(contexts[46][2], player, "square")
        add_piece(contexts[58][2], player, "square")
        validate_game(game)
        trace = (294, 38, 59, 45, 57, 328, 737, 269, 87, 88, 98, 99, 100, 101, 337)
        _, result, amounts = self.collect(game, trace)
        self.assertEqual(result.decisions[5].setup_claim_receipts, ((1, "permanent_move", (1, 3)),))
        self.assertEqual(
            result.decisions[14].setup_claim_receipts, ((1, "permanent_move", (2, 4)),)
        )
        self.assertEqual(amounts, {1: 12.5, 3: 12.5, 2: 12.5, 4: 12.5})

    def test_loaded_unknown_held_origin_does_not_create_tokens(self):
        game = fixture(3)
        for index in (294, 38):
            game.apply_ai_action(index)
            validate_game(game)
        _, result, amounts = self.collect(game, (57, 45, 46, 328))
        self.assertEqual(result.decisions[-1].immediate_reward, 550)
        self.assertEqual(amounts, {})

    def test_same_route_restoration_keeps_prior_paid_provenance_without_new_credit(self):
        game = fixture(3, losing=True)
        contexts = post_contexts_by_slot(game)
        # Remove second donor from fixture so only the genuine transfer and
        # the previously placed piece's exact restoration enter the marker.
        contexts[57][2].reset_post()
        game.current_player.general_stock_squares += 1
        game.current_player.perform_upgrade("Actions")
        validate_game(game)
        _, result, amounts = self.collect(game, (45, 294, 45, 38, 45, 46, 328))
        self.assertEqual(
            result.decisions[-1].setup_claim_receipts,
            ((0, "place", (0,)), (2, "permanent_move", (3, 5))),
        )
        self.assertEqual(amounts, {0: 12.5, 3: 6.25, 5: 6.25})
