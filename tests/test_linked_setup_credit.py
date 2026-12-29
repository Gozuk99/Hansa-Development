import unittest
from types import SimpleNamespace
from dataclasses import replace
from training.linked_setup_credit import SetupTracker, linked_credits
from game.structured_actions import PostInteraction, RouteInteraction, PieceShape
from game.turn_state import TurnPhase
from tests import test_self_play_training as sp_tests
from tests.test_self_play_training import (
    training_decision,
    create_headless_game,
    post_contexts_by_slot,
    validate_game,
)


class Post:
    owner = None
    owner_piece_shape = None


class LinkedSetupTest(unittest.TestCase):
    def setUp(self):
        self.p = [Post() for _ in range(8)]
        self.owner = [SimpleNamespace(order=i + 1) for i in range(2)]
        self.ctx = [(i // 2, None, p) for i, p in enumerate(self.p)]
        self.t = SetupTracker(self.ctx)

    def post(
        self,
        i,
        who,
        idx,
        phase=TurnPhase.ACTIONS,
        starts=False,
        progress=False,
        finish=False,
        spend=True,
        equivalent=False,
        filler=False,
        response=False,
        shape="square",
    ):
        p = self.p[i]
        s = self.t.before(
            PostInteraction(i, PieceShape.TRADER),
            phase,
            0 if phase != TurnPhase.DISPLACEMENT else 1,
            idx,
            self.ctx[i],
            starts,
            progress,
            filler,
        )
        p.owner = self.owner[who] if who is not None else None
        p.owner_piece_shape = shape if who is not None else None
        return self.t.after(
            s,
            spent=spend,
            normal_complete=finish,
            equivalent=equivalent,
            beneficial=False,
            response_complete=response,
        )

    def claim(self, route, idx, benefit=True, actor=0):
        s = self.t.before(
            RouteInteraction(route, 0), TurnPhase.ACTIONS, actor, idx, None, False, False, False
        )
        for p in self.p[route * 2 : route * 2 + 2]:
            p.owner = None
            p.owner_piece_shape = None
        return self.t.after(
            s,
            spent=True,
            normal_complete=False,
            equivalent=False,
            beneficial=benefit,
            response_complete=False,
        )

    def test_only_actual_destination_credit(self):
        self.post(0, 0, 0)
        self.post(1, 0, 1)
        self.post(0, None, 2, starts=True, spend=False)
        self.post(1, None, 3, phase=TurnPhase.MOVE_PIECES, progress=True, spend=False)
        self.post(2, 0, 4, phase=TurnPhase.MOVE_PIECES, progress=True, spend=False)
        self.post(3, 0, 5, phase=TurnPhase.MOVE_PIECES, progress=True, finish=True)
        receipt = self.claim(1, 6)
        self.assertEqual(receipt, ((2, "move", (2, 3, 4, 5)),))
        rows = [training_decision(i, 0, (0,), 0) for i in range(7)]
        rows[-1] = replace(rows[-1], setup_claim_receipts=receipt)
        self.assertEqual(linked_credits(rows), {2: 6.25, 3: 6.25, 4: 6.25, 5: 6.25})
        self.assertFalse(self.claim(0, 7))

    def test_equivalent_same_route_preserves_placement(self):
        self.post(0, 0, 0)
        self.post(0, None, 1, starts=True, spend=False)
        self.post(1, 0, 2, phase=TurnPhase.MOVE_PIECES, progress=True, finish=True, equivalent=True)
        self.post(0, 0, 3)
        self.assertEqual(self.claim(0, 4), ((0, "place", (0,)), (3, "place", (3,))))

    def test_forced_response_no_credit_and_no_stale_token(self):
        self.post(0, 0, 0)
        self.post(0, 1, 1, phase=TurnPhase.DISPLACEMENT)
        self.post(2, 0, 2, phase=TurnPhase.DISPLACEMENT)
        self.assertNotIn(self.p[0], self.t.tags)
        self.assertNotIn(self.p[2], self.t.tags)
        self.post(3, 0, 3)
        self.assertEqual(self.claim(1, 4), ((3, "place", (3,)),))

    def test_displace_attacker_paid_after_response(self):
        self.p[0].owner = self.owner[1]
        self.p[0].owner_piece_shape = "square"
        self.post(0, 0, 0, spend=False)
        self.assertNotIn(self.p[0], self.t.tags)
        self.post(2, 1, 1, phase=TurnPhase.DISPLACEMENT, response=True)
        self.post(1, 0, 2)
        self.assertEqual(self.claim(0, 3), ((0, "displace", (0,)), (2, "place", (2,))))

    def test_useless_claim_consumes_tags_and_filler_not_taught(self):
        self.post(0, 0, 0)
        self.post(1, 0, 1, filler=True)
        self.assertFalse(self.claim(0, 2, benefit=False))
        self.assertFalse(self.t.tags)

    def test_hard_target_excluded_and_cap_split(self):
        rows = [training_decision(i, 0, (0,), 0) for i in range(5)]
        rows[0] = replace(rows[0], local_training_target=-500)
        rows[4] = replace(
            rows[4], setup_claim_receipts=((0, "move", (0, 1, 2)), (3, "place", (3,)))
        )
        self.assertEqual(linked_credits(rows), {1: 6.25, 2: 6.25, 3: 12.5})

    def test_real_across_turn_place_place_displace_claim(self):
        g = create_headless_game(1, 3, seed=124)
        g.set_interactive_errors(False)
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            g, (0, 1, 2, 3, 4, 5, 2, 6, 7, 296)
        )
        self.assertEqual(
            result.decisions[-1].setup_claim_receipts,
            ((0, "place", (0,)), (1, "place", (1,)), (6, "displace", (6,))),
        )
        self.assertEqual(linked_credits(result.decisions), {0: 25 / 3, 1: 25 / 3, 6: 25 / 3})

    def test_real_cross_route_move_replaces_old_place_provenance(self):
        g = create_headless_game(1, 3, seed=124)
        g.set_interactive_errors(False)
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            g, (0, 1, 2, 3, 4, 5, 0, 1, 7, 8, 301)
        )
        self.assertEqual(result.decisions[-1].setup_claim_receipts, ((6, "move", (6, 7, 8, 9)),))
        self.assertEqual(linked_credits(result.decisions), {6: 6.25, 7: 6.25, 8: 6.25, 9: 6.25})

    def test_consumed_claim_tokens_never_recredit_unrelated_next_claim(self):
        self.post(0, 0, 0)
        self.post(1, 0, 1)
        first = self.claim(0, 2)
        self.post(2, 0, 3)
        self.post(3, 0, 4)
        second = self.claim(1, 5)
        rows = [training_decision(i, 0, (0,), 0) for i in range(6)]
        rows[2] = replace(rows[2], setup_claim_receipts=first)
        rows[5] = replace(rows[5], setup_claim_receipts=second)
        self.assertEqual(linked_credits(rows), {0: 12.5, 1: 12.5, 3: 12.5, 4: 12.5})
        self.assertFalse(self.claim(0, 6))

    def test_distinct_real_claims_each_get_one_pool_for_contributing_move(self):
        self.post(0, 0, 0)
        self.post(1, 0, 1)
        self.post(0, None, 2, starts=True, spend=False)
        self.post(1, None, 3, phase=TurnPhase.MOVE_PIECES, progress=True, spend=False)
        self.post(2, 0, 4, phase=TurnPhase.MOVE_PIECES, progress=True, spend=False)
        self.post(4, 0, 5, phase=TurnPhase.MOVE_PIECES, progress=True, finish=True)
        self.post(3, 0, 6)
        first = self.claim(1, 7)
        self.post(5, 0, 8)
        second = self.claim(2, 9)
        self.assertEqual(first, ((2, "move", (2, 4)), (6, "place", (6,))))
        self.assertEqual(second, ((2, "move", (2, 3, 5)), (8, "place", (8,))))
        rows = [training_decision(i, 0, (0,), 0) for i in range(10)]
        rows[7] = replace(rows[7], setup_claim_receipts=first)
        rows[9] = replace(rows[9], setup_claim_receipts=second)
        self.assertAlmostEqual(sum(linked_credits(rows).values()), 50)

    def test_real_opponent_only_claim_has_no_link_or_prior_penalty(self):
        g = create_headless_game(1, 3, seed=124)
        g.set_interactive_errors(False)
        op = g.players[1]
        office = g.selected_map.routes[2].cities[0].offices[0]
        office.controller = op
        office.owner_piece_shape = "square"
        office.color = op.color
        op.personal_supply_squares -= 1
        validate_game(g)
        r = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            g, (7, 8, 0, 1, 3, 4, 258)
        )
        self.assertEqual(r.decisions[-1].player_reward_deltas, (-300, 100, 0))
        self.assertEqual(r.decisions[-1].reward_to_go, -300)
        self.assertFalse(r.decisions[-1].receives_terminal_credit)
        self.assertEqual([x.reward_to_go for x in r.decisions[:2]], [0, 0])
        self.assertFalse(linked_credits(r.decisions))
        # Exploration does not alter evidence-based claim eligibility.
        rows = list(r.decisions)
        rows[-1] = replace(rows[-1], used_epsilon=True)
        self.assertFalse(linked_credits(rows))

    def test_winning_game_denies_only_useless_claim_terminal_credit(self):
        g = create_headless_game(1, 3, seed=124)
        g.set_interactive_errors(False)
        actor, op = g.players[:2]
        for slot in (7, 8, 18, 19):
            post_contexts_by_slot(g)[slot][2].claim(actor, "square")
            actor.general_stock_squares -= 1
        for route, owner in ((2, op), (6, actor)):
            office = g.selected_map.routes[route].cities[0].offices[0]
            office.controller = owner
            office.owner_piece_shape = "square"
            office.color = owner.color
            owner.personal_supply_squares -= 1
        actor.score = 19
        validate_game(g)
        r = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            g, (258, 262), completed=True, evaluation=False
        )
        self.assertEqual(r.terminal_rewards, (2450, 0, 0))
        self.assertEqual([x.immediate_reward for x in r.decisions], [-300, 150])
        self.assertEqual([x.reward_to_go for x in r.decisions], [-300, 2600])
        self.assertEqual([x.receives_terminal_credit for x in r.decisions], [False, True])

    def test_winning_game_stationary_move_not_terminal_or_linked(self):
        t = sp_tests.SelfPlayTrainingTests()
        g = t._retained_move_credit_game()
        actor = g.players[0]
        for slot in (7, 8):
            post_contexts_by_slot(g)[slot][2].claim(actor, "square")
            actor.general_stock_squares -= 1
        validate_game(g)
        r = t._collect_scripted_reward_trace(g, (0, 1, 0, 1, 258), completed=True, evaluation=False)
        self.assertTrue(r.terminal_rewards[0] > 0)
        self.assertTrue(all(not x.receives_terminal_credit for x in r.decisions[:4]))
        self.assertFalse(linked_credits(r.decisions))
        self.assertTrue(r.decisions[-1].receives_terminal_credit)

    def test_useful_winning_move_keeps_terminal_plus_one_shared_pool(self):
        t = sp_tests.SelfPlayTrainingTests()
        r = t._collect_scripted_reward_trace(
            t._retained_move_credit_game(), (0, 1, 7, 8, 258), completed=True, evaluation=False
        )
        self.assertEqual(r.terminal_rewards, (2450, 0, 0))
        self.assertEqual(r.linked_setup_claim_count, 1)
        self.assertEqual(r.linked_setup_credit_total, 25)
        self.assertEqual([x.reward_to_go for x in r.decisions[:4]], [2456.25] * 4)
        self.assertEqual(r.decisions[-1].reward_to_go, 2850)

    def test_permanent_move_no_change_denies_only_its_terminal_credit(self):
        t = sp_tests.SelfPlayTrainingTests()
        # Exact restore, equivalent non-maritime restore, real cross-route relocation.
        for destination, productive in ((16, False), (18, False), (20, True)):
            with self.subTest(destination=destination):
                g = t._permanent_claim_fixture(3, "MoveAny2")
                actor, op = g.players[:2]
                for slot in (0, 1, 2):
                    post_contexts_by_slot(g)[slot][2].claim(actor, "square")
                    actor.general_stock_squares -= 1
                post_contexts_by_slot(g)[16][2].claim(op, "square")
                op.personal_supply_squares -= 1
                office = g.selected_map.routes[0].cities[0].offices[0]
                office.controller = actor
                office.owner_piece_shape = "square"
                office.color = actor.color
                actor.personal_supply_squares -= 1
                actor.score = 19
                validate_game(g)
                result = t._collect_scripted_reward_trace(
                    g, (257, 16, 0, destination, 0, 256), completed=True, evaluation=False
                )
                self.assertEqual(result.terminal_rewards, (2450, 0, 0))
                self.assertEqual(
                    [d.immediate_reward for d in result.decisions], [0, 0, 0, 0, 0, 150]
                )
                self.assertEqual(result.decisions[0].receives_terminal_credit, productive)
                self.assertEqual(
                    [d.receives_terminal_credit for d in result.decisions[1:5]], [productive] * 4
                )
                self.assertEqual(
                    [d.reward_to_go for d in result.decisions[1:5]],
                    [2450 if productive else -1000 if destination == 16 else 0] * 4,
                )
                self.assertEqual(result.decisions[-1].reward_to_go, 2600)
                self.assertFalse(linked_credits(result.decisions))

    def test_real_engine_move_claim_and_pointless_claim(self):
        t = sp_tests.SelfPlayTrainingTests()
        g = create_headless_game(1, 3, seed=124)
        g.set_interactive_errors(False)
        for slot in (0, 3):
            post_contexts_by_slot(g)[slot][2].claim(g.current_player, "square")
            g.current_player.general_stock_squares -= 1
        validate_game(g)
        bad = t._collect_scripted_reward_trace(g, (0, 3, 7, 8, 258))
        good = t._collect_scripted_reward_trace(g, (0, 3, 7, 8, 301))
        self.assertEqual(linked_credits(bad.decisions), {})
        self.assertEqual(linked_credits(good.decisions), {0: 6.25, 1: 6.25, 2: 6.25, 3: 6.25})
        self.assertEqual(good.decisions[-1].immediate_reward, 600)


if __name__ == "__main__":
    unittest.main()
