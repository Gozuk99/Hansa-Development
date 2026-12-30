"""Refund virtual marker use only for the existing exact redundant-win proof."""

import unittest

from map_data.map_attributes import BonusMarker
from tests import test_self_play_training as st
from tests import test_closed_place_cycle as ct_fixture
from tests import test_extra_action_marker_noop_credit as marker_fixture


class ExtraActionMarkerCycleRefundTests(unittest.TestCase):
    @staticmethod
    def _markers(game, types):
        player = game.current_player
        for kind in types:
            game.selected_map.bonus_marker_pool.remove(kind)
            player.bonus_markers.append(BonusMarker(kind, owner=player))
        st.validate_game(game)

    def test_proven_unused_income_cannot_increase_plus_three_or_plus_four(self):
        t = marker_fixture.ExtraActionMarkerNoopCreditTests()
        for marker, kind, expected in ((595, "3Actions", 50 / 3), (596, "4Actions", 75 / 4)):
            game = t._game((kind,))
            _, direct = t._trace(game, (marker, 0, 1, 258))
            t._grant(direct, (expected,))
            for script in (
                (marker, 0, 1, 576, 258),
                (0, 1, marker, 576, 258),
            ):
                with self.subTest(script=script):
                    _, detour = t._trace(game, script)
                    self.assertEqual(detour.final_scores, direct.final_scores)
                    self.assertEqual(detour.terminal_rewards, direct.terminal_rewards)
                    self.assertEqual(detour.spent_action_count, direct.spent_action_count + 1)
                    t._grant(detour, (expected,))
                    self.assertFalse(detour.decisions[-2].receives_terminal_credit)
                    self.assertEqual(detour.decisions[-2].immediate_reward, 0)
                    self.assertEqual(
                        detour.decisions[-1].reward_to_go, direct.decisions[-1].reward_to_go
                    )

    def test_proven_income_refund_can_remove_entire_marker_credit(self):
        t = marker_fixture.ExtraActionMarkerNoopCreditTests()
        game = t._game()
        _, direct = t._trace(game, (595, 0, 258))
        _, detour = t._trace(game, (595, 0, 576, 258))
        self.assertEqual(detour.final_scores, direct.final_scores)
        self.assertEqual(detour.terminal_rewards, direct.terminal_rewards)
        self.assertEqual(detour.spent_action_count, direct.spent_action_count + 1)
        t._grant(direct, (0,))
        t._grant(detour, (0,))
        self.assertFalse(detour.decisions[-2].receives_terminal_credit)

    def test_actual_useful_income_and_free_interleaving_are_not_refunded(self):
        t = marker_fixture.ExtraActionMarkerNoopCreditTests()
        for script, expected in (
            ((595, 0, 1, 576, 3, 258), 50),
            ((576, 595, 0, 1, 258), 2 * 50 / 3),
        ):
            with self.subTest(script=script):
                _, result = t._trace(t._game(), script)
                t._grant(result, (expected,))
                income = next(d for d in result.decisions if d.action_index == 576)
                self.assertTrue(income.receives_terminal_credit)

    def test_multi_marker_income_refund_preserves_earlier_full_grant(self):
        t = marker_fixture.ExtraActionMarkerNoopCreditTests()
        game = t._game(("3Actions", "4Actions"))
        _, direct = t._trace(game, (595, 596, 0, 1, 576, 3, 4, 258))
        _, detour = t._trace(game, (595, 596, 0, 1, 576, 3, 4, 576, 258))
        self.assertEqual(direct.final_scores, detour.final_scores)
        self.assertEqual(direct.terminal_rewards, detour.terminal_rewards)
        t._grant(direct, (50, 75 / 4))
        t._grant(detour, (50, 75 / 4))
        self.assertTrue(
            next(d for d in detour.decisions if d.action_index == 576).receives_terminal_credit
        )
        self.assertFalse(detour.decisions[-2].receives_terminal_credit)

    def test_exact_closed_place_and_clear_cycle_refunds_all_redundant_slots_all_maps(self):
        t = marker_fixture.ExtraActionMarkerNoopCreditTests()
        ct = ct_fixture.ClosedPlaceCycleTests()
        for case in ct.CLOSED:
            game, places, clear, winner = ct.build(case)
            self._markers(game, ("3Actions",))
            first = (3, 4) if case[0] == 3 else (0, 1)
            prefix = first + (595,)
            with self.subTest(case=case):
                direct = ct.run_trace(game, prefix + (winner,))
                detour = ct.run_trace(game, prefix + places + (clear, winner))
                self.assertEqual(detour.final_scores, direct.final_scores)
                self.assertEqual(detour.terminal_rewards, direct.terminal_rewards)
                self.assertEqual(
                    detour.spent_action_count, direct.spent_action_count + len(places) + 1
                )
                t._grant(direct, (0,))
                t._grant(detour, (0,))
                self.assertTrue(
                    all(
                        not d.receives_terminal_credit
                        for d in detour.decisions[-len(places) - 2 : -1]
                    )
                )
                self.assertEqual(detour.decisions[-2].immediate_reward, 0 if case[0] == 1 else -200)
                self.assertEqual(
                    detour.decisions[-1].reward_to_go, direct.decisions[-1].reward_to_go
                )

    def test_cycle_refund_across_multiple_grants_preserves_needed_first_unit(self):
        t = marker_fixture.ExtraActionMarkerNoopCreditTests()
        ct = ct_fixture.ClosedPlaceCycleTests()
        game, places, clear, winner = ct.build(ct.CLOSED[1])
        self._markers(game, ("3Actions", "4Actions"))
        prefix = (0, 1, 2, 576, 5, 595, 596)
        direct = ct.run_trace(game, prefix + (winner,))
        detour = ct.run_trace(game, prefix + places + (clear, winner))
        self.assertEqual(detour.final_scores, direct.final_scores)
        self.assertEqual(detour.terminal_rewards, direct.terminal_rewards)
        self.assertEqual(detour.spent_action_count, direct.spent_action_count + len(places) + 1)
        t._grant(direct, (50 / 3, 0))
        t._grant(detour, (50 / 3, 0))
        self.assertEqual(detour.decisions[-2].immediate_reward, -200)

    def test_cycle_with_a_genuine_upgrade_alternative_is_not_proved_waste(self):
        t = marker_fixture.ExtraActionMarkerNoopCreditTests()
        ct = ct_fixture.ClosedPlaceCycleTests()
        game, places, clear, winner = ct.build(ct.CASES[1])
        self._markers(game, ("3Actions",))
        result = ct.run_trace(game, (0, 1, 595) + places + (clear, winner))
        t._grant(result, (2 * 50 / 3,))
        self.assertTrue(
            all(d.receives_terminal_credit for d in result.decisions[3 : 3 + len(places)])
        )


if __name__ == "__main__":
    unittest.main()
