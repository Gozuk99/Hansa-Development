"""Stationary paid Moves consume real time, not useful marker capacity."""

from copy import deepcopy
import unittest

from tests import test_self_play_training as st
from tests.test_britannia_place_two import _occupy
from tests.test_deferred_marker_credit import _office


class ExtraActionMarkerNoopCreditTests(unittest.TestCase):
    def _game(self, types=("3Actions",)):
        return st.SelfPlayTrainingTests()._action_marker_finish_fixture(grant_types=types)

    def _trace(self, game, script):
        replay = deepcopy(game)
        for index in script:
            self.assertTrue(replay.ai_action_mask()[index])
            replay.apply_ai_action(index)
            st.validate_game(replay)
        self.assertTrue(replay.game_end)
        result = st.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, script, completed=True, evaluation=False
        )
        return replay, result

    def _grant(self, result, expected):
        grants = [d for d in result.decisions if d.action_index in (595, 596)]
        self.assertEqual(len(grants), len(expected))
        for row, credit in zip(grants, expected, strict=True):
            self.assertAlmostEqual(row.immediate_reward, credit)
            self.assertAlmostEqual(row.player_reward_deltas[0], credit)
            self.assertEqual(row.receives_terminal_credit, bool(credit))
            self.assertAlmostEqual(
                row.reward_to_go, credit + result.terminal_rewards[0] if credit else 0
            )

    def test_same_winning_board_with_zero_one_two_stationary_moves(self):
        for marker, name, increment in ((595, "3Actions", 50 / 3), (596, "4Actions", 75 / 4)):
            game = self._game((name,))
            direct_game, direct = self._trace(game, (marker, 0, 1, 258))
            self._grant(direct, (increment,))
            for repeated in (1, 2):
                with self.subTest(marker=marker, repeated=repeated):
                    script = (marker, 0, 1) + (0, 1, 0, 1) * repeated + (258,)
                    replay, result = self._trace(game, script)
                    self.assertEqual(replay.projected_scores(), direct_game.projected_scores())
                    self.assertEqual(result.terminal_rewards, direct.terminal_rewards)
                    self.assertEqual(
                        result.spent_action_count, direct.spent_action_count + repeated
                    )
                    self.assertTrue(
                        all(not d.receives_terminal_credit for d in result.decisions[3:-1])
                    )
                    self._grant(result, (increment,))

    def test_same_route_equivalent_move_does_not_earn_an_extra_grant_unit(self):
        game = self._game()
        direct_game, direct = self._trace(game, (595, 0, 1, 258))
        replay, result = self._trace(game, (595, 0, 1, 0, 1, 1, 2, 258))
        self.assertEqual(replay.projected_scores(), direct_game.projected_scores())
        self.assertEqual(result.terminal_rewards, direct.terminal_rewards)
        self.assertEqual(result.spent_action_count, direct.spent_action_count + 1)
        self._grant(result, (50 / 3,))

    def test_wasted_ordinary_slots_before_or_after_activation_do_not_manufacture_need(self):
        game = self._game()
        for slot in (0, 1):
            _occupy(st.post_contexts_by_slot(game)[slot][2], "square", (game.current_player,))
        st.validate_game(game)
        for script in (
            (595, 0, 1, 0, 1, 0, 1, 0, 1, 258),
            (0, 1, 0, 1, 595, 0, 1, 0, 1, 258),
        ):
            with self.subTest(script=script):
                _, result = self._trace(game, script)
                self.assertEqual(result.spent_action_count, 3)
                self._grant(result, (0,))
                self.assertTrue(result.decisions[-1].receives_terminal_credit)
                self.assertEqual(result.decisions[-1].immediate_reward, 150)

    def test_sequential_grants_share_useful_slots_fifo_despite_waste(self):
        game = self._game(("3Actions", "4Actions"))
        for script in (
            (595, 596, 0, 1, 576, 3, 4, 258),
            (595, 596, 0, 1, 0, 1, 0, 1, 576, 3, 4, 258),
            (595, 0, 1, 0, 1, 0, 1, 596, 576, 3, 4, 258),
        ):
            with self.subTest(script=script):
                _, result = self._trace(game, script)
                self.assertEqual(result.terminal_rewards, (2750, 0, 0))
                self._grant(result, (50, 75 / 4))

    def test_full_useful_grants_semantic_move_and_displacement_unchanged(self):
        for name, script, expected in (
            ("3Actions", (595, 0, 1, 576, 3, 258), 50),
            ("4Actions", (596, 0, 1, 576, 3, 4, 258), 75),
            ("3Actions", (595, 0, 1, 0, 1, 9, 10, 258), 2 * 50 / 3),
        ):
            with self.subTest(script=script):
                _, result = self._trace(self._game((name,)), script)
                self._grant(result, (expected,))
        game = self._game()
        _occupy(st.post_contexts_by_slot(game)[2][2], "square", (game.players[1],))
        st.validate_game(game)
        _, result = self._trace(game, (595, 576, 0, 1, 2, 6, 736, 258))
        self.assertEqual(result.spent_action_count, 5)
        self._grant(result, (50,))
        self.assertEqual(result.decisions[5].acting_player_index, 1)
        self.assertEqual(result.decisions[6].acting_player_index, 1)

    def test_all_extra_slots_wasted_no_credit_even_when_actor_wins_on_rival_turn(self):
        game = self._game()
        actor, opponent = game.players[:2]
        _office(game, "Groningen", actor)
        opponent.score = 19
        route = game.selected_map.routes[6]
        _office(game, route.cities[0].name, opponent)
        for post in route.posts:
            _occupy(post, "square", (opponent,))
        st.validate_game(game)
        script = (595, 0, 1) + (0, 1, 0, 1) * 3 + (262,)
        replay, result = self._trace(game, script)
        self.assertEqual(replay.projected_scores(), (25, 23, 0))
        self.assertEqual(result.winner_indices, (0,))
        self.assertEqual(result.terminal_rewards, (2500, 0, 0))
        self.assertEqual(result.spent_action_count, 6)
        self._grant(result, (0,))
        self.assertEqual(result.decisions[-1].acting_player_index, 1)
        self.assertEqual(result.decisions[-1].immediate_reward, 150)


if __name__ == "__main__":
    unittest.main()
