"""Actual marker exchanges cannot create transient score or no-op winner rewards."""

from collections import Counter
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from ai.observation_encoder import ObservationEncoder
from game.public_seat_facts import public_facts_and_projected_scores
from tests import test_self_play_training as st
from tests.test_britannia_place_two import _occupy
from tests.test_promo_bonus_markers import promo_supply


def _fixture(used_upgrade=False):
    supply = promo_supply()
    supply.remove("4Actions")
    supply.append("ExchangeBonusMarker")
    game = st.create_headless_game(1, 3, seed=124, bonus_marker_supply=supply)
    game.set_interactive_errors(False)
    player, opponent = game.players[:2]
    for kind, owner, collection in (
        ("ExchangeBonusMarker", player, player.bonus_markers),
        ("4Actions" if used_upgrade else "UpgradeAbility", player, player.used_bonus_markers),
        ("ExchangeBonusMarker", opponent, opponent.used_bonus_markers),
        ("UpgradeAbility" if used_upgrade else "4Actions", opponent, opponent.used_bonus_markers),
    ):
        game.selected_map.bonus_marker_pool.remove(kind)
        collection.append(st.BonusMarker(kind, owner=owner))
    player.score = 19
    route = game.selected_map.routes[2]
    office = route.cities[1].offices[0]
    office.controller = player
    office.owner_piece_shape = office.shape
    office.color = player.color
    player.personal_supply_squares -= 1
    for post in route.posts:
        post.claim(player, "square")
        player.general_stock_squares -= 1
    st.validate_game(game)
    return game


def _inventories(game):
    return tuple(
        (Counter(m.type for m in p.bonus_markers), Counter(m.type for m in p.used_bonus_markers))
        for p in game.players
    )


class ExchangeRewardCreditTests(unittest.TestCase):
    def _trace(self, game, script, completed=True):
        replay = deepcopy(game)
        for index in script:
            self.assertTrue(replay.ai_action_mask()[index])
            replay.apply_ai_action(index)
            st.validate_game(replay)
        self.assertEqual(replay.game_end, completed)
        result = st.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, script, completed=completed, evaluation=not completed
        )
        return replay, result

    def test_pending_marker_counts_once_and_no_score_changes_even_with_six_loops(self):
        game = _fixture()
        initial = game.projected_scores()
        self.assertEqual(initial, (25, 3, 0))
        inventory = _inventories(game)
        loop = (597, 731, 606)
        replay = deepcopy(game)
        for _ in range(6):
            for index in loop:
                self.assertTrue(replay.ai_action_mask()[index])
                replay.apply_ai_action(index)
                st.validate_game(replay)
                self.assertEqual(replay.projected_scores(), initial)
                self.assertEqual(public_facts_and_projected_scores(replay)[1], initial)
                self.assertEqual(
                    replay.projected_score_breakdown(replay.players[0])["Bonus Marker Points"], 3
                )
                self.assertEqual(
                    replay.projected_score_breakdown(replay.players[1])["Bonus Marker Points"], 3
                )
                if replay.waiting_for_bm_exchange_bm:
                    self.assertIs(replay.pending_exchange_marker.owner, replay.players[0])
            self.assertEqual(_inventories(replay), inventory)
            self.assertEqual(replay.players[0].paid_actions_spent_this_turn, 0)
        direct_game, direct = self._trace(game, (258,))
        # Historical human/engine replays still permit these clicks; disable
        # only the AI preference for this reward-attribution regression.
        with patch(
            "training.self_play.ai_exchange_loop_indices", side_effect=lambda _g, legal: legal
        ):
            loop_game, looped = self._trace(game, loop * 6 + (258,))
        self.assertEqual(direct_game.projected_scores(), loop_game.projected_scores())
        self.assertEqual(direct.terminal_rewards, looped.terminal_rewards)
        self.assertEqual(direct.spent_action_count, looped.spent_action_count)
        self.assertEqual(direct.terminal_rewards, (2750, 0, 0))
        self.assertTrue(
            all(
                not row.receives_terminal_credit and row.immediate_reward == row.reward_to_go == 0
                for row in looped.decisions[:-1]
            )
        )
        self.assertEqual(looped.decisions[-1].reward_to_go, direct.decisions[-1].reward_to_go)

    def test_different_marker_exchange_preserves_real_upgrade_and_credit(self):
        game = _fixture(used_upgrade=True)
        script = (597, 731, 603, 594, 720, 258)
        replay, result = self._trace(game, script)
        self.assertEqual(replay.projected_scores(), (27, 3, 0))
        self.assertEqual(result.terminal_rewards, (2850, 0, 0))
        self.assertEqual(replay.players[0].keys_index, 1)
        self.assertEqual([d.immediate_reward for d in result.decisions], [0, 0, 0, 0, 125, 150])
        self.assertTrue(all(d.receives_terminal_credit for d in result.decisions))
        self.assertEqual([d.reward_to_go for d in result.decisions[:3]], [2850] * 3)

    def test_aborted_and_loaded_exchange_prefixes_never_invent_rewards(self):
        game = _fixture()
        for script in ((597,), (597, 731)):
            replay, result = self._trace(game, script, completed=False)
            self.assertEqual(replay.projected_scores(), game.projected_scores())
            self.assertTrue(
                all(
                    not d.receives_terminal_credit and d.reward_to_go == 0 for d in result.decisions
                )
            )
        game.apply_ai_action(597)
        st.validate_game(game)
        for prefix in ((), (731,)):
            replay = deepcopy(game)
            for index in prefix:
                replay.apply_ai_action(index)
                st.validate_game(replay)
            suffix = (606, 258) if prefix else (731, 606, 258)
            _, result = self._trace(replay, suffix)
            self.assertTrue(
                all(
                    not d.receives_terminal_credit and d.reward_to_go == 0
                    for d in result.decisions[:-1]
                )
            )
        game = _fixture(used_upgrade=True)
        game.apply_ai_action(597)
        game.apply_ai_action(731)
        st.validate_game(game)
        _, result = self._trace(game, (603, 594, 720, 258))
        self.assertEqual(result.decisions[0].reward_to_go, 2850)
        self.assertTrue(result.decisions[0].receives_terminal_credit)

    def test_pending_score_and_mask_do_not_reveal_opponent_used_marker_type(self):
        game = _fixture()
        other = deepcopy(game)
        opponent = other.players[1]
        hidden_marker = next(m for m in opponent.used_bonus_markers if m.type == "4Actions")
        pool_index = other.selected_map.bonus_marker_pool.index("UpgradeAbility")
        other.selected_map.bonus_marker_pool[pool_index], hidden_marker.type = (
            hidden_marker.type,
            other.selected_map.bonus_marker_pool[pool_index],
        )
        st.validate_game(other)
        encoder = ObservationEncoder()
        for g in (game, other):
            g.apply_ai_action(597)
            st.validate_game(g)
        self.assertEqual(game.projected_scores(), other.projected_scores())
        self.assertEqual(game.ai_action_mask(), other.ai_action_mask())
        self.assertTrue(torch.equal(encoder.get_game_state(game), encoder.get_game_state(other)))
        for g in (game, other):
            g.apply_ai_action(731)
            st.validate_game(g)
        self.assertFalse(torch.equal(encoder.get_game_state(game), encoder.get_game_state(other)))
        self.assertNotEqual(game.ai_action_mask(), other.ai_action_mask())

    def test_all_marker_score_thresholds_unchanged_in_pending_exchange(self):
        for count in range(1, 11):
            with self.subTest(count=count):
                game = _fixture()
                actor = game.current_player
                if count == 1:
                    removed = actor.used_bonus_markers.pop()
                    game.selected_map.bonus_marker_pool.append(removed.type)
                else:
                    for _ in range(count - 2):
                        kind = game.selected_map.bonus_marker_pool.pop()
                        actor.used_bonus_markers.append(st.BonusMarker(kind, owner=actor))
                st.validate_game(game)
                expected = game.projected_scores()
                marker_points = game.get_bonus_marker_points(count)
                for index in (597, 731, 606):
                    game.apply_ai_action(index)
                    st.validate_game(game)
                    self.assertEqual(game.projected_scores(), expected)
                    self.assertEqual(
                        game.projected_score_breakdown(actor)["Bonus Marker Points"], marker_points
                    )

    def test_exchange_activated_at_turn_end_stays_no_op(self):
        game = _fixture()
        script = (0, 1, 597, 731, 606)
        _, result = self._trace(game, script, completed=False)
        self.assertTrue(
            all(
                not row.receives_terminal_credit and row.reward_to_go == 0
                for row in result.decisions[-3:]
            )
        )

    def test_exchange_before_replacement_reveal_does_not_earn_no_op_winner_credit(self):
        game = _fixture()
        actor = game.current_player
        for post in game.selected_map.routes[23].posts:
            _occupy(post, "square", (actor,))
        st.validate_game(game)
        script = (0, 279, 597, 731, 606, 737, 257, 10, 11, 20, 21, 258)
        before_exchange, _ = self._trace(game, script[:2], completed=False)
        self.assertTrue(before_exchange.replacement_marker_workflow_pending)
        self.assertFalse(before_exchange.current_player.ending_turn)
        replay, result = self._trace(game, script)
        self.assertTrue(replay.game_end)
        self.assertTrue(
            all(
                not d.receives_terminal_credit and d.reward_to_go == 0
                for d in result.decisions[2:5]
            )
        )
        self.assertTrue(result.decisions[-1].receives_terminal_credit)


if __name__ == "__main__":
    unittest.main()
