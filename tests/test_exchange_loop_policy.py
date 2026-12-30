"""One actual reveal can prevent repeated useless AI exchange, not human scouting."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from ai.observation_encoder import ObservationEncoder
from drawing.game_window import GameWindow
from experiments.human_teacher import eligible_actions
from experiments.save_search import _HansaBatchAdapter
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import ai_exchange_loop_indices
from game.persistence import load_game, save_game
from game.turn_state import TurnPhase
from tests import test_self_play_training as st
from tests.test_exchange_reward_credit import _fixture
from training.self_play import training_action_mask


def _indices(game):
    return tuple(i for i, v in enumerate(game.ai_action_mask()) if v)


def _apply(game, script):
    for index in script:
        assert game.ai_action_mask()[index], (index, game.turn_phase)
        game.apply_ai_action(index)
        st.validate_game(game)


def _only_exchange():
    game = _fixture()
    opponent = game.players[1]
    marker = next(m for m in opponent.used_bonus_markers if m.type != "ExchangeBonusMarker")
    opponent.used_bonus_markers.remove(marker)
    game.selected_map.bonus_marker_pool.append(marker.type)
    st.validate_game(game)
    return game


class ExchangeLoopPolicyTests(unittest.TestCase):
    def _assert_policy(self, game):
        raw = _indices(game)
        filtered = ai_exchange_loop_indices(game, raw)
        self.assertTrue(filtered)
        self.assertEqual(_indices(game), raw)
        self.assertEqual(
            tuple(
                training_action_mask(game, disable_move_action=False).nonzero().flatten().tolist()
            ),
            filtered,
        )
        window = SimpleNamespace(game=game)
        self.assertEqual(GameWindow._model_actions(window, raw), filtered)
        self.assertEqual(eligible_actions(game, raw, full_income_square_green_city=False), filtered)
        adapter = _HansaBatchAdapter(
            torch, None, ObservationEncoder(), DEFAULT_ACTION_CODEC, TurnPhase.ACTIONS, 1
        )
        self.assertEqual(adapter.decision(game).legal, filtered)
        return filtered

    def test_first_scout_allowed_second_same_type_choice_filtered_only_for_ai(self):
        game = _fixture(used_upgrade=True)
        for i in (597, 731, 606):
            self.assertIn(i, self._assert_policy(game))
            _apply(game, (i,))
        self.assertEqual(game.observed_exchange_noops, ((game.turn_number, 1), {2: (2, False)}))
        self.assertIn(597, self._assert_policy(game))
        _apply(game, (597, 731))
        self.assertIn(606, _indices(game))
        self.assertNotIn(606, self._assert_policy(game))
        self.assertIn(603, self._assert_policy(game))
        real = deepcopy(game)
        _apply(real, (603, 594, 720, 258))
        self.assertTrue(real.game_end)
        self.assertIsNone(real.observed_exchange_noops)
        self.assertEqual(real.players[0].keys_index, 1)
        # Human/HTN exact replay can still deliberately make six no-op exchanges.
        _apply(game, (606,) + (597, 731, 606) * 4)
        self.assertEqual(game.players[0].paid_actions_spent_this_turn, 0)
        self.assertIn(258, self._assert_policy(game))

    def test_single_proven_exchange_only_target_suppresses_reactivation_safely(self):
        game = _only_exchange()
        self.assertIn(597, self._assert_policy(game))
        _apply(game, (597, 731, 606))
        self.assertEqual(game.observed_exchange_noops[1], {2: (1, True)})
        self.assertIn(597, _indices(game))
        filtered = self._assert_policy(game)
        self.assertNotIn(597, filtered)
        self.assertIn(258, filtered)
        self.assertEqual(ai_exchange_loop_indices(game, (597,)), (597,))
        # A human may commit anyway. A mandatory single target/marker never deadlocks.
        _apply(game, (597,))
        self.assertEqual(self._assert_policy(game), (731,))
        _apply(game, (731,))
        self.assertEqual(self._assert_policy(game), (606,))
        _apply(game, (606, 258))
        self.assertTrue(game.game_end)

    def test_unknown_other_target_remains_legal_and_hidden_type_is_not_inspected(self):
        game = _only_exchange()
        _apply(game, (597, 731, 606))
        third = game.players[2]
        game.selected_map.bonus_marker_pool.remove("UpgradeAbility")
        third.used_bonus_markers.append(st.BonusMarker("UpgradeAbility", owner=third))
        st.validate_game(game)
        other = deepcopy(game)
        hidden = other.players[2].used_bonus_markers[0]
        pool = other.selected_map.bonus_marker_pool
        i = pool.index("4Actions")
        pool[i], hidden.type = hidden.type, pool[i]
        st.validate_game(other)
        encoder = ObservationEncoder()
        self.assertTrue(torch.equal(encoder.get_game_state(game), encoder.get_game_state(other)))
        self.assertEqual(self._assert_policy(game), self._assert_policy(other))
        self.assertIn(597, self._assert_policy(game))
        for g in (game, other):
            _apply(g, (597,))
        self.assertTrue(torch.equal(encoder.get_game_state(game), encoder.get_game_state(other)))
        self.assertEqual(self._assert_policy(game), (732,))
        self.assertEqual(self._assert_policy(other), (732,))
        self.assertIn(731, _indices(game))
        for g in (game, other):
            _apply(g, (732,))
        self.assertFalse(torch.equal(encoder.get_game_state(game), encoder.get_game_state(other)))
        self.assertNotEqual(self._assert_policy(game), self._assert_policy(other))

    def test_public_count_change_or_turn_handoff_invalidates_memory(self):
        game = _only_exchange()
        _apply(game, (597, 731, 606))
        # Simulate an inventory change using conserved pieces; count mismatch
        # alone removes the old proof, without reading the new hidden type.
        opponent = game.players[1]
        game.selected_map.bonus_marker_pool.remove("4Actions")
        opponent.used_bonus_markers.append(st.BonusMarker("4Actions", owner=opponent))
        st.validate_game(game)
        self.assertIn(597, self._assert_policy(game))
        _apply(game, (597, 731))
        self.assertIn(606, self._assert_policy(game))
        _apply(game, (605,))
        self.assertIsNone(game.observed_exchange_noops)
        game = _only_exchange()
        _apply(game, (597, 731, 606, 0, 1, 737))
        self.assertIsNone(game.observed_exchange_noops)
        self.assertEqual(game.current_player.order, 2)

    def test_exact_save_preserves_observed_facts_legacy_save_defaults_to_first_scout(self):
        game = _only_exchange()
        _apply(game, (597, 731, 606))
        expected = self._assert_policy(game)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "exchange.hansa"
            save_game(game, path)
            loaded = load_game(path)
            self.assertEqual(loaded.observed_exchange_noops, game.observed_exchange_noops)
            self.assertEqual(self._assert_policy(loaded), expected)
            self.assertEqual(_indices(loaded), _indices(game))
            delattr(game, "observed_exchange_noops")
            save_game(game, path)
            legacy = load_game(path)
            self.assertIn(597, self._assert_policy(legacy))

    def test_production_collector_allows_first_scout_then_real_different_marker(self):
        game = _fixture(used_upgrade=True)
        script = (597, 731, 606, 597, 731, 603, 594, 720, 258)
        result = st.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, script, completed=True, evaluation=False
        )
        self.assertTrue(
            all(
                not d.receives_terminal_credit and d.reward_to_go == 0 for d in result.decisions[:3]
            )
        )
        self.assertTrue(all(d.receives_terminal_credit for d in result.decisions[3:]))
        self.assertEqual(result.terminal_rewards, (2850, 0, 0))
        self.assertFalse(bool(result.decisions[5].legal_action_mask[606]))
        self.assertTrue(bool(result.decisions[5].legal_action_mask[603]))


if __name__ == "__main__":
    unittest.main()
