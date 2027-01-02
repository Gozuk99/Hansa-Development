"""Magnus uses a current, exact, desktop-legal same-turn victory only."""

from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import Mock, patch

from drawing.game_window import GameWindow, _desktop_proof_mask
from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.game_config import GameConfiguration, PlayerControl
from game.magnus_finish import (
    MagnusFinishQueue,
    WAIT_FOR_FINISH,
    WAIT_SECONDS,
    bind_finish,
)
from game.structured_actions import IncomeInteraction
from game.tactical_finish import find_tactical_finish
from game.win_rollout import LiveRollouts, RolloutResult, score_outlook, snapshot_for_rollout
from tests.near_term_fixtures import shared_near_term_win


def fixture():
    game = shared_near_term_win(14_000_042, max_attempts=2).game
    game.current_player.messages_enabled = False
    game.current_player.control = PlayerControl.MAGNUS
    game.ai_model = object()
    finish = find_tactical_finish(snapshot_for_rollout(game), max_seconds=2)
    assert finish is not None
    return game, finish


def window_for(game):
    window = GameWindow.__new__(GameWindow)
    window.game = game
    window.magnus_finish = MagnusFinishQueue()
    window.live_rollouts = LiveRollouts()
    window.rng = Random(124)
    window._htn_actions = []
    window.suggestion = ()
    window.opening_odds = False
    ordinary = next(
        i for i in _desktop_proof_mask(game) if isinstance(CODEC.decode(i), IncomeInteraction)
    )
    window._rank_legal_actions = Mock(
        return_value=[(i, 100.0 if i == ordinary else 0.0) for i in _desktop_proof_mask(game)]
    )
    return window, ordinary


class DesktopMagnusFinishTests(TestCase):
    def setUp(self):
        # Correctness should not depend on loaded CI scheduling within the
        # production UI frame budget; a separate test exercises expiration.
        budget = patch("game.magnus_finish.BIND_SECONDS", 1.0)
        budget.start()
        self.addCleanup(budget.stop)

    def test_actual_desktop_uses_proved_sequence_instead_of_high_q_income(self):
        game, finish = fixture()
        window, ordinary = window_for(game)
        self.addCleanup(window.live_rollouts.close)
        self.assertNotEqual(ordinary, finish.action_indices[0])
        self.assertEqual(window.choose_ai_action(window.legal_actions()), ordinary)
        window._rank_legal_actions.reset_mock()
        estimate = RolloutResult(0, 0, 0, None, finish)
        for step, expected in enumerate(finish.action_indices):
            action = window._next_ai_action(window.legal_actions(), estimate if not step else None)
            self.assertEqual(action, expected)
            window._apply_action(action)
        self.assertTrue(game.game_end)
        self.assertEqual(game.end_the_game(), [game.players[finish.winner_seat - 1]])
        self.assertEqual(window._htn_actions, list(finish.action_indices))
        self.assertFalse(window.magnus_finish.steps)
        window._rank_legal_actions.assert_not_called()

    def test_stale_worker_wait_is_bounded_and_never_selects_old_proof(self):
        game, finish = fixture()
        queue = MagnusFinishQueue()
        stale = RolloutResult(0, 0, 0, None, finish)
        args = (game, _desktop_proof_mask(game), stale, 1, _desktop_proof_mask)
        self.assertIs(queue.choose(*args, now=10), WAIT_FOR_FINISH)
        self.assertIsNone(queue.choose(*args, now=10 + WAIT_SECONDS + 0.01))
        self.assertFalse(queue.steps)

    def test_full_desktop_mask_is_verified_before_committing_any_step(self):
        game, finish = fixture()
        self.assertTrue(bind_finish(game, finish, _desktop_proof_mask))
        blocked_step = finish.action_indices[-1]

        def mask(board):
            return tuple(i for i in _desktop_proof_mask(board) if i != blocked_step)

        self.assertFalse(bind_finish(game, finish, mask))
        self.assertFalse(bind_finish(game, replace(finish, winner_seat=1), _desktop_proof_mask))
        self.assertFalse(
            bind_finish(game, replace(finish, final_scores=(99, 99, 99)), _desktop_proof_mask)
        )
        self.assertFalse(game.game_end)

    def test_external_action_or_invalidated_step_discards_entire_queue(self):
        game, finish = fixture()
        queue = MagnusFinishQueue()
        result = RolloutResult(0, 0, 0, None, finish)
        first = queue.choose(game, _desktop_proof_mask(game), result, 0, _desktop_proof_mask)
        self.assertEqual(first, finish.action_indices[0])
        queue.record_action(-123, 0)
        self.assertFalse(queue.steps)
        first = queue.choose(game, _desktop_proof_mask(game), result, 0, _desktop_proof_mask)
        game.apply_action(first)
        queue.record_action(first, 0)
        self.assertTrue(queue.steps)
        second = queue.steps[0].action_index
        mask = tuple(i for i in _desktop_proof_mask(game) if i != second)
        self.assertNotEqual(queue.choose(game, mask, None, 1, _desktop_proof_mask), second)
        self.assertFalse(queue.steps)

    def test_no_proof_uses_original_q_and_hard_does_not_wait(self):
        game, finish = fixture()
        window, ordinary = window_for(game)
        self.addCleanup(window.live_rollouts.close)
        self.assertEqual(
            window._next_ai_action(window.legal_actions(), score_outlook(game, 0)), ordinary
        )
        game.current_player.control = PlayerControl.HARD
        window.choose_ai_action = Mock(return_value=ordinary)
        result = RolloutResult(0, 0, 0, None, finish)
        self.assertEqual(window._next_ai_action(window.legal_actions(), result), ordinary)
        window.choose_ai_action.assert_called_once()

    def test_mission_promo_and_openings_do_not_wait(self):
        for config in (
            GameConfiguration(seed=42, use_mission_cards=True),
            GameConfiguration(seed=42, use_promo_markers=True),
            GameConfiguration(seed=42),
        ):
            game = config.create_game()
            queue = MagnusFinishQueue()
            self.assertIsNone(
                queue.choose(game, _desktop_proof_mask(game), None, 0, _desktop_proof_mask)
            )

    def test_legacy_rule_positions_do_not_override_desktop_choices(self):
        game, finish = fixture()
        window, ordinary = window_for(game)
        self.addCleanup(window.live_rollouts.close)
        game.explicit_bonus_end_turn = False
        estimate = RolloutResult(0, 0, 0, None, finish)
        self.assertEqual(window._next_ai_action(window.legal_actions(), estimate), ordinary)
        for map_num, attr, version in (
            (2, "green_city_tribute_rules_version", 1),
            (3, "britannia_rules_version", 0),
        ):
            legacy = GameConfiguration(map_num=map_num, seed=42).create_game()
            legacy.current_player.score = 19
            setattr(legacy, attr, version)
            self.assertIsNone(
                MagnusFinishQueue().choose(
                    legacy, _desktop_proof_mask(legacy), None, 0, _desktop_proof_mask
                )
            )

    def test_swap_win_can_bind_for_all_maps_and_player_counts(self):
        from tests.test_permission_swap_planning import _swap_fixture

        winners = 0
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, expected = _swap_fixture(m, n)
                    finish = find_tactical_finish(snapshot_for_rollout(game), max_seconds=2)
                    if finish is None:
                        # Some real fixture cells are ties, not sole wins.
                        continue
                    bindings = bind_finish(game, finish, _desktop_proof_mask)
                    self.assertTrue(bindings)
                    winners += 1
                    self.assertEqual(tuple(step.action_index for step in bindings), expected)
                    self.assertFalse(game.game_end)
        self.assertEqual(winners, 8)

    def test_bind_deadline_expiration_declines_proof(self):
        game, finish = fixture()
        with patch("game.magnus_finish.BIND_SECONDS", 0.0):
            self.assertFalse(bind_finish(game, finish, _desktop_proof_mask))
        self.assertFalse(game.game_end)

    def test_desktop_event_loop_renders_and_quits_while_waiting(self):
        import pygame

        game, _ = fixture()
        window, _ = window_for(game)
        self.addCleanup(window.live_rollouts.close)
        window.screen = Mock()
        window.display = Mock()
        window.draw_turn_panel = Mock()
        window.draw_score_panel = Mock()
        window.draw_evaluation = Mock(return_value=None)
        window.clock = Mock()
        window._apply_action = Mock()
        with (
            patch("drawing.game_window.redraw_window"),
            patch("drawing.game_window.capture_outlook", return_value=None),
            patch.object(pygame.event, "get", side_effect=[[], [pygame.event.Event(pygame.QUIT)]]),
        ):
            window._run()
        self.assertEqual(window.display.present.call_count, 2)
        self.assertEqual(window.clock.tick.call_count, 2)
        window._apply_action.assert_not_called()

    def test_three_bm_exhaustion_uses_legal_queue_independent_of_draw_order(self):
        from tests.test_tactical_marker_exhaustion import fixture as marker_fixture

        outcomes = []
        for reverse in (False, True):
            game, _ = marker_fixture(3, 5, ("4Actions", "SwapOffice", "PlaceAdjacent"))
            if reverse:
                game.selected_map.bonus_marker_pool.reverse()
            game.current_player.control = PlayerControl.MAGNUS
            game.ai_model = object()
            finish = find_tactical_finish(snapshot_for_rollout(game), max_seconds=2)
            self.assertIsNotNone(finish)
            window, _ = window_for(game)
            self.addCleanup(window.live_rollouts.close)
            estimate = RolloutResult(0, 0, 0, None, finish)
            for step, expected in enumerate(finish.action_indices):
                chosen = window._next_ai_action(
                    window.legal_actions(), estimate if not step else None
                )
                self.assertEqual(chosen, expected)
                window._apply_action(chosen)
            self.assertTrue(game.game_end and game.bonus_pool_exhausted_during_claim)
            self.assertLess(max(p.score for p in game.players), 20)
            self.assertEqual(game.end_the_game(), [game.players[finish.winner_seat - 1]])
            self.assertEqual(window._htn_actions, list(finish.action_indices))
            outcomes.append((finish.action_indices, finish.final_scores))
        self.assertEqual(outcomes[0], outcomes[1])
