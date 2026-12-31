import unittest

from training.turn_run_metrics import TurnRunMetrics


class TurnRunMetricsTests(unittest.TestCase):
    def test_streaks_span_different_seat_handoffs_and_reset_separately(self):
        tracker = TurnRunMetrics(eligible=False)
        tracker.record(move=True)
        tracker.record(move=True)
        tracker.handoff()
        self.assertEqual(tracker.summary(), (0, 0, 0))
        for _ in range(5):
            tracker.record(move=True)
            tracker.record(move=True)
            tracker.handoff()
        self.assertEqual(tracker.summary(), (5, 5, 5))
        tracker.record()
        tracker.record(move=True)
        tracker.handoff()
        self.assertEqual(tracker.summary(), (6, 6, 5))
        tracker.record(claim=True)
        tracker.handoff()
        tracker.record(move=True)
        tracker.record(move=True)
        tracker.handoff()
        self.assertEqual(tracker.summary(), (8, 6, 5))
        # Partially observed last turn is not a finished handoff.
        tracker.record(move=True)
        tracker.record(move=True)
        self.assertEqual(tracker.summary(), (8, 6, 5))


class TurnRunCollectorTests(unittest.TestCase):
    def test_completed_game_matches_independent_replay(self):
        from copy import deepcopy
        from contextlib import redirect_stdout
        from io import StringIO
        from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
        from game.game_info import apply_replay_action
        from game.game_runner import create_headless_game
        from game.structured_actions import RouteInteraction
        from game.turn_state import TurnPhase
        from tests import test_earned_upgrade_reporting as fixtures

        board = create_headless_game(1, 3, seed=124)
        result = fixtures.EarnedUpgradeReportingTests().collect(board)
        replay = deepcopy(board)
        turns = []
        paid = moves = claims = 0
        for index in result.action_trace:
            turn = replay.turn_number
            actor = replay.current_player
            before = actor.paid_actions_spent_this_turn
            phase = replay.turn_phase
            with redirect_stdout(StringIO()):
                apply_replay_action(replay, index)
            if actor.paid_actions_spent_this_turn == before + 1:
                paid += 1
                moves += int(phase is TurnPhase.MOVE_PIECES)
                claims += int(
                    isinstance(CODEC.decode(index), RouteInteraction)
                    and phase in (TurnPhase.ACTIONS, TurnPhase.PLACE_ADJACENT_ROUTE)
                )
            if replay.turn_number != turn and not replay.game_end:
                turns.append((paid, moves, claims))
                paid = moves = claims = 0
        self.assertTrue(replay.game_end)
        self.assertGreater(len(turns), 0)

        def longest(sequence):
            best = running = 0
            for flag in sequence:
                running = running + 1 if flag else 0
                best = max(best, running)
            return best

        self.assertEqual(result.observed_full_player_turns, len(turns))
        self.assertEqual(
            result.longest_claimless_player_turn_streak, longest(c == 0 for _, _, c in turns)
        )
        self.assertEqual(
            result.longest_all_move_player_turn_streak,
            longest(p >= 2 and p == m for p, m, _ in turns),
        )
