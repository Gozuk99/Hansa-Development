from types import SimpleNamespace
from unittest import TestCase

import pygame

from drawing.outlook_review import capture_outlook, compare_outlook, draw_outlook_review
from game.game_info import Game
from game.tactical_finish import TacticalFinish
from game.win_rollout import RolloutResult
from map_data.constants import BLUE, GREEN, PURPLE


def example_game():
    players = [
        SimpleNamespace(
            order=seat,
            color=color,
            actions_index=actions,
            final_score=score,
            final_score_breakdown={"Largest Network Points": network},
        )
        for seat, (color, actions, score, network) in enumerate(
            [(GREEN, 2, 23, 20), (BLUE, 1, 23, 6), (PURPLE, 1, 23, 12)], start=1
        )
    ]
    game = SimpleNamespace(game_end=False, players=players)
    game.end_the_game = lambda: Game.end_the_game(game)
    return game


class OutlookReviewTests(TestCase):
    def test_review_saves_last_public_shares_and_uses_official_tiebreak(self):
        game = example_game()
        result = RolloutResult(3, 0, 0, (0.5, 0.25, 0.25))
        snapshot = capture_outlook(game, result, revision=3)
        self.assertEqual(snapshot.heading, "Outlook shares")
        self.assertIsNone(capture_outlook(game, result, revision=4))
        self.assertIsNone(capture_outlook(game, None, revision=4))
        self.assertIsNone(compare_outlook(game, snapshot))

        game.game_end = True
        self.assertIsNone(capture_outlook(game, result, revision=3))
        comparison = compare_outlook(game, snapshot)
        self.assertEqual([row.seat for row in comparison.rows], [3, 1, 2])
        self.assertEqual([row.prior for row in comparison.rows], ["0.75", "1.50", "0.75"])
        self.assertEqual([row.final_score for row in comparison.rows], [23, 23, 23])
        self.assertEqual([row.won for row in comparison.rows], [True, False, False])

    def test_review_keeps_conditional_points_distinct_and_marks_shared_winners(self):
        game = example_game()
        finish = TacticalFinish(1, (25, 17, 14), (3,))
        snapshot = capture_outlook(game, RolloutResult(4, 0, 0, None, finish), revision=4)
        game.players[1].final_score_breakdown["Largest Network Points"] = 12
        game.game_end = True
        comparison = compare_outlook(game, snapshot)
        self.assertEqual(comparison.prior_heading, "If line played")
        self.assertEqual([row.prior for row in comparison.rows], ["17", "14", "25"])
        self.assertEqual([row.won for row in comparison.rows], [True, True, False])

        pygame.font.init()
        canvas = pygame.Surface((280, 200))
        draw_outlook_review(canvas, pygame.font.Font(None, 16), comparison, left=0, top=0)
        self.assertEqual(canvas.get_at((10, 66))[:3], BLUE)
        self.assertEqual(canvas.get_at((6, 63))[:3], (223, 215, 185))

    def test_review_without_prior_result_does_not_invent_a_forecast(self):
        game = example_game()
        game.game_end = True
        comparison = compare_outlook(game, None)
        self.assertEqual(comparison.prior_heading, "No prior outlook")
        self.assertEqual([row.prior for row in comparison.rows], ["—", "—", "—"])
