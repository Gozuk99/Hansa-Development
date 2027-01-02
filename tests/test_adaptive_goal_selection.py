"""Regression guards for strategic coach candidate filtering."""

from unittest import TestCase

from game.adaptive_goals import AdaptiveGoal
from game.game_runner import create_headless_game
from training.adaptive_goal_selection import late_adaptive_candidates


class AdaptiveGoalSelectionTests(TestCase):
    def test_late_admission_checks_each_candidate(self):
        game = create_headless_game(1, 3, seed=712)
        prestige = AdaptiveGoal(1, 0, 1, "Prestige", "claim", 1, 8, ready=True)
        setup = AdaptiveGoal(2, 1, 2, "Prestige", "setup", 2, 8)
        book = AdaptiveGoal(3, 2, 3, "Book", "setup", 2, 0, 4)
        tile = AdaptiveGoal(4, None, None, "ActionTile", "tile", 1, 0, 4, ready=True)
        self.assertEqual(
            late_adaptive_candidates(game, (prestige, book, setup, tile), {}),
            (prestige, tile),
        )
        # Preserve the existing late strategic gate (do not replace routine
        # development merely because a lower-valued late option exists).
        self.assertEqual(late_adaptive_candidates(game, (book, prestige), {}), ())
