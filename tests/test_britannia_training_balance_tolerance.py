"""Regression tests for the opt-in Britannia End training balance tolerance."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from game.loaded_state_validation import validate_loaded_game
from training.balanced_state_generator import (
    BRITANNIA_END_TRAINING_SCORE_SPREAD,
    DEFAULT_PROJECTED_SCORE_SPREAD,
    BalancedGenerationRequest,
    EndingCondition,
    StartingPosition,
    generate_balanced_state,
    save_balanced_state,
)

# The original projected-score constraint rejected 97 candidates for this seed.
_HARD_SEED = 27793863378340000
_SEED_STEP = 1_000_003


class BritanniaTrainingBalanceToleranceTests(unittest.TestCase):
    def setUp(self):
        self.request = BalancedGenerationRequest(
            seed=_HARD_SEED,
            map_num=3,
            player_count=5,
            ending_condition=EndingCondition.NEAR_SCORE,
            score_range=(16, 17),
            development_range=(9, 11),
            bonus_markers_remaining=1,
            completed_cities_below_limit=2,
            starting_position=StartingPosition.TWO_DECISIONS_BEFORE,
            prepared_routes_one_short=True,
            round_range=(16, 20),
        )

    def test_hard_end_seed_accepts_valid_board_earlier_without_changing_raw_score_range(self):
        self.assertEqual(self.request.projected_score_spread, DEFAULT_PROJECTED_SCORE_SPREAD)
        strict = generate_balanced_state(self.request, max_attempts=98)
        relaxed = generate_balanced_state(
            replace(self.request, projected_score_spread=BRITANNIA_END_TRAINING_SCORE_SPREAD),
            max_attempts=17,
        )
        self.assertEqual(strict.attempt_seed, _HARD_SEED + 97 * _SEED_STEP)
        self.assertEqual(relaxed.attempt_seed, _HARD_SEED + 16 * _SEED_STEP)
        for generated, spread in ((strict, 3), (relaxed, 8)):
            game = generated.game
            validate_loaded_game(game)
            self.assertFalse(game.game_end)
            self.assertTrue(game.get_legal_actions())
            self.assertEqual((game.map_num, len(game.players)), (3, 5))
            self.assertTrue(all(16 <= p.score <= 17 for p in game.players))
            self.assertTrue(16 <= game.round_number <= 20)
            self.assertTrue(all(9 <= n <= 11 for n in generated.starting_development_by_seat))
            projected = game.projected_scores()
            self.assertEqual(max(projected) - min(projected), spread)
        with TemporaryDirectory() as directory:
            strict_path, strict_metadata = save_balanced_state(strict, Path(directory))
            relaxed_path, relaxed_metadata = save_balanced_state(relaxed, Path(directory))
            self.assertNotEqual(strict_path, relaxed_path)
            self.assertNotIn("projected_score_spread", json.loads(strict_metadata.read_text()))
            self.assertEqual(json.loads(relaxed_metadata.read_text())["projected_score_spread"], 8)

    def test_nondefault_spread_rejected_outside_britannia_end_near_score(self):
        for change in (
            {"map_num": 1},
            {"map_num": 2},
            {"ending_condition": EndingCondition.NEAR_BONUS_MARKERS},
            {"ending_condition": EndingCondition.NEAR_COMPLETED_CITIES},
            {"prepare_ending_condition": False},
            {"score_range": (12, 15)},
            {"round_range": (11, 15)},
        ):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "Britannia End near-score"):
                    generate_balanced_state(
                        replace(self.request, projected_score_spread=8, **change),
                        max_attempts=1,
                    )
        for value in (True, 2, 5, 9, 8.0):
            with self.subTest(spread=value):
                with self.assertRaisesRegex(ValueError, "Unsupported projected-score spread"):
                    generate_balanced_state(
                        replace(self.request, projected_score_spread=value), max_attempts=1
                    )
