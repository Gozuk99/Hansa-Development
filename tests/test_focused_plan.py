from collections import Counter
import unittest

from training.focused_plan import (
    FOCUSED_BATCH_SIZE,
    FOCUSED_PROFILE,
    FOCUSED_SEED_WINDOW,
    LEGACY_FOCUSED_PROFILE,
    focused_resume_origin,
    focused_seed,
    focused_slot,
)
from training.training_balance import CONFIGURATIONS


class FocusedPlanTests(unittest.TestCase):
    def test_batch_has_250_per_arm_and_balanced_cells(self):
        for batch in range(4):
            start = batch * FOCUSED_BATCH_SIZE
            slots = [focused_slot(124, start + i) for i in range(FOCUSED_BATCH_SIZE)]
            for focused in (False, True):
                cells = Counter((s.map_num, s.player_count) for s in slots if s.focused == focused)
                self.assertEqual(set(cells), set(CONFIGURATIONS))
                self.assertEqual(sum(cells.values()), 250)
                self.assertLessEqual(max(cells.values()) - min(cells.values()), 1)
            indices = list(range(start // 2, (start + FOCUSED_BATCH_SIZE) // 2))
            self.assertEqual([s.index for s in slots[::2]], indices)
            self.assertEqual([s.index for s in slots[1::2]], indices)

    def test_each_stratum_rotates_only_supported_families(self):
        for board, seats in CONFIGURATIONS:
            slots = [focused_slot(124, i) for i in range(360) if i % 2]
            actual = [s.family for s in slots if (s.map_num, s.player_count) == (board, seats)]
            expected = {"early_upgrade", "move_to_claim", "network_keys", "merchant_office"}
            if board == 3:
                expected.add("regional_move_to_claim")
            for offset in range(0, len(actual), len(expected)):
                self.assertEqual(set(actual[offset : offset + len(expected)]), expected)

    def test_keys_occurrences_rotate_all_network_sizes_in_every_stratum(self):
        slots = [focused_slot(124, i) for i in range(360) if i % 2]
        for board, seats in CONFIGURATIONS:
            occurrences = [
                s.occurrence
                for s in slots
                if (s.map_num, s.player_count, s.family) == (board, seats, "network_keys")
            ]
            self.assertGreaterEqual(len(occurrences), 4)
            self.assertEqual(occurrences, list(range(len(occurrences))))
            self.assertEqual({occurrence % 4 for occurrence in occurrences[:4]}, {0, 1, 2, 3})

    def test_v3_preserves_normal_slots_and_v2_golden_diagnostics(self):
        goldens = {
            1: (0, 1, 3, "move_to_claim", 0),
            53: (26, 1, 4, "move_to_claim", 0),
            499: (249, 3, 5, "move_to_claim", 6),
            501: (250, 3, 4, "regional_move_to_claim", 7),
            999: (499, 1, 5, "move_to_claim", 18),
        }
        for cursor, expected in goldens.items():
            slot = focused_slot(124, cursor, profile=LEGACY_FOCUSED_PROFILE)
            self.assertEqual(
                (slot.index, slot.map_num, slot.player_count, slot.family, slot.occurrence),
                expected,
            )
        for cursor in range(0, 1000, 2):
            self.assertEqual(
                focused_slot(124, cursor), focused_slot(124, cursor, profile=LEGACY_FOCUSED_PROFILE)
            )

    def test_retry_windows_are_disjoint_and_cursor_reproducible(self):
        generated = [focused_seed(i, retry, 5) for i in range(50, 60) for retry in range(6)]
        self.assertEqual(generated, sorted(set(generated)))
        self.assertTrue(all(b - a == FOCUSED_SEED_WINDOW for a, b in zip(generated, generated[1:])))
        self.assertEqual(focused_slot(124, 500), focused_slot(124, 500))
        with self.assertRaises(ValueError):
            focused_seed(50, 6, 5)

    def test_resume_requires_pinned_policy_holdout_and_completed_boundary(self):
        policy = {"full_income_square_green_city": True, "retry_limit": 5, "curriculum_seed": 124}
        metadata = {
            "focused_profile": FOCUSED_PROFILE,
            "focused_origin_generation": 1000,
            "focused_holdout_id": "original",
            "focused_policy": policy,
        }
        self.assertEqual(focused_resume_origin({}, 1000, "original", policy), 1000)
        self.assertEqual(focused_resume_origin(metadata, 1500, "original", policy), 1000)
        previous = {**metadata, "focused_profile": LEGACY_FOCUSED_PROFILE}
        self.assertEqual(focused_resume_origin(previous, 1500, "original", policy), 1000)
        with self.assertRaises(ValueError):
            focused_resume_origin(previous, 1499, "original", policy)
        for invalid in (
            {"focused_profile": LEGACY_FOCUSED_PROFILE},
            {**previous, "focused_holdout_id": "changed"},
            {**previous, "focused_policy": {}},
        ):
            with self.assertRaises(ValueError):
                focused_resume_origin(invalid, 1500, "original", policy)
        for invalid in (
            {**metadata, "focused_profile": "wrong"},
            {**metadata, "focused_profile": "generated_focus_v1"},
            {**metadata, "focused_origin_generation": 1001},
            {**metadata, "focused_holdout_id": "changed"},
            {**metadata, "focused_policy": {"full_income_square_green_city": False}},
            {**metadata, "focused_policy": {**policy, "retry_limit": 2}},
            {**metadata, "focused_policy": {**policy, "curriculum_seed": 100}},
            {"focused_profile": FOCUSED_PROFILE},
        ):
            with self.assertRaises(ValueError):
                focused_resume_origin(invalid, 1500, "original", policy)
