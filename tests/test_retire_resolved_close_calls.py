import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from game.game_config import GameConfiguration
from game.persistence import save_game
from tools.retire_resolved_close_calls import inspect_positions
from training.practice_positions import save_close_call_practice, save_practice_position


class ResolvedCloseCallRetirementTests(unittest.TestCase):
    def test_preview_apply_and_manual_scope(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            root = folder / "training"
            game = GameConfiguration(seed=21).create_game()
            ordinary = save_game(game, folder / "original.hansa")
            document = json.loads(ordinary.read_text(encoding="utf-8"))
            active, created = save_close_call_practice(
                game, document, stage="late", discovery={}, root=root
            )
            self.assertTrue(created)
            manual = save_practice_position(game, stage="late", root=root)
            retired = root / "retired" / active.relative_to(root)
            before = active.read_bytes()
            manual_bytes = manual.read_bytes()
            models = [(object(), "a" * 64), (object(), "b" * 64)]
            scores = ([((1, 2), 3.0), ((0,), 0.0)], [0.0, 3.0, 3.0])
            with (
                patch("training.practice_positions.PRACTICE_ROOT", root),
                patch(
                    "tools.retire_resolved_close_calls.ranked_action_values",
                    return_value=scores,
                ) as rank,
            ):
                with self.assertRaisesRegex(ValueError, "AI-found"):
                    inspect_positions([active, manual], models, margin=2.0, apply=True)
                rank.assert_not_called()
                self.assertTrue(active.is_file())

                report = inspect_positions([active, active], models, margin=2.0)
                self.assertEqual([row["status"] for row in report["positions"]], ["eligible"])
                self.assertFalse(retired.exists())

                report = inspect_positions([active], models, margin=2.0, apply=True)
                self.assertEqual([row["status"] for row in report["positions"]], ["retired"])
            self.assertFalse(active.exists())
            self.assertEqual(retired.read_bytes(), before)
            self.assertEqual(manual.read_bytes(), manual_bytes)

    def test_resolution_requires_consistent_finite_top_two_margin(self):
        approvals = [((1,), 4.0), ((0,), 0.0)]
        inputs = [(object(), "a" * 64), (object(), "b" * 64)]
        metadata = {"source": "close_calls", "payload_sha256": "f" * 64}
        path = Path("example.hansa")
        for alternative, raw in (
            ([((0,), 5.0), ((1,), 1.0)], [5.0, 1.0]),
            ([((1,), 4.0), ((0,), 3.5)], [3.5, 4.0]),
            ([((1,), 4.0)], [0.0, 4.0]),
            (approvals, [float("nan"), 4.0]),
        ):
            with (
                self.subTest(alternative=alternative, raw=raw),
                patch(
                    "tools.retire_resolved_close_calls.load_practice_position",
                    return_value=(object(), metadata),
                ),
                patch(
                    "tools.retire_resolved_close_calls.ranked_action_values",
                    side_effect=[(approvals, [0.0, 4.0]), (alternative, raw)],
                ),
                patch("tools.retire_resolved_close_calls.retire_practice_position") as retire,
            ):
                report = inspect_positions([path], inputs, margin=2.0, apply=True)
                self.assertEqual(report["positions"][0]["status"], "keep")
                retire.assert_not_called()

        with self.assertRaisesRegex(ValueError, "distinct file hashes"):
            inspect_positions([path], [inputs[0], inputs[0]], margin=2.0, apply=True)


if __name__ == "__main__":
    unittest.main()
