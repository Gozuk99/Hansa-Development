import json
from pathlib import Path
import unittest
from unittest.mock import patch

from game.game_runner import create_headless_game
from tools.capture_close_calls import show_capture


class CloseCallReplayOffsetTests(unittest.TestCase):
    def test_show_capture_prints_recorded_replay_offset_when_present(self):
        game = create_headless_game(2, 3, seed=124)
        moves = [index for index, legal in enumerate(game.ai_action_mask()) if legal][:2]
        fingerprint = "a" * 64
        folder = Path(f"state-{fingerprint}")
        record = {
            "capture_version": 1,
            "state_payload_sha256": fingerprint,
            "top_count": 2,
            "late_game_reasons": ["near_score_limit"],
            "model_sha256": "b" * 64,
            "top_q_gap": 1.0,
            "candidates": [
                {"rank": rank, "mean_member_q": 4 - rank, "actions": [{"index": move}]}
                for rank, move in enumerate(moves, 1)
            ],
        }
        for offset in (0, 25, "legacy", -1):
            with self.subTest(offset=offset):
                source = {"archive_sha256": "c" * 64, "recorded_action_index": moves[0]}
                if offset != "legacy":
                    source["after_interactions"] = offset
                with (
                    patch.object(Path, "is_symlink", return_value=False),
                    patch.object(Path, "is_file", return_value=True),
                    patch.object(
                        Path,
                        "read_text",
                        autospec=True,
                        return_value=json.dumps(record | {"source_evaluation": source}),
                    ) as read_text,
                    patch("tools.capture_close_calls.load_game", return_value=game) as load,
                ):
                    if offset == -1:
                        with self.assertRaisesRegex(ValueError, "invalid recorded replay offset"):
                            show_capture(folder)
                    else:
                        output = show_capture(folder)
                        if offset == "legacy":
                            self.assertNotIn("Replay position", output)
                        else:
                            self.assertIn(
                                f"Replay position (from capture): after {offset} interactions",
                                output.splitlines(),
                            )
                read_text.assert_called_once_with(folder / "capture.json", encoding="utf-8")
                load.assert_called_once_with(
                    folder / "position.hansa",
                    restore_ai_model=False,
                    expected_payload_sha256=fingerprint,
                )
