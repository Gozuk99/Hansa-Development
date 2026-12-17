from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from game.game_config import GameConfiguration, PlayerControl
from game.game_info import GAME_END_SCORE, Game
from game.persistence import save_game
from notation.review import suggestions
from tools.capture_close_calls import candidate_record, late_game_reasons, main, run


class FrozenQ:
    def __init__(self, game):
        self.output = torch.full((1, len(game.ai_action_mask())), 3.0)
        groups = suggestions(game, self, len(game.ai_action_mask()))
        for (group, _), score in zip(groups, (22, 21, 20)):
            self.output[0, list(group)] = score

    def forward_q(self, _features):
        if not torch.is_inference_mode_enabled():
            raise AssertionError("Q scoring should not compute gradients")
        return self.output


class CaptureCloseCallTests(unittest.TestCase):
    @staticmethod
    def args(output, saves, **overrides):
        options = dict(
            output=output,
            saves=saves,
            engine_revision="a" * 40,
            max_inputs=5,
            max_states=4,
            score_gap=4,
            city_gap=1,
            markers_remaining=2,
            top=3,
            max_q_gap=2,
            min_best_q=None,
        )
        return SimpleNamespace(**(options | overrides))

    def test_late_gate_uses_map_cities_score_and_marker_supply(self):
        for map_num in (1, 2, 3):
            game = Game(map_num, 4, seed=5)
            settings = dict(score_gap=4, city_gap=1, markers_remaining=2)
            self.assertEqual(late_game_reasons(game, **settings), [])
            game.players[0].score = GAME_END_SCORE - 4
            self.assertEqual(late_game_reasons(game, **settings), ["near_score_limit"])
            game.players[0].score = 0
            game.selected_map.bonus_marker_pool[:] = game.selected_map.bonus_marker_pool[:2]
            self.assertEqual(late_game_reasons(game, **settings), ["near_marker_pool_exhaustion"])
            # Use the map's configured limit, not a hard-coded city count.
            game.selected_map.max_full_cities = 1
            self.assertIn("near_full_city_limit", late_game_reasons(game, **settings))
            game.game_end = True
            self.assertEqual(late_game_reasons(game, **settings), [])

    def test_raw_q_gap_and_all_legal_groups_without_applying_moves(self):
        game = Game(1, 4, seed=5)
        model = FrozenQ(game)
        with patch.object(game, "apply_ai_action", side_effect=AssertionError):
            ranked = candidate_record(game, model, top=3, max_q_gap=2, min_best_q=22)
            self.assertEqual(ranked["top_q_gap"], 2)
            candidates = ranked["candidates"]
            self.assertEqual([c["mean_member_q"] for c in candidates[:3]], [22, 21, 20])
            indices = [a["index"] for c in candidates for a in c["actions"]]
            self.assertEqual(sorted(indices), [i for i, v in enumerate(game.ai_action_mask()) if v])
            self.assertTrue(all("type" in a for c in candidates for a in c["actions"]))
            self.assertIsNone(candidate_record(game, model, top=3, max_q_gap=1.9, min_best_q=None))
            self.assertIsNone(candidate_record(game, model, top=2, max_q_gap=2, min_best_q=23))
            model.output[0, indices[0]] = torch.nan
            with self.assertRaisesRegex(ValueError, "non-finite"):
                candidate_record(game, model, top=2, max_q_gap=2, min_best_q=None)

    def test_exact_bytes_dedup_header_changes_and_dataset_cap(self):
        game = Game(2, 4, seed=5)
        game.players[0].score = GAME_END_SCORE - 4
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = save_game(game, root / "first.hansa")
            edited = json.loads(source.read_text(encoding="utf-8"))
            edited["metadata"]["created_at"] = "different header timestamp"
            duplicate = root / "duplicate.hansa"
            duplicate.write_text(json.dumps(edited), encoding="utf-8")
            output = root / "captures"
            result = run(self.args(output, [source, duplicate]), FrozenQ(game), "b" * 64)
            self.assertEqual((result["saved"], result["duplicate"]), (1, 1))
            (captured,) = output.glob("state-*")
            self.assertEqual((captured / "position.hansa").read_bytes(), source.read_bytes())
            data = json.loads((captured / "capture.json").read_text(encoding="utf-8"))
            self.assertEqual(data["seed"], 5)
            self.assertEqual(data["top_q_gap"], 2)
            self.assertEqual(data["model_sha256"], "b" * 64)
            result = run(self.args(output, [source], max_states=1), FrozenQ(game), "b" * 64)
            self.assertEqual(result["examined"], 0)
            result = run(
                self.args(root / "limited", [source, duplicate], max_inputs=1),
                FrozenQ(game),
                "b" * 64,
            )
            self.assertEqual((result["examined"], result["saved"]), (1, 1))

    def test_cli_uses_only_the_explicit_model_for_a_save_with_ai_seats(self):
        game = Game(1, 4, seed=5)
        game.configuration = GameConfiguration(
            player_count=4, player_controls=(PlayerControl.EASY,) + (PlayerControl.HUMAN,) * 3
        )
        game.players[0].score = GAME_END_SCORE - 4
        model = FrozenQ(game)
        model.load_model = Mock(
            side_effect=lambda source: self.assertEqual(source.read(), b"weights")
        )
        model.eval = Mock()
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            position = save_game(game, root / "ai-seats.hansa")
            weights = root / "trusted.pth"
            weights.write_bytes(b"weights")
            with (
                patch("ai.ai_model.HansaNN", return_value=model),
                patch.object(GameConfiguration, "_load_ai_model", side_effect=AssertionError),
            ):
                self.assertEqual(
                    main(
                        [
                            str(position),
                            "--output",
                            str(root / "out"),
                            "--engine-revision",
                            "a" * 40,
                            "--max-q-gap",
                            "1",
                            "--trusted-mature-model",
                            str(weights),
                        ]
                    ),
                    0,
                )
            model.load_model.assert_called_once()
            model.eval.assert_called_once()
            (record,) = (root / "out").glob("state-*/capture.json")
            self.assertEqual(
                json.loads(record.read_text(encoding="utf-8"))["model_sha256"],
                hashlib.sha256(b"weights").hexdigest(),
            )

    def test_invalid_state_writes_no_record_and_missing_mature_model_gate_stops(self):
        game = Game(1, 4, seed=5)
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            root = Path(directory)
            invalid = root / "broken.hansa"
            invalid.write_text("not a snapshot", encoding="utf-8")
            output = root / "captures"
            result = run(self.args(output, [invalid]), FrozenQ(game), "b" * 64)
            self.assertEqual(result["invalid"], 1)
            self.assertEqual(list(output.iterdir()), [])
            with self.assertRaises(SystemExit):
                main(
                    [
                        str(invalid),
                        "--output",
                        str(output),
                        "--engine-revision",
                        "a" * 40,
                        "--max-q-gap",
                        "2",
                    ]
                )


if __name__ == "__main__":
    unittest.main()
