from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import validate_action_schema_metadata
from game.game_runner import legal_action_indices
from game.persistence import load_game
from game.structured_actions import IncomeInteraction, PostInteraction
from game.turn_state import TurnPhase
from tools import generate_training_states as generator


class Map2OpeningPositionsTests(unittest.TestCase):
    def test_cli_saves_three_replayable_depths_for_both_openings(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            output = Path(temp)
            args = ["--map2-opening-practice", "--output", str(output)]
            generator.main(args)
            folder = output / "map2-opening-practice"
            manifest_path = folder / "manifest.json"
            original = manifest_path.read_bytes()
            manifest = json.loads(original)
            self.assertEqual(manifest["purpose"], "map2-opening-practice")
            self.assertFalse((output / "evaluation").exists())
            validate_action_schema_metadata(manifest, "Opening practice")
            rows = manifest["fixtures"]
            self.assertEqual(len(rows), 24)
            self.assertEqual(len({(row["seed"], row["branch"], row["depth"]) for row in rows}), 24)
            depths = {"one-action": (1, 1, 1), "two-actions": (1, 2, 2), "round-one": (2, 1, 0)}
            starts = {row["seed"]: row for row in manifest["starts"]}
            self.assertEqual(len(starts), 4)
            self.assertEqual(manifest["excluded_seeds"], sorted(starts))

            def verified_save(row):
                path = folder / row["file"]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["sha256"])
                return load_game(path, restore_ai_model=False)

            layouts = set()
            for row in rows:
                game = verified_save(row)
                start = starts[row["seed"]]
                replay = verified_save(start)
                self.assertEqual((replay.round_number, replay.turn_number), (1, 1))
                self.assertEqual(row["action_trace"][0], start[row["branch"]])
                layouts.add(
                    tuple(
                        i
                        for i, route in enumerate(replay.selected_map.routes)
                        if route.bonus_marker
                    )
                )
                for index in row["action_trace"]:
                    self.assertIn(index, legal_action_indices(replay))
                    replay.apply_ai_action(index)
                opening = DEFAULT_ACTION_CODEC.decode(row["action_trace"][0])
                self.assertIsInstance(
                    opening, IncomeInteraction if row["branch"] == "income" else PostInteraction
                )
                self.assertEqual((game.map_num, len(game.players)), (2, 4))
                self.assertIs(game.turn_phase, TurnPhase.ACTIONS)
                self.assertFalse(any(player.actions_index for player in game.players))
                self.assertEqual(
                    (
                        game.round_number,
                        game.current_player.order,
                        game.players[0].paid_actions_spent_this_turn,
                    ),
                    depths[row["depth"]],
                )
                self.assertEqual(game.rng.getstate(), replay.rng.getstate())
                self.assertEqual(legal_action_indices(game), legal_action_indices(replay))
                self.assertEqual(game.projected_scores(), replay.projected_scores())
                self.assertEqual(
                    [
                        (post.owner.order if post.owner else None, post.owner_piece_shape)
                        for route in game.selected_map.routes
                        for post in route.posts
                    ],
                    [
                        (post.owner.order if post.owner else None, post.owner_piece_shape)
                        for route in replay.selected_map.routes
                        for post in route.posts
                    ],
                )
            self.assertEqual(len(layouts), 4)
            with self.assertRaisesRegex(SystemExit, "nothing was overwritten"):
                generator.main(args)
            self.assertEqual(manifest_path.read_bytes(), original)

    def test_practice_flag_cannot_write_an_evaluation_suite(self):
        for flag in ("--eval", "--fresh-eval"):
            with (
                self.subTest(flag=flag),
                patch.object(generator, "_write_map2_opening_practice") as write,
            ):
                with self.assertRaisesRegex(SystemExit, "cannot be combined"):
                    generator.main(["--map2-opening-practice", flag])
                write.assert_not_called()
