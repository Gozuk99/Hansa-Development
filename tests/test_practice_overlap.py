"""A renamed or re-saved evaluation position is still held out."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from game.game_info import Game
from game.persistence import load_game, save_game
from training.practice_overlap import _FIXED_SUITE, verified_holdout, verify_practice_disjoint


class PracticeOverlapTests(unittest.TestCase):
    def test_default_eval_fixture_is_rejected_after_resave(self):
        entry = json.loads((_FIXED_SUITE / "manifest.json").read_text(encoding="utf-8"))[0]
        original = load_game(_FIXED_SUITE / entry["save_file"], restore_ai_model=False)
        original.set_interactive_errors(True)
        with tempfile.TemporaryDirectory() as temp:
            path = save_game(original, Path(temp) / "manual-early.hansa")
            copied = load_game(path, restore_ai_model=False)
            with self.assertRaisesRegex(ValueError, "belongs to held-out eval"):
                verify_practice_disjoint([copied])

    def test_private_suite_rejects_shared_origin_but_not_different_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            save_game(Game(2, 4, seed=321), directory / "eval.hansa")
            entries = [{"save_file": "eval.hansa", "map_num": 2, "player_count": 4}]
            (directory / "manifest.json").write_text(json.dumps(entries), encoding="utf-8")
            verify_practice_disjoint([Game(2, 4, seed=322)], [directory])
            with self.assertRaisesRegex(ValueError, "belongs to held-out eval"):
                verify_practice_disjoint([Game(2, 4, seed=321)], [directory])

    def test_missing_requested_suite_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "Cannot verify held-out suite"):
                verify_practice_disjoint([Game(1, 3, seed=222)], [Path(temp)])

    def test_holdout_digest_detects_changed_save_and_private_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            game = Game(2, 4, seed=321)
            save = directory / "eval.hansa"
            save_game(game, save)
            metadata = directory / "eval.json"
            metadata.write_text("{}", encoding="utf-8")
            manifest = [
                {
                    "save_file": save.name,
                    "metadata_file": metadata.name,
                    "map_num": 2,
                    "player_count": 4,
                }
            ]
            (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            origins, original = verified_holdout((directory,), pin_assets=True)
            self.assertIn((2, 4, 321), origins)
            metadata.write_text('{"test": true}', encoding="utf-8")
            self.assertNotEqual(verified_holdout((directory,), pin_assets=True)[1], original)
            metadata.write_text("{}", encoding="utf-8")
            game.set_interactive_errors(True)
            save_game(game, save)
            self.assertNotEqual(verified_holdout((directory,), pin_assets=True)[1], original)

    def test_identical_suite_in_separate_worktree_does_not_change_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            duplicate = Path(temp) / "copied-suite"
            shutil.copytree(_FIXED_SUITE, duplicate)
            original_origins, original = verified_holdout((), pin_assets=True)
            copied_origins, copied = verified_holdout((duplicate,), pin_assets=True)
            self.assertEqual(copied_origins, original_origins)
            self.assertEqual(copied, original)
            entry = json.loads((duplicate / "manifest.json").read_text(encoding="utf-8"))[0]
            metadata = duplicate / entry["metadata_file"]
            with metadata.open("ab") as stream:
                stream.write(b" ")
            changed_origins, changed = verified_holdout((duplicate,), pin_assets=True)
            self.assertEqual(changed_origins, original_origins)
            self.assertNotEqual(changed, original)
            # Still independently check duplicate directories, not merely their manifest.
            (duplicate / entry["save_file"]).write_bytes(b"not a valid save")
            with self.assertRaisesRegex(ValueError, "Cannot verify held-out suite"):
                verified_holdout((duplicate,), pin_assets=True)
