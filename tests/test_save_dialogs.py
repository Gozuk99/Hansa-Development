import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from drawing import save_dialogs
from game.game_config import GameConfiguration
from game.persistence import default_save_directory, load_game, save_game


class SaveDialogTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.project = root / "checkout"
        self.project.mkdir()
        # A linked Git worktree uses a file, not a .git directory.
        (self.project / ".git").touch()
        self.enterContext(
            patch.object(save_dialogs, "__file__", str(self.project / "drawing/save_dialogs.py"))
        )
        self.addCleanup(os.chdir, Path.cwd())
        self.other_folder = root / "other-folder"
        self.other_folder.mkdir()
        os.chdir(self.other_folder)

        home = root / "home"
        home.mkdir()
        self.enterContext(patch.object(Path, "home", return_value=home))
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA": str(home)}))
        self.legacy = default_save_directory()
        self.native = SimpleNamespace(Tk=Mock(), filedialog=Mock())
        self.enterContext(patch.dict(sys.modules, {"tkinter": self.native}))
        self.game = GameConfiguration(map_num=1, seed=124).create_game()

    def test_source_checkout_save_defaults_to_repo_but_honors_selected_path(self):
        outside = self.other_folder / "my-game.hansa"
        picker = self.native.filedialog.asksaveasfilename
        picker.return_value = str(outside)

        self.assertEqual(save_dialogs.choose_save_file(self.game), outside)
        self.assertEqual(picker.call_args.kwargs["initialdir"], self.project / "saves")
        self.assertEqual(picker.call_args.kwargs["defaultextension"], ".hansa")
        self.assertTrue((self.project / "saves").is_dir())
        self.assertFalse((self.other_folder / "saves").exists())
        self.assertFalse(outside.exists())

    def test_save_falls_back_when_not_a_checkout(self):
        (self.project / ".git").unlink()
        picker = self.native.filedialog.asksaveasfilename
        picker.return_value = ""
        self.assertIsNone(save_dialogs.choose_save_file(self.game))
        self.assertEqual(picker.call_args.kwargs["initialdir"], self.legacy)
        self.assertFalse((self.project / "saves").exists())

    def test_save_falls_back_when_checkout_save_folder_cannot_be_created(self):
        (self.project / "saves").write_text("existing file", encoding="utf-8")
        picker = self.native.filedialog.asksaveasfilename
        picker.return_value = ""
        self.assertIsNone(save_dialogs.choose_save_file(self.game))
        self.assertEqual(picker.call_args.kwargs["initialdir"], self.legacy)
        self.assertEqual((self.project / "saves").read_text(encoding="utf-8"), "existing file")

    def test_load_and_htn_export_keep_their_initial_folder_and_old_save(self):
        old_save = save_game(self.game, self.legacy / "old.hansa")
        contents = old_save.read_bytes()
        load_picker = self.native.filedialog.askopenfilename
        load_picker.return_value = str(old_save)
        htn_picker = self.native.filedialog.asksaveasfilename
        htn_picker.return_value = ""

        selected = save_dialogs.choose_load_file()
        self.assertEqual(selected, old_save)
        self.assertEqual(load_picker.call_args.kwargs["initialdir"], self.legacy)
        self.assertEqual(load_game(selected).seed, self.game.seed)
        self.assertIsNone(save_dialogs.choose_htn_file())
        self.assertEqual(htn_picker.call_args.kwargs["initialdir"], self.legacy)
        self.assertEqual(htn_picker.call_args.kwargs["defaultextension"], ".htn")
        self.assertEqual(old_save.read_bytes(), contents)
        self.assertFalse((self.project / "saves").exists())
