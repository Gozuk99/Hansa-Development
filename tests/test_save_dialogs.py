import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pygame

from drawing import save_dialogs
from drawing.game_window import GameWindow
from drawing.win_odds import WIN_ODDS_WIDTH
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

    def test_save_button_defaults_to_repo_but_writes_the_selected_path(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        pygame.font.init()
        outside = self.other_folder / "my-game.hansa"
        picker = self.native.filedialog.asksaveasfilename

        def choose_file(**options):
            self.assertEqual(options["initialdir"], self.project / "saves")
            self.assertEqual(options["defaultextension"], ".hansa")
            self.assertFalse(outside.exists())
            return str(outside)

        picker.side_effect = choose_file
        window = GameWindow(self.game, fresh_game=True)
        window.clock = Mock()
        window.display.resize(window.display.logical_size)
        window.draw_turn_panel(window.legal_actions())
        x, y = window.save_rect.center
        pygame.event.clear()
        pygame.event.post(
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(x + WIN_ODDS_WIDTH, y))
        )

        pygame.event.post(pygame.event.Event(pygame.QUIT))

        with patch("drawing.game_window.save_game", wraps=save_game) as save:
            window.run()

        picker.assert_called_once()
        rng_state = window.rng.getstate()
        save.assert_called_once_with(self.game, outside, controller_rng_state=rng_state)
        self.assertEqual(window.save_status, "Saved: my-game.hansa")
        restored = load_game(outside, restore_ai_model=False)
        self.assertEqual(restored.seed, self.game.seed)
        self.assertEqual(restored._saved_controller_rng_state, rng_state)
        self.assertEqual(list((self.project / "saves").iterdir()), [])
        self.assertFalse((self.other_folder / "saves").exists())

    def test_save_dialog_drops_queued_moves_but_accepts_a_new_click(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        pygame.font.init()
        for confirm in (False, True):
            with self.subTest(confirm=confirm):
                game = GameConfiguration(map_num=1, seed=124).create_game()
                picker = self.native.filedialog.asksaveasfilename
                picker.reset_mock()
                target = self.other_folder / "confirmed.hansa"
                picker.return_value = str(target) if confirm else ""
                window = GameWindow(game, record_htn=True, fresh_game=True)
                window.display.resize(window.display.logical_size)
                legal = window.legal_actions()
                window.draw_turn_panel(legal)
                queued_click = (948, 632)
                new_click = (1390, 980)
                self.assertEqual(window.action_for_click(queued_click, 3, legal), 182)
                self.assertEqual(window.action_for_click(new_click, 1, legal), 88)

                def click(point, button):
                    x, y = point
                    pygame.event.post(
                        pygame.event.Event(
                            pygame.MOUSEBUTTONUP, button=button, pos=(x + WIN_ODDS_WIDTH, y)
                        )
                    )

                def next_frame(_):
                    click(new_click, 1)
                    pygame.event.post(pygame.event.Event(pygame.QUIT))

                pygame.event.clear()
                click(window.save_rect.center, 1)
                click(queued_click, 3)
                window.clock = Mock()
                window.clock.tick.side_effect = next_frame
                window.run()

                picker.assert_called_once()
                self.assertEqual(window._htn_actions, [88])
                self.assertEqual(target.exists(), confirm)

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
