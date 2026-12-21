"""Desktop exact saves keep optional HTN provenance without requiring it for play."""

import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pygame

from drawing.game_window import GameWindow
from drawing.new_game_menu import NewGameMenu
from game.game_config import GameConfiguration
from game.game_runner import create_headless_game
from game.persistence import load_game, save_game
from notation.desktop_recording import capture_recording
from notation.export_base import _public_outcome
from notation.played_archive import save_played_game
from tests.test_htn_export_base import play_supported_match
from tests.test_htn_favour_export import play_ef_fixture

from tests.htn_fixtures import rules_of, set_fixture_rules


class DesktopHTNResumeTests(unittest.TestCase):
    def setUp(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)

    def window(self, game, **kwargs):
        window = GameWindow(game, **kwargs)
        self.addCleanup(window.live_rollouts.close)
        return window

    def load_through_menu(self, path):
        menu = NewGameMenu()
        with patch("drawing.new_game_menu.choose_load_file", return_value=path):
            menu._load_saved_game()
        self.assertIsNotNone(menu.result, menu.error)
        return self.window(menu.result)

    def test_repeated_save_resume_preserves_completed_htn_and_learning_archive(self):
        record, _ = play_supported_match(2)
        original = self.window(
            set_fixture_rules(
                GameConfiguration(map_num=2, seed=124).create_game(), rules_of(record)
            ),
            record_htn=True,
        )
        resumed = original
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index, action in enumerate(record.action_trace, 1):
                original._apply_action(action)
                if resumed is not original:
                    resumed._apply_action(action)
                if index in (32, 124):
                    snapshot = root / f"turn-{index}.hansa"
                    before = resumed.game.rng.getstate(), resumed.rng.getstate()
                    with patch("drawing.game_window.choose_save_file", return_value=snapshot):
                        resumed.save_current_game()
                    resumed = self.load_through_menu(snapshot)
                    self.assertEqual((resumed.game.rng.getstate(), resumed.rng.getstate()), before)
                    self.assertEqual(tuple(resumed._htn_actions), record.action_trace[:index])
            self.assertEqual(_public_outcome(resumed.game), _public_outcome(original.game))
            self.assertEqual(tuple(resumed._htn_actions), record.action_trace)
            for name, window in (("original", original), ("resumed", resumed)):
                path = root / f"{name}.htn"
                with patch("drawing.game_window.choose_htn_file", return_value=path):
                    window.export_completed_htn()
                self.assertTrue(path.is_file(), window.htn_status)
            self.assertEqual(
                (root / "original.htn").read_bytes(), (root / "resumed.htn").read_bytes()
            )
            with patch(
                "notation.played_archive.save_played_game",
                side_effect=partial(save_played_game, root=root),
            ):
                original.save_completed_for_learning()
                resumed.save_completed_for_learning()
            (provenance,) = root.rglob("*.json")
            self.assertEqual(
                json.loads(provenance.read_text())["action_trace"], list(record.action_trace)
            )

    def test_custom_favour_display_is_restored_after_a_purchase(self):
        trace, _ = play_ef_fixture(185, purchase=True)
        default = create_headless_game(1, 3, 185, use_emperors_favour=True)
        start = tuple(reversed(default.tile_pool))
        game = GameConfiguration(
            seed=185, use_emperors_favour=True, emperor_tile_mode="manual", emperor_tiles=start
        ).create_game()
        set_fixture_rules(game, rules_of(trace))
        window = self.window(game, record_htn=True)
        midpoint = None
        for index, action in enumerate(trace.action_trace, 1):
            window._apply_action(action)
            if tuple(game.tile_pool) != start:
                midpoint = index
                break
        self.assertIsNotNone(midpoint)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("drawing.game_window.choose_save_file", return_value=root / "favour.hansa"):
                window.save_current_game()
            loaded = self.load_through_menu(root / "favour.hansa")
            self.assertEqual(loaded._htn_favours, start)
            for action in trace.action_trace[midpoint:]:
                loaded._apply_action(action)
            with patch("drawing.game_window.choose_htn_file", return_value=root / "favour.htn"):
                loaded.export_completed_htn()
            self.assertIn('[Favours "CS DA IT"]', (root / "favour.htn").read_text(encoding="utf-8"))

    def test_headless_load_does_not_attach_desktop_history(self):
        game = GameConfiguration(map_num=2, seed=124).create_game()
        history = capture_recording(game, [], None)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "save.hansa"
            save_game(game, path, desktop_htn=history)
            loaded = load_game(path, restore_ai_model=False)
            self.assertFalse(hasattr(loaded, "_saved_desktop_htn"))
            self.assertEqual(self.load_through_menu(path)._htn_actions, [])

    def test_old_and_invalid_logs_do_not_prevent_playable_load(self):
        record, _ = play_supported_match(2)
        original = self.window(
            set_fixture_rules(
                GameConfiguration(map_num=2, seed=124).create_game(), rules_of(record)
            ),
            record_htn=True,
        )
        trace = record.action_trace
        for index in trace[:40]:
            original._apply_action(index)
        history = capture_recording(original.game, trace[:40], None)
        with TemporaryDirectory() as directory:
            for number, optional in enumerate(
                (
                    None,
                    {"version": 900},
                    history | {"action_trace": trace[:39]},
                    history | {"action_trace": (True, *trace[1:40])},
                )
            ):
                with self.subTest(optional=number):
                    path = Path(directory) / f"save-{number}.hansa"
                    save_game(original.game, path, desktop_htn=optional)
                    loaded = self.load_through_menu(path)
                    self.assertIsNone(loaded._htn_actions)
                    for action in trace[40:]:
                        loaded._apply_action(action)
                    self.assertTrue(loaded.game.game_end)
                    with (
                        patch("drawing.game_window.choose_htn_file") as picker,
                        patch("notation.played_archive.save_played_game") as archive,
                    ):
                        loaded.export_completed_htn()
                        self.assertEqual(loaded.htn_status, "No verified move history to export")
                        loaded.save_completed_for_learning()
                    picker.assert_not_called()
                    archive.assert_not_called()
