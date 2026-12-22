"""Checks for the opt-in read-only desktop entry point."""

import contextlib
import io
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pygame

import hansa_game
from drawing.saved_board import redraw_window
from game.game_config import GameConfiguration, PlayerControl
from game.game_info import Game
from game.persistence import SaveGameError, _serialize_snapshot, load_game, save_game


def _check_read_only(path):
    original = path.read_bytes()
    reference = load_game(path, restore_ai_model=False)
    controller_state = reference._saved_controller_rng_state
    observed = []

    def render(canvas, loaded):
        assert loaded.active_player == reference.active_player
        assert loaded.turn_phase == reference.turn_phase
        assert loaded.ai_action_mask() == reference.ai_action_mask()
        assert loaded._saved_controller_rng_state == controller_state
        assert loaded.rng.getstate() == reference.rng.getstate()
        assert loaded.ai_model is None
        observed.append((loaded, _serialize_snapshot(loaded, controller_state)))
        return redraw_window(canvas, loaded)

    events = [
        pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(100, 100)),
        pygame.event.Event(pygame.VIDEORESIZE, size=(900, 600)),
        pygame.event.Event(pygame.QUIT),
    ]
    with (
        patch.object(GameConfiguration, "_load_ai_model") as load_model,
        patch("drawing.game_window.GameWindow") as play_window,
        patch.object(Game, "apply_action", side_effect=AssertionError("Applied an action")),
        patch.object(Game, "apply_ai_action", side_effect=AssertionError("Applied an AI action")),
        patch("drawing.saved_board.redraw_window", side_effect=render),
        patch("pygame.event.wait", side_effect=events),
    ):
        assert hansa_game.main(["--inspect-save", str(path)]) == 0
    load_model.assert_not_called()
    play_window.assert_not_called()
    ((loaded, snapshot),) = observed
    assert snapshot == _serialize_snapshot(loaded, controller_state)
    assert path.read_bytes() == original


class SavedBoardTests(unittest.TestCase):
    def test_finished_britannia_inspector_labels_only_historical_scoring(self):
        from drawing.saved_board import show_saved_board

        if not pygame.font.get_init():
            pygame.font.init()
            self.addCleanup(pygame.font.quit)
        for version in (0, 1):
            with self.subTest(version=version):
                game = GameConfiguration(map_num=3, seed=124).create_game()
                game.game_end = True
                game.britannia_rules_version = version
                font = pygame.font.Font(None, 28)
                with (
                    patch("drawing.saved_board.ScaledDisplay") as make_display,
                    patch("drawing.saved_board.redraw_window"),
                    patch("drawing.saved_board.pygame.font.Font") as make_font,
                    patch(
                        "drawing.saved_board.pygame.event.wait",
                        return_value=pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE),
                    ),
                ):
                    show_saved_board(game)
                make_display.assert_called_once_with(
                    (2900, 1836), "Hansa Teutonica | Saved board (read only)"
                )
                (text, *_), _ = make_font.return_value.render.call_args
                expected = (
                    f"READ ONLY | Turn {game.turn_number} | "
                    f"Seat {game.active_player + 1} | game over"
                )
                if version == 0:
                    expected += " | Historical scores (old Britannia scoring)"
                self.assertEqual(text, expected)
                self.assertLess(14 + font.size(text)[0], 2900)

    def test_inspector_reports_excessive_json_nesting_without_opening_board(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "too-deep.hansa"
            path.write_text("[]", encoding="utf-8")
            original = path.read_bytes()
            with (
                patch("game.persistence.json.loads", side_effect=RecursionError("too deep")),
                patch("pygame.init"),
                patch("pygame.quit") as quit_game,
                patch("drawing.saved_board.show_saved_board") as show,
                contextlib.redirect_stderr(io.StringIO()) as stderr,
            ):
                with self.assertRaisesRegex(SaveGameError, "Could not read saved game"):
                    load_game(path, restore_ai_model=False)
                with self.assertRaises(SystemExit) as exit_result:
                    hansa_game.main(["--inspect-save", str(path)])
            self.assertEqual(exit_result.exception.code, 1)
            self.assertIn("Could not inspect save: Could not read saved game:", stderr.getvalue())
            show.assert_not_called()
            quit_game.assert_called_once()
            self.assertEqual(path.read_bytes(), original)

    def test_inspect_save_renders_exact_ai_board_without_running_it(self):
        config = GameConfiguration(
            map_num=1,
            player_count=3,
            player_controls=(PlayerControl.EASY, PlayerControl.HUMAN, PlayerControl.HUMAN),
            seed=8,
        )
        with patch.object(GameConfiguration, "_load_ai_model", return_value=None):
            game = config.create_game()
        game.players[0].score = 19
        controller_state = Random(24).getstate()
        with TemporaryDirectory() as directory:
            path = save_game(
                game, Path(directory) / "position.hansa", controller_rng_state=controller_state
            )
            # The launcher shuts down pygame. Keep that out of the shared test process.
            result = subprocess.run(
                [sys.executable, "-B", "-m", "tests.test_saved_board", str(path)],
                cwd=Path(__file__).resolve().parents[1],
                env={**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"},
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    _check_read_only(Path(sys.argv[1]))
