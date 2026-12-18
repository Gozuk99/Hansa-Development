"""Run GUI failure paths in a real child, leaving the menu SDL state alone."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class GameAnalysisLoadErrorTests(unittest.TestCase):
    def test_oversized_archive_displays_error_and_does_not_read_a_partial_sample(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = [root / f"{index}.htn" for index in range(31)]
            for path in inputs:
                path.write_text("not read during selection", encoding="utf-8")
            driver = """
from pathlib import Path
import sys
from unittest.mock import patch
import pygame
from drawing import game_analysis

real_error_view = game_analysis.show_archive_error

def dismiss_after_show(message):
    with patch.object(pygame.event, 'wait', return_value=pygame.event.Event(pygame.QUIT)):
        real_error_view(message)
with (
    patch.object(game_analysis, 'show_archive_error', side_effect=dismiss_after_show) as shown,
    patch.object(Path, 'open', side_effect=AssertionError('oversized archive opened a game')),
):
    game_analysis.main([sys.argv[1]])
    shown.assert_called_once_with('Choose a smaller folder with at most 30 HTN files.')
"""
            result = subprocess.run(
                [sys.executable, "-c", driver, directory],
                env={**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"},
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(len(list(root.glob("*.htn"))), 31)
