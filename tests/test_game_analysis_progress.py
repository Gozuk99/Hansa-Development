"""Exercise real SDL loading controls without sharing the parent display."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class GameAnalysisProgressTests(unittest.TestCase):
    def test_cancel_at_first_or_last_file_does_not_display_partial_data(self):
        driver = """
from pathlib import Path
import sys
from threading import Event
from time import sleep
from unittest.mock import patch
import pygame
from drawing import game_analysis as ui
from notation import game_archive

root = Path(sys.argv[1])
for total in (1, 2):
    pygame.init()
    done = Event()
    attempted = []
    real_wait = pygame.event.wait
    real_open = Path.open
    def open_input(path, *args, **kwargs):
        if path.suffix == '.htn':
            attempted.append(path.name)
        return real_open(path, *args, **kwargs)
    def read(folder, **kwargs):
        progress = kwargs['progress']
        def observe(index, size):
            progress(index, size)
            if index == 1:
                done.set()
                # Keep the worker at its real cancellation boundary until SDL handles Escape.
                while not kwargs['cancelled']():
                    sleep(0.001)
        return game_archive.read_game_archive(folder, **(kwargs | {'progress': observe}))
    def wait(timeout=0):
        if done.wait(2):
            return pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)
        return real_wait(timeout)
    folder = root / str(total)
    folder.mkdir()
    for number in range(total):
        (folder / f'{number}.htn').write_text('unsupported fixture')
    with (
        patch.object(ui, 'read_game_archive', side_effect=read),
        patch.object(Path, 'open', open_input),
        patch.object(pygame.event, 'wait', side_effect=wait),
        patch.object(ui, 'play_view') as view,
    ):
        ui.main([str(folder)])
        view.assert_not_called()
    assert attempted == ['0.htn'], attempted
"""
        self.run_child(driver)

    def test_queued_cancel_wins_over_completed_worker_result(self):
        driver = """
from pathlib import Path
import sys
from threading import Event
from unittest.mock import patch
import pygame
from drawing import game_analysis as ui
from notation.game_archive import GameArchive

completed = Event()
real_wait = pygame.event.wait
def finished(*args, **kwargs):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    completed.set()
    return GameArchive((), 0, 0, 0)
def wait(timeout=0):
    assert completed.wait(3)
    return real_wait(timeout)
with (
    patch.object(ui, 'read_game_archive', side_effect=finished),
    patch.object(pygame.event, 'wait', side_effect=wait),
    patch.object(ui, 'play_view') as view,
):
    ui.main([sys.argv[1]])
    view.assert_not_called()
"""
        self.run_child(driver)

    def test_explicit_extended_selection_reads_all_31_instead_of_sampling(self):
        driver = """
from pathlib import Path
import sys
from unittest.mock import patch
import pygame
from drawing import game_analysis as ui

root = Path(sys.argv[1])
def pick(**kwargs):
    # Choose explicitly through the real SDL scan-size dialog.
    current_display = ui.ScaledDisplay
    def dialog(*args, **kwargs):
        display = current_display(*args, **kwargs)
        rect = display.presentation_rect()
        width, height = display.logical_size
        position = (rect.x + 330*rect.width//width, rect.y + 110*rect.height//height)
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=position))
        return display
    with patch.object(ui, 'ScaledDisplay', side_effect=dialog):
        return choose(**kwargs)
choose = ui.choose_scan_size
for is_archive in (False, True):
    folder = root / ('played_games' if is_archive else 'flat')
    source = folder / 'map1' / '3p' if is_archive else folder
    source.mkdir(parents=True)
    for number in range(31):
        (source / f'{number}.htn').write_text('unsupported fixture')
    with patch.object(ui, 'choose_scan_size', side_effect=pick) as select, patch.object(ui, 'play_view') as view:
        ui.main(['--choose-scan', str(folder)])
        select.assert_called_once_with(played_archive=is_archive)
        view.assert_called_once()
        assert view.call_args.args[0].excluded == 31
"""
        self.run_child(driver)

    def run_child(self, driver):
        with TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", driver, str(Path(directory))],
                env={**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"},
                capture_output=True,
                text=True,
                timeout=25,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
