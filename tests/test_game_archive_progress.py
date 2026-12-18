from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from notation.export_base import export_base_game
from notation.game_archive import (
    ArchiveScanCancelled,
    GameFilter,
    MAX_EXTENDED_FILES,
    MAX_FILES,
    read_game_archive,
)
from tests.test_htn import HEADER
from tests.test_htn_export_base import play_supported_match


class ArchiveScanTests(unittest.TestCase):
    def test_extended_scan_is_opt_in_and_bounded(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for index in range(MAX_FILES + 1):
                (folder / f"{index:03d}.htn").write_text(HEADER, encoding="utf-8")

            with (
                patch("notation.game_archive.parse") as parse,
                self.assertRaisesRegex(ValueError, f"at most {MAX_FILES} HTN files"),
            ):
                read_game_archive(folder)
            parse.assert_not_called()

            progress = []
            archive = read_game_archive(
                folder, extended=True, progress=lambda *p: progress.append(p)
            )
            self.assertEqual((archive.unfinished, archive.duplicates), (1, MAX_FILES))
            self.assertEqual(progress, [(i, MAX_FILES + 1) for i in range(MAX_FILES + 2)])

            for index in range(MAX_FILES + 1, MAX_EXTENDED_FILES + 1):
                (folder / f"{index:03d}.htn").write_text(HEADER, encoding="utf-8")
            with (
                patch("notation.game_archive.parse") as parse,
                self.assertRaisesRegex(ValueError, f"at most {MAX_EXTENDED_FILES} HTN files"),
            ):
                read_game_archive(folder, extended=True)
            parse.assert_not_called()

    def test_cancel_does_not_return_first_verified_game_or_read_next_file(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            trace, _ = play_supported_match()
            (folder / "a.htn").write_text(export_base_game(trace), encoding="utf-8")
            (folder / "b.htn").write_text(HEADER, encoding="utf-8")
            progress = []

            with (
                patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened,
                self.assertRaises(ArchiveScanCancelled),
            ):
                read_game_archive(
                    folder,
                    extended=True,
                    progress=lambda *p: progress.append(p),
                    cancelled=lambda: bool(progress and progress[-1][0] == 1),
                )
            self.assertEqual(progress, [(0, 2), (1, 2)])
            self.assertEqual(
                [
                    call.args[0].name
                    for call in opened.call_args_list
                    if call.args[0].suffix == ".htn"
                ],
                ["a.htn"],
            )
            # A fresh successful scan gives one reusable snapshot for all metrics.
            archive = read_game_archive(folder, extended=True)
            with patch("notation.game_archive.parse") as parse:
                self.assertEqual(archive.route_displacements(GameFilter()).matching_games, 1)
            parse.assert_not_called()

    def test_cancel_at_final_progress_does_not_publish(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "excluded.htn").write_text("invalid", encoding="utf-8")
            progress = []
            with self.assertRaises(ArchiveScanCancelled):
                read_game_archive(
                    folder,
                    progress=lambda *p: progress.append(p),
                    cancelled=lambda: bool(progress and progress[-1] == (1, 1)),
                )
            self.assertEqual(progress, [(0, 1), (1, 1)])
