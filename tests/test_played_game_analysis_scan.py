from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from game.game_runner import run_game
from notation.export_base import export_base_game
from notation.game_archive import ArchiveScanCancelled, GameFilter, read_game_archive


class PlayedGameAnalysisScanTests(unittest.TestCase):
    def test_only_explicit_canonical_branches_populate_all_maps(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "played_games"
            base = root / "map1" / "3p"
            east = root / "map2" / "3p"
            stray = root / "arbitrary" / "3p"
            for folder in (base, east, stray):
                folder.mkdir(parents=True)
            (base / "base.htn").write_text(
                export_base_game(run_game(1, 3, 124).replay_record()), encoding="utf-8"
            )
            (east / "east.htn").write_text(
                export_base_game(run_game(2, 3, 185).replay_record()), encoding="utf-8"
            )
            (stray / "ignored.htn").write_text("not opened", encoding="utf-8")
            (base / "base.json").write_text("not opened", encoding="utf-8")
            (root / "flat.htn").write_text("not a nested game", encoding="utf-8")
            self.assertEqual(read_game_archive(root).excluded, 1)
            with patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened:
                archive = read_game_archive(root, played_archive=True)
            self.assertEqual(
                {call.args[0].name for call in opened.call_args_list}, {"base.htn", "east.htn"}
            )
            self.assertEqual(archive.route_displacements(GameFilter()).matching_games, 2)
            self.assertEqual(archive.route_displacements(GameFilter(map_num=2)).total_events, 11)

    def test_tree_uses_one_budget_and_cancels_between_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "played_games"
            base = root / "map1" / "3p"
            east = root / "map2" / "3p"
            for folder in (base, east):
                folder.mkdir(parents=True)
            for index in range(31):
                folder = base if index < 20 else east
                (folder / f"{index:02d}.htn").write_text("not a replay", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at most 30"):
                read_game_archive(root, played_archive=True)
            with (
                patch("notation.game_archive.MAX_ENTRIES", 33),
                self.assertRaisesRegex(ValueError, "at most 33 entries"),
            ):
                read_game_archive(root, played_archive=True, extended=True)
            progress = []
            with (
                patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened,
                self.assertRaises(ArchiveScanCancelled),
            ):
                read_game_archive(
                    root,
                    played_archive=True,
                    extended=True,
                    progress=lambda *pair: progress.append(pair),
                    cancelled=lambda: progress[-1:] == [(1, 31)],
                )
            self.assertEqual(progress, [(0, 31), (1, 31)])
            self.assertEqual([call.args[0].name for call in opened.call_args_list], ["00.htn"])
            self.assertEqual(
                read_game_archive(root, played_archive=True, extended=True).excluded, 31
            )

    def test_tree_skips_linked_directories_and_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "played_games"
            base = root / "map1" / "3p"
            target = Path(directory) / "outside"
            base.mkdir(parents=True)
            (target / "3p").mkdir(parents=True)
            other = target / "3p" / "ignored.htn"
            other.write_text("outside", encoding="utf-8")
            try:
                (root / "map2").symlink_to(target, target_is_directory=True)
                (root / "map1" / "4p").symlink_to(target / "3p", target_is_directory=True)
                (base / "linked.htn").symlink_to(other)
            except OSError as error:
                self.skipTest(f"Cannot create directory symlinks: {error}")
            with patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened:
                archive = read_game_archive(root, played_archive=True)
            opened.assert_not_called()
            self.assertEqual((len(archive.games), archive.excluded), (0, 1))
