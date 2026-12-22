import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from game.game_runner import ReplayRecord, run_game
from notation.game_archive import ArchiveScanCancelled, GameFilter, read_game_archive
from notation.export_base import export_base_game
from notation.played_archive import save_played_game
from tests.htn_fixtures import base_seed_124_htn, base_seed_124_record, east_seed_185_htn
from tests.test_htn_permanent_markers import play_fixture


class PlayedGameAnalysisScanTests(unittest.TestCase):
    def test_recorded_controller_prefers_canonical_and_keeps_conflicts_unknown(self):
        trace = base_seed_124_record()
        text = base_seed_124_htn()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "played_games"
            leaf = archive / "map1" / "3p"
            leaf.mkdir(parents=True)
            (leaf / "000.htn").write_text(text, encoding="utf-8")

            def check(group, seats, duplicates):
                before = {path: path.read_bytes() for path in leaf.iterdir()}
                scanned = read_game_archive(archive, played_archive=True)
                self.assertEqual(
                    (len(scanned.games), scanned.duplicates, scanned.excluded), (1, duplicates, 0)
                )
                game = scanned.games[0]
                self.assertEqual((game.recorded_controller, game.human_seats), (group, seats))
                for choice in (None, "human-only", "mixed", "unknown"):
                    self.assertEqual(
                        GameFilter(recorded_controller=choice).matches(game),
                        choice in (None, group),
                    )
                self.assertEqual({path: path.read_bytes() for path in leaf.iterdir()}, before)

            def canonical(body, seats):
                return save_played_game(
                    body,
                    map_num=1,
                    player_count=3,
                    setup_seed=124,
                    human_seats=seats,
                    action_trace=trace.action_trace,
                    root=root,
                )

            check("unknown", None, 0)
            mixed = canonical(text, (2,))
            check("mixed", (2,), 1)
            human = canonical(text + "\n", (1, 2, 3))
            self.assertNotEqual(mixed, human)
            check("unknown", None, 2)
            matching_mixed = canonical(text + "\n\n", (2,))
            check("unknown", None, 3)
            for duplicate in (mixed, matching_mixed):
                duplicate.unlink()
                duplicate.with_suffix(".json").unlink()
            check("human-only", (1, 2, 3), 1)

    def test_only_explicit_canonical_branches_populate_all_maps(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "played_games"
            base = root / "map1" / "3p"
            east = root / "map2" / "3p"
            stray = root / "arbitrary" / "3p"
            for folder in (base, east, stray):
                folder.mkdir(parents=True)
            (base / "base.htn").write_text(base_seed_124_htn(), encoding="utf-8")
            (east / "east.htn").write_text(east_seed_185_htn(), encoding="utf-8")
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

    def test_local_britannia_uses_verified_historical_rules_not_current_defaults(self):
        cases = (
            ("MoveAny2", 125, 2, (48, 33, 37), (46, 33, 38)),
            ("MoveAny2", 142, 1, (39, 33, 24), (40, 31, 24)),
            ("Place2ScotlandOrWales", 135, 1, (30, 44, 45), (27, 45, 45)),
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            files = []
            historical = []
            for kind, seed, moves, old_scores, current_scores in cases:
                record, game, _ = play_fixture(kind, seed, move_count=moves)
                text = export_base_game(record)
                path = save_played_game(
                    text,
                    map_num=3,
                    player_count=3,
                    setup_seed=seed,
                    human_seats=(1,),
                    action_trace=record.action_trace,
                    root=root,
                )
                files.append(path)
                historical.append((old_scores, tuple(p.order for p in game.end_the_game())))
                # An ordinary external portable HTN has no exact provenance.
                external = root / "portable"
                external.mkdir(exist_ok=True)
                portable = external / path.name
                portable.write_text(text, encoding="utf-8")
                self.assertEqual(read_game_archive(external).games[0].final_scores, current_scores)
                portable.unlink()

            original = {
                file: file.read_bytes()
                for path in files
                for file in (path, path.with_suffix(".json"))
            }
            archive = read_game_archive(root / "played_games", played_archive=True)
            self.assertEqual(archive.excluded, 0)
            self.assertCountEqual(
                [(game.final_scores, game.winner_seats) for game in archive.games], historical
            )
            self.assertEqual({file: file.read_bytes() for file in original}, original)
            self.assertEqual(read_game_archive(files[0].parent), archive)

            # An identified local game has no portable fallback if provenance is absent or invalid.
            files[0].with_suffix(".json").unlink()
            sidecar = files[1].with_suffix(".json")
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            payload["britannia_rules_version"] = 1
            sidecar.write_text(json.dumps(payload), encoding="utf-8")
            archive = read_game_archive(root / "played_games", played_archive=True)
            self.assertEqual(archive.excluded, 2)
            self.assertEqual([game.final_scores for game in archive.games], [cases[2][3]])
            self.assertEqual(read_game_archive(files[0].parent), archive)
            self.assertTrue(all(path.read_bytes() == original[path] for path in files))

    def test_canonical_modes_take_priority_over_a_portable_duplicate(self):
        record = run_game(
            3, 3, 131, explicit_bonus_end_turn=False, britannia_rules_version=0
        ).replay_record()
        text = export_base_game(record)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old_path = save_played_game(
                text,
                map_num=3,
                player_count=3,
                setup_seed=record.seed,
                human_seats=(1,),
                action_trace=record.action_trace,
                root=root,
            )
            # The same actual indexed trace must also be legal in the corrected mode.
            current = ReplayRecord(
                3, 3, record.seed, record.action_trace, britannia_rules_version=1
            )
            self.assertEqual(export_base_game(current), text)
            save_played_game(
                text,
                map_num=3,
                player_count=3,
                setup_seed=record.seed,
                human_seats=(1,),
                action_trace=record.action_trace,
                britannia_rules_version=1,
                root=root,
            )
            # Arbitrary portable copies can sort before or after canonical IDs.
            for name in ("000-copy.htn", "zzz-copy.htn"):
                (old_path.parent / name).write_text(text, encoding="utf-8")
            for archive in (
                read_game_archive(root / "played_games", played_archive=True),
                read_game_archive(old_path.parent),
            ):
                self.assertEqual((len(archive.games), archive.duplicates), (2, 2))
                self.assertCountEqual(
                    [entry.final_scores for entry in archive.games],
                    [(19, 9, 14), (12, 9, 14)],
                )

    def test_single_recording_reads_only_the_selected_canonical_pair(self):
        root = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games"
        expected = read_game_archive(root, played_archive=True)
        source = next((root / "map2" / "3p").glob("*.htn"))
        progress = []
        with (
            patch.object(Path, "iterdir", side_effect=AssertionError("Unexpected directory scan")),
            patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened,
        ):
            selected = read_game_archive(
                source,
                single_recording=True,
                progress=lambda attempted, total: progress.append((attempted, total)),
            )
        self.assertEqual(selected, expected)
        self.assertEqual(
            [call.args[0] for call in opened.call_args_list], [source, source.with_suffix(".json")]
        )
        self.assertEqual(progress, [(0, 1), (1, 1)])

    def test_single_recording_validates_path_and_cancels_before_reading(self):
        root = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games"
        source = next((root / "map2" / "3p").glob("*.htn"))
        with patch.object(Path, "open", side_effect=AssertionError("Unexpected file read")):
            for invalid in (root, source.with_suffix(".json")):
                with self.subTest(path=invalid):
                    with self.assertRaisesRegex(ValueError, "unlinked .htn"):
                        read_game_archive(invalid, single_recording=True)
            with patch("notation.game_archive._unlinked_path", return_value=False):
                with self.assertRaisesRegex(ValueError, "unlinked .htn"):
                    read_game_archive(source, single_recording=True)
            with self.assertRaises(ArchiveScanCancelled):
                read_game_archive(source, single_recording=True, cancelled=lambda: True)

    def test_single_recording_preserves_provenance_boundary(self):
        root = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games"
        original = next((root / "map2" / "3p").glob("*.htn"))
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            canonical = folder / "played_games" / "map2" / "3p" / original.name
            canonical.parent.mkdir(parents=True)
            canonical.write_bytes(original.read_bytes())
            portable = folder / "portable.htn"
            portable.write_bytes(original.read_bytes())
            with patch.object(
                Path, "iterdir", side_effect=AssertionError("Unexpected directory scan")
            ):
                rejected = read_game_archive(canonical, single_recording=True)
                self.assertEqual((rejected.games, rejected.excluded), ((), 1))
                standalone = read_game_archive(portable, single_recording=True)
            self.assertEqual(len(standalone.games), 1)
            self.assertIsNone(standalone.games[0].human_seats)

    def test_single_recording_rejects_a_symlinked_ancestor(self):
        root = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games"
        leaf = root / "map2" / "3p"
        original = next(leaf.glob("*.htn"))
        with TemporaryDirectory() as directory:
            alias = Path(directory) / "alias"
            try:
                alias.symlink_to(leaf, target_is_directory=True)
            except (NotImplementedError, OSError):
                self.skipTest("Directory symlinks unavailable")
            with (
                patch.object(Path, "open", side_effect=AssertionError("Unexpected file read")),
                self.assertRaisesRegex(ValueError, "unlinked .htn"),
            ):
                read_game_archive(alias / original.name, single_recording=True)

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
