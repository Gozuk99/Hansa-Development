"""Known local replay modes remain SHA-bound without changing old archive IDs."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from game.game_runner import create_headless_game, run_game
from game.action_schema import LEGACY_ACTION_SCHEMA_VERSION, LEGACY_ACTION_SCHEMA_FINGERPRINT
from notation.desktop_recording import capture_recording, restore_recording
from notation.export_base import export_base_game
from notation.game_archive import read_game_archive
from notation.htn import parse
from notation.played_archive import read_played_archive, save_played_game
from notation.replay import replay


class GreenCityTributeArchiveTests(TestCase):
    def test_legacy_archive_identity_and_current_mode_are_independent(self):
        result = run_game(
            2, 3, 185, explicit_bonus_end_turn=False, green_city_tribute_rules_version=0
        )
        old_record = result.replay_record()
        text = export_base_game(old_record)
        digest = sha256(text.encode()).hexdigest()
        identity = sha256(
            json.dumps(
                [digest, old_record.seed, old_record.action_trace], separators=(",", ":")
            ).encode()
        ).hexdigest()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            options = dict(
                map_num=2,
                player_count=3,
                setup_seed=old_record.seed,
                action_trace=old_record.action_trace,
                human_seats=(1, 2, 3),
                root=root,
            )
            historical = save_played_game(text, **options)
            self.assertEqual(historical.stem, identity)
            # Simulate an existing genuine v2 sidecar; re-saving the same
            # history after the compatible slot activation retains its bytes.
            sidecar = historical.with_suffix(".json")
            legacy = json.loads(sidecar.read_bytes())
            legacy.update(
                action_schema_version=LEGACY_ACTION_SCHEMA_VERSION,
                action_schema_fingerprint=LEGACY_ACTION_SCHEMA_FINGERPRINT,
            )
            sidecar.write_text(json.dumps(legacy, indent=2) + "\n", encoding="utf-8")
            original = (historical.read_bytes(), historical.with_suffix(".json").read_bytes())
            self.assertNotIn("green_city_tribute_rules_version", json.loads(original[1]))
            self.assertEqual(
                save_played_game(text, **options, green_city_tribute_rules_version=0), historical
            )
            current = save_played_game(text, **options, green_city_tribute_rules_version=1)
            self.assertNotEqual(current, historical)
            for path, version in ((historical, 0), (current, 1)):
                _, archived, _, record, _, tiles = read_played_archive(path, root)
                self.assertEqual(record.green_city_tribute_rules_version, version)
                self.assertEqual(record.replay().green_city_tribute_rules_version, version)
                self.assertEqual(export_base_game(record, initial_favours=tiles), archived)
            self.assertEqual(replay(parse(text)).game.green_city_tribute_rules_version, 1)
            self.assertEqual(
                replay(
                    parse(text), green_city_tribute_rules_version=0
                ).game.green_city_tribute_rules_version,
                0,
            )
            archive = read_game_archive(root / "played_games", played_archive=True)
            self.assertEqual(archive.excluded, 0)
            self.assertEqual(len(archive.games), 2)
            self.assertTrue(all(game.final_scores == result.final_scores for game in archive.games))
            self.assertEqual(
                (historical.read_bytes(), historical.with_suffix(".json").read_bytes()), original
            )
            # Altering provenance must never reinterpret an old archive under current rules.
            sidecar = historical.with_suffix(".json")
            data = json.loads(original[1])
            for invalid in (1, True, "1"):
                data["green_city_tribute_rules_version"] = invalid
                sidecar.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_played_archive(historical, root)
                self.assertEqual(read_game_archive(historical.parent).excluded, 1)
            self.assertEqual(historical.read_bytes(), original[0])

    def test_desktop_recording_missing_mode_is_historical_only(self):
        for version in (0, 1, 2):
            with self.subTest(version=version):
                game = create_headless_game(2, 3, 124, green_city_tribute_rules_version=version)
                recording = capture_recording(game, (), None)
                self.assertEqual(recording["green_city_tribute_rules_version"], version)
                self.assertEqual(restore_recording(game, recording), ([], None))
                del recording["green_city_tribute_rules_version"]
                self.assertEqual(
                    restore_recording(game, recording), ([], None) if version == 0 else None
                )
                for invalid in (True, "1", 1 - version):
                    recording["green_city_tribute_rules_version"] = invalid
                    self.assertIsNone(restore_recording(game, recording))
