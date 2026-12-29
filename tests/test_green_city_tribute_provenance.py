"""Versioned Eastern green-city Tribute timing without rewriting archived moves."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from game.action_validation import state_fingerprint
from game.game_info import apply_replay_action
from game.game_runner import (
    ReplayRecord,
    configure_simulation_rules,
    create_headless_game,
    legal_action_indices,
)
from game.loaded_state_validation import validate_loaded_game
from game.persistence import SaveGameError, load_game, save_game
from game.turn_state import TurnPhase
from training.evaluation_records import load_evaluation_record, save_evaluation_record


def own_tribute_start(version):
    game = create_headless_game(2, 3, seed=124, green_city_tribute_rules_version=version)
    player = game.current_player
    route = game.selected_map.routes[3]
    player.perform_upgrade("Privilege")
    for post in route.posts:
        shape = post.required_shape or "square"
        supply = "personal_supply_circles" if shape == "circle" else "personal_supply_squares"
        setattr(player, supply, getattr(player, supply) - 1)
        post.claim(player, shape)
    player.personal_supply_squares -= 1
    route.establish_tribute_on_route(player)
    player.general_stock_squares += player.personal_supply_squares
    player.general_stock_circles += player.personal_supply_circles
    player.personal_supply_squares = player.personal_supply_circles = 0
    validate_loaded_game(game)
    return game


class GreenCityTributeProvenanceTests(unittest.TestCase):
    def test_native_legacy_and_corrected_rules_are_distinct(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = own_tribute_start(0)
            del legacy.green_city_tribute_rules_version
            path = save_game(legacy, root / "old.hansa")
            document = json.loads(path.read_text())
            document["metadata"].pop("green_city_tribute_rules_version")
            path.write_text(json.dumps(document))
            original = path.read_bytes()
            old = load_game(path, restore_ai_model=False)
            self.assertEqual(old.green_city_tribute_rules_version, 0)
            for index in (303, 576, 0):
                self.assertIn(index, legal_action_indices(old))
                apply_replay_action(old, index)
                validate_loaded_game(old)
            self.assertIs(old.turn_phase, TurnPhase.ACTIONS)
            self.assertEqual(old.turn_number, 2)
            corrected = load_game(path, restore_ai_model=False)
            configure_simulation_rules(
                corrected, explicit_bonus_end_turn=True, britannia_rules_version=0
            )
            self.assertEqual(corrected.green_city_tribute_rules_version, 2)
            new_path = save_game(corrected, root / "new.hansa")
            corrected = load_game(new_path, restore_ai_model=False)
            self.assertEqual(corrected.green_city_tribute_rules_version, 2)
            for index in (303, 576):
                self.assertIn(index, legal_action_indices(corrected))
                apply_replay_action(corrected, index)
            self.assertIs(corrected.turn_phase, TurnPhase.BONUS_MARKER_CHOICE)
            self.assertIn(702, legal_action_indices(corrected))
            self.assertNotIn(0, legal_action_indices(corrected))
            apply_replay_action(corrected, 702)
            validate_loaded_game(corrected)
            self.assertEqual(path.read_bytes(), original)
            for invalid in (0, True, None):
                broken = json.loads(new_path.read_text())
                broken["metadata"]["green_city_tribute_rules_version"] = invalid
                invalid_path = root / "invalid.hansa"
                invalid_path.write_text(json.dumps(broken))
                with self.assertRaisesRegex(SaveGameError, "summary"):
                    load_game(invalid_path, restore_ai_model=False)
            middle = load_game(path, restore_ai_model=False)
            apply_replay_action(middle, 303)
            before = state_fingerprint(middle)
            with self.assertRaisesRegex(ValueError, "pending own Tribute"):
                configure_simulation_rules(
                    middle, explicit_bonus_end_turn=True, britannia_rules_version=0
                )
            self.assertEqual(state_fingerprint(middle), before)

    def test_evaluation_archive_replays_recorded_mode_from_same_unchanged_save(self):
        row = {
            "batch#": 1,
            "game#": 1,
            "run": "evaluation",
            "scenario": "early",
            "map": 2,
            "player_count": 3,
            "evaluation_suite_version": 1,
            "state_seed": 124,
            "action_seed": 124,
            "retry_count": 0,
            "completion_reason": "normal",
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = own_tribute_start(0)
            start = save_game(legacy, root / "old.hansa")
            original = start.read_bytes()
            for version, trace in ((0, (303, 576, 0)), (1, (303, 576, 702))):
                with self.subTest(version=version):
                    expected = load_game(start, restore_ai_model=False)
                    configure_simulation_rules(
                        expected,
                        explicit_bonus_end_turn=True,
                        britannia_rules_version=0,
                        green_city_tribute_rules_version=version,
                    )
                    for index in trace:
                        apply_replay_action(expected, index)
                    trajectory = SimpleNamespace(
                        seat_tiers=(1, 3, 5),
                        final_scores=expected.projected_scores(),
                        winner_indices=(),
                        action_trace=trace,
                        explicit_bonus_end_turn=True,
                        britannia_rules_version=0,
                        green_city_tribute_rules_version=version,
                    )
                    archive = save_evaluation_record(root / "records", start, trajectory, row)
                    if not version:
                        raw = json.loads(gzip.decompress(archive.read_bytes()))
                        raw.pop("green_city_tribute_rules_version")
                        encoded = json.dumps(raw, separators=(",", ":")).encode()
                        archive = (
                            archive.parent / f"game-1-{sha256(encoded).hexdigest()[:16]}.json.gz"
                        )
                        archive.write_bytes(gzip.compress(encoded, mtime=0))
                    record, actual = load_evaluation_record(archive, restore_ai_model=False)
                    self.assertEqual(actual.green_city_tribute_rules_version, version)
                    for index in record["action_trace"]:
                        self.assertIn(index, legal_action_indices(actual))
                        apply_replay_action(actual, index)
                    self.assertEqual(state_fingerprint(actual), state_fingerprint(expected))
                    self.assertEqual(start.read_bytes(), original)

    def test_indexed_provenance_is_explicit_and_typed(self):
        for version in (0, 1, 2):
            record = ReplayRecord(
                2,
                3,
                124,
                (),
                explicit_bonus_end_turn=True,
                green_city_tribute_rules_version=version,
            )
            data = record.to_dict()
            if not version:
                data.pop("green_city_tribute_rules_version")
            restored = ReplayRecord.from_dict(data)
            self.assertEqual(restored.green_city_tribute_rules_version, version)
            self.assertEqual(restored.replay().green_city_tribute_rules_version, version)
            for invalid in (True, -1, 3, "1"):
                with self.assertRaisesRegex(ValueError, "Green-city Tribute"):
                    ReplayRecord.from_dict({**data, "green_city_tribute_rules_version": invalid})
