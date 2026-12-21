"""Rule provenance preserves exact old archives and new simulations."""

from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE, city_pair_catalogue
from game.action_validation import state_fingerprint
from game.game_runner import (
    ReplayRecord,
    configure_simulation_rules,
    create_headless_game,
    legal_action_indices,
    run_game,
    select_progress_action,
)
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.persistence import SaveGameError, load_game, save_game
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    IncomeInteraction,
    PostInteraction,
)
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker
from notation.desktop_recording import capture_recording, restore_recording
from notation.export_base import export_base_game
from notation.htn import parse
from notation.replay import replay
from training.evaluation_records import load_evaluation_record, save_evaluation_record
from training.focused_states import focused_position_key


class BonusTurnProvenanceTests(unittest.TestCase):
    def test_native_legacy_defaults_and_clean_simulation_switch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = create_headless_game(
                3, 3, seed=124, explicit_bonus_end_turn=False, britannia_rules_version=0
            )
            del legacy.explicit_bonus_end_turn
            del legacy.britannia_rules_version
            path = save_game(legacy, root / "old.hansa")
            document = json.loads(path.read_text(encoding="utf-8"))
            for field in ("explicit_bonus_end_turn", "britannia_rules_version"):
                document["metadata"].pop(field)
            path.write_text(json.dumps(document), encoding="utf-8")

            restored = load_game(path, restore_ai_model=False)
            self.assertFalse(restored.explicit_bonus_end_turn)
            self.assertEqual(restored.britannia_rules_version, 0)

            configure_simulation_rules(
                restored, explicit_bonus_end_turn=True, britannia_rules_version=1
            )
            self.assertTrue(restored.explicit_bonus_end_turn)
            self.assertEqual(restored.britannia_rules_version, 1)
            self.assertEqual(restored.regional_permissions_spent, frozenset())
            self.assertEqual(path.read_text(encoding="utf-8"), json.dumps(document))
            new_path = save_game(restored, root / "new.hansa")
            new = load_game(new_path, restore_ai_model=False)
            self.assertTrue(new.explicit_bonus_end_turn)
            self.assertEqual(new.britannia_rules_version, 1)

            document = json.loads(new_path.read_text(encoding="utf-8"))
            document["metadata"]["britannia_rules_version"] = 0
            new_path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(SaveGameError, "summary"):
                load_game(new_path, restore_ai_model=False)

            middle = load_game(path, restore_ai_model=False)
            action = next(
                action
                for action in middle.get_legal_actions()
                if isinstance(action, PostInteraction)
            )
            middle.apply_structured_action(action)
            before = state_fingerprint(middle)
            with self.assertRaisesRegex(ValueError, "midway through a turn"):
                configure_simulation_rules(
                    middle, explicit_bonus_end_turn=True, britannia_rules_version=1
                )
            self.assertEqual(state_fingerprint(middle), before)

    def test_indexed_and_desktop_history_use_recorded_modes(self):
        for current in (False, True):
            with self.subTest(current=current):
                result = run_game(
                    1, 3, seed=124, explicit_bonus_end_turn=current, britannia_rules_version=0
                )
                record = result.replay_record()
                data = record.to_dict()
                if not current:
                    # Actual old serialized ReplayRecord did not contain these fields.
                    data.pop("explicit_bonus_end_turn")
                    data.pop("britannia_rules_version")
                restored_record = ReplayRecord.from_dict(data)
                self.assertEqual(restored_record.explicit_bonus_end_turn, current)
                game = restored_record.replay()
                self.assertEqual(tuple(p.final_score for p in game.players), result.final_scores)
                self.assertEqual(game.explicit_bonus_end_turn, current)
                self.assertEqual(game.britannia_rules_version, 0)
                sidecar = capture_recording(game, record.action_trace, None)
                if not current:
                    sidecar.pop("explicit_bonus_end_turn")
                    sidecar.pop("britannia_rules_version")
                self.assertEqual(
                    restore_recording(game, sidecar), (list(record.action_trace), None)
                )
                sidecar["explicit_bonus_end_turn"] = not current
                self.assertIsNone(restore_recording(game, sidecar))
                self.assertTrue(replay(parse(export_base_game(record))).game.game_end)

    def test_evaluation_archive_mode_can_differ_from_unchanged_fixed_start(self):
        row = {
            "batch#": 1,
            "game#": 1,
            "run": "evaluation",
            "scenario": "fresh",
            "map": 3,
            "player_count": 3,
            "evaluation_suite_version": 1,
            "state_seed": 124,
            "action_seed": 124,
            "retry_count": 0,
            "completion_reason": "normal",
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = create_headless_game(
                3, 3, seed=124, explicit_bonus_end_turn=False, britannia_rules_version=0
            )
            path = save_game(legacy, root / "fixed.hansa")
            original = path.read_bytes()
            for current in (False, True):
                result = run_game(
                    3,
                    3,
                    seed=124,
                    explicit_bonus_end_turn=current,
                    britannia_rules_version=int(current),
                )
                trajectory = SimpleNamespace(
                    seat_tiers=(1, 3, 5),
                    final_scores=result.final_scores,
                    winner_indices=tuple(
                        p.order - 1 for p in result.replay_record().replay().end_the_game()
                    ),
                    action_trace=result.action_trace,
                    explicit_bonus_end_turn=current,
                    britannia_rules_version=int(current),
                )
                archive = save_evaluation_record(root / "archive", path, trajectory, row)
                if not current:
                    old = json.loads(gzip.decompress(archive.read_bytes()))
                    old.pop("explicit_bonus_end_turn")
                    old.pop("britannia_rules_version")
                    raw = json.dumps(old, separators=(",", ":")).encode()
                    archive = archive.parent / f"game-1-{sha256(raw).hexdigest()[:16]}.json.gz"
                    archive.write_bytes(gzip.compress(raw, mtime=0))
                _, game = load_evaluation_record(archive, restore_ai_model=False)
                self.assertEqual(game.explicit_bonus_end_turn, current)
                self.assertEqual(game.britannia_rules_version, int(current))
                for index in trajectory.action_trace:
                    game.apply_ai_action(index)
                self.assertEqual(tuple(p.final_score for p in game.players), result.final_scores)
                self.assertEqual(path.read_bytes(), original)

    def test_spent_regional_permission_is_part_of_focused_identity(self):
        game = create_headless_game(3, 3, seed=124)
        actor, opponent = game.players[:2]
        cardiff = next(city for city in game.selected_map.cities if city.name == "Cardiff")
        opponent.perform_upgrade("Privilege")
        for office, owner in zip(cardiff.offices, (actor, opponent)):
            owner.general_stock_squares -= 1
            office.controller = owner
            office.owner_piece_shape = "square"
            office.color = owner.color
        source = next(
            route
            for route in game.selected_map.routes
            if route.bonus_marker and route.bonus_marker.type == "SwapOffice"
        )
        marker = source.bonus_marker
        marker.owner = actor
        actor.bonus_markers.append(marker)
        source.bonus_marker = None
        source.has_bonus_marker = False
        for _ in range(2):
            game.selected_map.bonus_marker_pool.remove("SwapOffice")
            actor.bonus_markers.append(BonusMarker("SwapOffice", owner=actor))
        actor.refresh_map3_priv_actions(game)
        validate_loaded_game(game)

        def swap(board):
            city = next(city for city in board.selected_map.cities if city.name == "Cardiff")
            pair = city_pair_catalogue(board.selected_map.cities).index((city, (0, 1)))
            board.apply_structured_action(
                BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"])
            )
            board.apply_structured_action(CityInteraction(pair))
            validate_loaded_game(board)

        posts = [post for route in game.selected_map.routes for post in route.posts]
        first, second = [
            i
            for i, post in enumerate(posts)
            if post.region == "Wales" and post.required_shape is None
        ][:2]
        swap(game)
        game.apply_ai_action(first)
        swap(game)
        self.assertEqual(actor.brown_priv_count, 0)
        self.assertIn("Cardiff", game.regional_permissions_spent)
        # Identical visible board and counters, but the history is distinct.
        alternate = deepcopy(game)
        alternate.regional_permissions_spent = frozenset()
        validate_loaded_game(alternate)
        self.assertNotEqual(focused_position_key(game), focused_position_key(alternate))
        swap(game)
        swap(alternate)
        self.assertFalse(game.ai_action_mask()[second])
        self.assertTrue(alternate.ai_action_mask()[second])

    def test_current_zero_action_marker_exports_without_nonstandard_header(self):
        game = create_headless_game(1, 3, seed=124)
        rng = Random(124)
        trace = []
        bonus_after_paid = []
        origin = None
        for _ in range(1000):
            legal = legal_action_indices(game)
            phase = game.turn_phase
            marker = None
            if phase in (TurnPhase.TURN_COMPLETE, TurnPhase.REPLACE_BONUS_MARKERS):
                marker = next(
                    (
                        index
                        for index in legal
                        if isinstance(
                            action := DEFAULT_ACTION_CODEC.decode(index), BonusMarkerInteraction
                        )
                        and action.marker_slot
                        in (
                            BONUS_MARKER_SLOT_BY_TYPE["3Actions"],
                            BONUS_MARKER_SLOT_BY_TYPE["4Actions"],
                        )
                    ),
                    None,
                )
            index = select_progress_action(game, legal, rng) if marker is None else marker
            if phase is TurnPhase.MOVE_PIECES and origin is not None:
                # Avoid a no-op restore that the existing portable HTN cannot encode.
                choice = next(
                    (
                        i
                        for i in legal
                        if isinstance(action := DEFAULT_ACTION_CODEC.decode(i), PostInteraction)
                        and action.post_slot != origin
                        and not game.post_context(action.post_slot)[1].is_owned()
                    ),
                    None,
                )
                if choice is not None:
                    index = choice
            if marker is not None:
                bonus_after_paid.append(DEFAULT_ACTION_CODEC.decode(trace[-1]))
            action = DEFAULT_ACTION_CODEC.decode(index)
            if (
                phase == TurnPhase.ACTIONS
                and isinstance(action, PostInteraction)
                and game.post_context(action.post_slot)[1].owner is game.current_player
            ):
                origin = action.post_slot
            game.apply_ai_action(index)
            validate_game(game)
            trace.append(index)
            if game.turn_phase != TurnPhase.MOVE_PIECES:
                origin = None
            if game.game_end:
                break
        self.assertTrue(game.game_end)
        self.assertTrue(
            any(not isinstance(action, IncomeInteraction) for action in bonus_after_paid)
        )
        record = ReplayRecord(
            1, 3, 124, tuple(trace), explicit_bonus_end_turn=True, britannia_rules_version=0
        )
        text = export_base_game(record)
        self.assertNotIn("HansaExplicitBonusEndTurn", text)
        portable = replay(parse(text))
        self.assertTrue(portable.game.game_end)
        self.assertEqual(
            tuple(p.final_score for p in portable.game.players),
            tuple(p.final_score for p in game.players),
        )
