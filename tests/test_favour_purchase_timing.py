import gzip
import json
import unittest
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pygame

from drawing.drawing_utils import redraw_window
from drawing.game_window import GameWindow
from drawing.htn_review import HTNReview, _OpenedHTN
from game.action_schema import TILE_TYPES
from game.game_actions import InvalidActionError
from game.game_config import GameConfiguration, human_players
from game.game_runner import (
    FAVOUR_ACTION_TIMING_VERSION,
    ReplayRecord,
    clear_favour_replay_timing,
    create_headless_game,
    set_favour_replay_timing,
)
from game.loaded_state_validation import validate_loaded_game
from game.persistence import load_game, save_game
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker
from notation import game_archive
from notation.desktop_recording import capture_recording, restore_recording
from notation.export_base import export_base_game
from notation.game_archive import read_game_archive
from notation.htn import HTNError, parse
from notation.played_archive import save_played_game
from notation.replay import replay
from tests.test_htn_favour_export import play_ef_fixture
from tools.audit_played_archive import _verified_decisions
from tools.review_evaluation import replay_record, review
from training.evaluation_records import save_evaluation_record

# Complete Base 3p seed 1 game, not a fabricated midgame. Turn 31 recorded
# F XA[APs,EXg] B A3s F DA[EXs,M3g] under the old timing rule.
# fmt: off
OLD_TRACE = (
    98,99,97,90,86,84,100,500,20,81,77,71,67,21,22,263,737,258,64,60,57,54,128,576,
    8,172,576,48,165,258,72,73,737,258,41,38,576,34,576,74,279,737,262,74,576,31,
    28,7,8,258,737,258,25,22,576,17,576,7,8,737,51,194,38,0,34,71,75,80,196,
    54,34,15,258,18,576,737,258,162,3,121,64,100,1,205,63,63,155,38,98,19,262,7,
    737,262,25,47,1,2,15,94,169,1,641,592,600,595,640,593,592,123,93,77,214,0,8,
    159,19,140,92,576,8,9,736,258,92,85,736,737,258,124,91,211,91,8,7,283,576,
    577,93,212,354,737,278,301,576,737,276,18,19,576,68,70,69,737,63,594,722,
    182,308,576,737,283,576,71,341,64,737,280,0,182,2,183,218,184,183,0,3,196,
    61,61,77,63,576,62,61,737,181,76,124,196,197,4,207,85,178,76,149,75,336,
    77,83,736,576,76,82,736,737,275,351,
)
# fmt: on
# The v1 continuation takes +3 Actions after buying, but never buys a second tile that turn.
V1_TRACE = OLD_TRACE[:106] + (
    576,
    8,
    301,
    737,
    278,
    168,
    19,
    198,
    18,
    152,
    70,
    178,
    69,
    69,
    59,
    736,
    577,
    189,
    70,
    46,
    736,
    737,
    262,
    576,
    737,
    276,
    1,
    62,
    59,
    183,
    61,
    63,
    576,
    71,
    340,
    91,
    737,
    278,
    70,
    71,
    149,
    64,
    219,
    185,
    64,
    62,
    93,
    576,
    92,
    285,
    737,
    267,
    73,
    189,
    211,
    71,
    71,
    69,
    336,
    576,
    737,
    282,
    84,
    82,
    576,
    83,
    737,
    341,
    576,
    737,
    274,
    84,
    85,
    736,
    576,
    737,
    84,
    79,
    736,
    348,
)
DISPLAY = TILE_TYPES[:3]
OLD_RESULT = (29, 8, 4)


def _game(map_num=1, player_count=3, *, seed=1):
    game = GameConfiguration(
        map_num=map_num,
        player_count=player_count,
        player_controls=human_players(player_count),
        seed=seed,
        use_emperors_favour=True,
        emperor_tile_mode="manual",
        emperor_tiles=TILE_TYPES[:player_count],
    ).create_game()
    game.set_interactive_errors(False)
    return game


class FavourPurchaseTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.font.init()

    def _tile_click(self, game, tile):
        window = GameWindow.__new__(GameWindow)
        window.game = game
        window.choice_rects = {}
        window.screen = pygame.Surface(
            (game.selected_map.map_width + 1100, game.selected_map.map_height)
        )
        window.font = pygame.font.Font(None, 22)
        legal = window.legal_actions()
        window.layout = redraw_window(window.screen, game, legal)
        return window.action_for_click(window.layout.tile_rects[tile].center, 1, legal)

    def _finish_paid_budget(self, game, player):
        while game.current_player is player:
            mask = game.ai_action_mask()
            choice = next(
                (i for i in range(121) if mask[i] and not game.post_context(i)[1].is_owned()),
                737 if mask[737] else 576,
            )
            self.assertTrue(mask[choice])
            game.apply_ai_action(choice)

    def test_granted_actions_do_not_reopen_tile_purchase(self):
        for map_num, player_count in product((1, 2, 3), (3, 4, 5)):
            with self.subTest(map_num=map_num, player_count=player_count):
                game = _game(map_num, player_count, seed=73)
                game._replay_legacy_favour_turn_end = True
                player = game.current_player
                player.perform_upgrade("Actions")
                player.start_turn()
                for kind in ("SwapOffice", "SwapOffice", "3Actions", "Move3", "UpgradeAbility"):
                    marker = BonusMarker(kind)
                    marker.owner = player
                    player.bonus_markers.append(marker)

                used_action = deepcopy(game)
                first_place = next(
                    index for index in range(121) if used_action.ai_action_mask()[index]
                )
                used_action.apply_ai_action(first_place)
                self.assertFalse(used_action.ai_action_mask()[641])
                self.assertEqual(self._tile_click(game, "+1Action"), 641)
                for choice in (641, 592, 592, 595):
                    game.apply_ai_action(choice)

                self.assertEqual((player.actions_remaining, player.actions_at_turn_start), (3, 3))
                self.assertEqual(player.paid_actions_spent_this_turn, 0)
                self.assertEqual(player.actions_granted_this_turn, 3)
                self.assertIsNone(self._tile_click(game, "DisplaceAnywhere"))
                self.assertFalse(game.ai_action_mask()[640])
                with self.assertRaises(InvalidActionError):
                    game.apply_ai_action(640)
                self._finish_paid_budget(game, player)
                for _ in range(player_count - 1):
                    self._finish_paid_budget(game, game.current_player)
                self.assertIs(game.current_player, player)
                self.assertEqual(player.actions_remaining, 4)
                self.assertEqual(self._tile_click(game, "DisplaceAnywhere"), 640)
                game.apply_ai_action(640)
                self.assertEqual(player.tiles, ["+1Action", "DisplaceAnywhere"])
                self.assertEqual(len(player.used_bonus_markers), 5)

    def test_tile_payment_immediately_hands_off_without_using_remaining_markers(self):
        for map_num, player_count, grant in product(
            (1, 2, 3), (3, 4, 5), (None, "3Actions", "4Actions")
        ):
            with self.subTest(map_num=map_num, player_count=player_count, grant=grant):
                game = _game(map_num, player_count, seed=73)
                buyer, next_player = game.players[:2]
                remaining = [grant, "UpgradeAbility"] if grant else []
                for kind in ("SwapOffice", "SwapOffice", *remaining):
                    game.selected_map.bonus_marker_pool.remove(kind)
                    buyer.bonus_markers.append(BonusMarker(kind, owner=buyer))
                validate_loaded_game(game)
                turn = game.turn_number

                if grant:
                    for index in (641, 592):
                        game.apply_ai_action(index)
                        self.assertIs(game.current_player, buyer)
                        self.assertEqual(game.turn_number, turn)
                        self.assertIs(game.turn_phase, TurnPhase.BUY_TILE_PAYMENT)
                        self.assertNotIn("+1Action", buyer.tiles)

                    historical = deepcopy(game)
                    historical._replay_legacy_favour_turn_end = True
                    historical.apply_ai_action(592)
                    self.assertEqual(historical.turn_number, turn)
                    self.assertIs(historical.turn_phase, TurnPhase.TURN_COMPLETE)
                    historical_mask = historical.ai_action_mask()
                    self.assertTrue(historical_mask[595 if grant == "3Actions" else 596])
                    self.assertTrue(historical_mask[594])

                game.apply_ai_action(592 if grant else 641)
                self.assertIs(game.current_player, next_player)
                self.assertIs(game.players[game.active_player], next_player)
                self.assertEqual(game.turn_number, turn + 1)
                self.assertIs(game.turn_phase, TurnPhase.ACTIONS)
                self.assertEqual(buyer.tiles, ["+1Action"])
                self.assertEqual([m.type for m in buyer.used_bonus_markers], ["SwapOffice"] * 2)
                self.assertEqual([m.type for m in buyer.bonus_markers], remaining)
                self.assertEqual(buyer.paid_actions_spent_this_turn, 0)
                self.assertEqual(buyer.actions_remaining, 0)
                self.assertFalse(buyer.ending_turn)
                self.assertIsNone(game.first_bm_to_spend_on_tile)
                self.assertIsNone(game.tile_to_buy)
                validate_loaded_game(game)

                for _ in range(player_count - 1):
                    self._finish_paid_budget(game, game.current_player)
                self.assertIs(game.current_player, buyer)
                self.assertEqual(game.turn_number, turn + player_count)
                self.assertEqual(buyer.actions_remaining, buyer.actions + 1)
                self.assertEqual([m.type for m in buyer.bonus_markers], remaining)

    def test_existing_native_pending_payment_finishes_but_cannot_start_repeat(self):
        with TemporaryDirectory() as directory:
            for stop in (106, 107, 108):
                with self.subTest(trace_length=stop):
                    old = _game()
                    set_favour_replay_timing(old, 0)
                    for index in OLD_TRACE[:stop]:
                        old.apply_ai_action(index)
                    clear_favour_replay_timing(old)
                    saved = capture_recording(old, OLD_TRACE[:stop], DISPLAY)
                    del saved["favour_action_timing_version"]
                    path = save_game(old, Path(directory) / f"{stop}.hansa", desktop_htn=saved)
                    loaded = load_game(path, restore_ai_model=False, restore_desktop_htn=True)
                    self.assertEqual(
                        restore_recording(loaded, loaded._saved_desktop_htn),
                        (list(OLD_TRACE[:stop]), DISPLAY),
                    )
                    if stop == 106:
                        self.assertFalse(loaded.ai_action_mask()[640])
                    else:
                        for index in OLD_TRACE[stop:109]:
                            loaded.apply_ai_action(index)
                        self.assertEqual(loaded.players[0].tiles, ["+1Action", "DisplaceAnywhere"])

    def test_evaluation_writer_uses_played_favour_not_manifest_metadata(self):
        row = {
            "batch#": 1,
            "game#": 2,
            "run": "evaluation_fresh",
            "scenario": None,
            "map": 1,
            "player_count": 3,
            "evaluation_suite_version": 1,
            "state_seed": 1,
            "action_seed": 2,
            "retry_count": 0,
            "completion_reason": "20_points",
        }
        result = {
            "seat_tiers": (1, 2, 3),
            "final_scores": OLD_RESULT,
            "winner_indices": (0,),
            "action_trace": OLD_TRACE,
        }
        with (
            patch.object(Path, "read_bytes", return_value=b"synthetic start"),
            patch("training.evaluation_records._write_atomic") as write,
        ):
            baseline_path = save_evaluation_record(
                "unused", "start.hansa", SimpleNamespace(**result), row
            )
            baseline = write.call_args.args[1]
            self.assertNotIn("favour_action_timing_version", json.loads(gzip.decompress(baseline)))
            for actual, described, expected in (
                (True, None, True),
                (True, False, True),
                (False, True, False),
                (None, True, True),
            ):
                with self.subTest(actual=actual, described=described):
                    archive = save_evaluation_record(
                        "unused",
                        "start.hansa",
                        SimpleNamespace(**result, use_emperors_favour=actual),
                        {**row, "emperors_favour_enabled": described},
                    )
                    content = write.call_args.args[1]
                    version = json.loads(gzip.decompress(content)).get(
                        "favour_action_timing_version"
                    )
                    self.assertEqual(version, FAVOUR_ACTION_TIMING_VERSION if expected else None)
                    if not expected:
                        self.assertEqual((archive, content), (baseline_path, baseline))

    def test_old_evaluation_review_keeps_legacy_timing_out_of_strict_replay(self):
        record = {
            "action_trace": OLD_TRACE,
            "completion_reason": "20_points",
            "scores": list(OLD_RESULT),
            "winner_seats": [1],
        }
        old = _game()
        modern = _game()
        with patch(
            "tools.review_evaluation.load_evaluation_record",
            side_effect=[(record, old), ({**record, "favour_action_timing_version": 1}, modern)],
        ):
            restored = review("old.json.gz", emit=None)
            self.assertEqual(tuple(player.final_score for player in restored.players), OLD_RESULT)
            self.assertFalse(hasattr(restored, "_replay_legacy_favour_timing"))
            with self.assertRaisesRegex(InvalidActionError, "TileInteraction"):
                review("new.json.gz", step=109, emit=None)
        with self.assertRaises(InvalidActionError):
            replay_record(record, _game(), step=109, emit=None)

    def test_old_trusted_record_remains_readable_without_relaxing_current_play(self):
        rules = {"explicit_bonus_end_turn": True, "favour_action_timing_version": 0}
        record = ReplayRecord(1, 3, 1, OLD_TRACE, use_emperors_favour=True, **rules)
        text = export_base_game(record, initial_favours=DISPLAY)
        self.assertIn("31. 1: F XA[APs,EXg] B A3s F DA[EXs,M3g]", text)
        parsed = parse(text)
        with TemporaryDirectory() as directory:
            fields = dict(
                map_num=1,
                player_count=3,
                setup_seed=1,
                human_seats=(1, 2, 3),
                action_trace=OLD_TRACE,
                initial_favours=DISPLAY,
                root=directory,
            )
            old = save_played_game(text, **fields, **rules)
            original_bytes = old.read_bytes(), old.with_suffix(".json").read_bytes()
            loaded = _OpenedHTN.read(old)
            review = loaded.review(loaded.text, None, None)
            review.seek(31, item=3)
            self.assertEqual(review.result.game.players[0].tiles, ["+1Action", "DisplaceAnywhere"])
            review.seek(len(review.record.turns))
            self.assertEqual(tuple(p.final_score for p in review.result.game.players), OLD_RESULT)
            self.assertFalse(hasattr(review.result.game, "_replay_legacy_favour_timing"))
            games = read_game_archive(old, single_recording=True).games
            self.assertEqual(
                [(game.final_scores, game.winner_seats) for game in games], [(OLD_RESULT, (1,))]
            )
            current = save_played_game(
                text, **(fields | {"human_seats": (1, 2)}), explicit_bonus_end_turn=True
            )
            self.assertNotEqual(old, current)
            self.assertEqual(
                (old.read_bytes(), old.with_suffix(".json").read_bytes()), original_bytes
            )
            with self.assertRaisesRegex(HTNError, "Turn already ended"):
                HTNReview.open(text)
            with self.assertRaisesRegex(HTNError, "Turn already ended"):
                loaded.review(loaded.text + "\n", None, None)
            strict = _OpenedHTN.read(current)
            with self.assertRaisesRegex(HTNError, "Turn already ended"):
                strict.review(strict.text, None, None)

            lawful, _ = play_ef_fixture(185, True)
            lawful_text = export_base_game(lawful)
            lawful_display = tuple(
                create_headless_game(1, 3, 185, use_emperors_favour=True).tile_pool
            )
            lawful_fields = fields | {
                "setup_seed": 185,
                "action_trace": lawful.action_trace,
                "initial_favours": lawful_display,
                "explicit_bonus_end_turn": lawful.explicit_bonus_end_turn,
            }
            older = save_played_game(lawful_text, **lawful_fields, favour_action_timing_version=0)
            newer = save_played_game(lawful_text, **(lawful_fields | {"human_seats": (1, 2)}))
            self.assertNotEqual(older, newer)
            for reverse in (False, True):
                with self.subTest(reverse=reverse):

                    def ordered(items, **kwargs):
                        values = list(items)
                        if values and all(
                            isinstance(item, Path) and item.suffix == ".htn" for item in values
                        ):
                            kwargs["reverse"] = reverse
                        return sorted(values, **kwargs)

                    with patch.object(game_archive, "sorted", ordered, create=True):
                        summary = read_game_archive(
                            Path(directory) / "played_games", played_archive=True
                        )
                    self.assertEqual(
                        {game.final_scores: game.recorded_controller for game in summary.games},
                        {OLD_RESULT: "human-only", (28, 12, 38): "unknown"},
                    )
                    self.assertEqual(
                        (len(summary.games), summary.excluded, summary.duplicates), (2, 1, 1)
                    )
        self.assertEqual(_verified_decisions(text, parsed, record, DISPLAY)[1:], (OLD_RESULT, {1}))
        with self.assertRaises(HTNError):
            _verified_decisions(
                text, parsed, record, DISPLAY, humans=(1, 2, 3), capture_example=lambda *_: None
            )

    def test_v1_recording_resumes_without_mixing_live_timing_or_learning(self):
        rules = {"explicit_bonus_end_turn": True, "favour_action_timing_version": 1}
        record = ReplayRecord(1, 3, 1, V1_TRACE, use_emperors_favour=True, **rules)
        text = export_base_game(record, initial_favours=DISPLAY)
        self.assertIn("31. 1: F XA[APs,EXg] B A3s I3t", text)
        parsed = parse(text)
        retained = []

        def stop_observing(game, _item):
            retained.append(game)
            raise RuntimeError("Observer stopped")

        for version in (0, 1):
            with self.assertRaisesRegex(HTNError, "Observer stopped"):
                replay(
                    parsed,
                    explicit_bonus_end_turn=True,
                    favour_action_timing_version=version,
                    before_item=stop_observing,
                )
            self.assertFalse(hasattr(retained[-1], "_replay_legacy_favour_timing"))
            self.assertFalse(hasattr(retained[-1], "_replay_legacy_favour_turn_end"))

        expected = (29, 6, 4)
        self.assertEqual(_verified_decisions(text, parsed, record, DISPLAY)[1:], (expected, {1}))
        with self.assertRaises(HTNError):
            _verified_decisions(
                text, parsed, record, DISPLAY, humans=(1,), capture_example=lambda *_: None
            )
        with self.assertRaises(HTNError):
            HTNReview.open(text)

        lawful, _ = play_ef_fixture(185, True)
        lawful = ReplayRecord.from_dict(lawful.to_dict() | {"favour_action_timing_version": 1})
        lawful_text = export_base_game(lawful)
        lawful_display = tuple(create_headless_game(1, 3, 185, use_emperors_favour=True).tile_pool)
        examples = []
        _verified_decisions(
            lawful_text,
            parse(lawful_text),
            lawful,
            lawful_display,
            humans=(1, 2, 3),
            capture_example=lambda *sample: examples.append(sample),
        )
        self.assertTrue(examples)

        start = _game()
        set_favour_replay_timing(start, 1)
        prefix = V1_TRACE[:103]
        for action in prefix:
            start.apply_ai_action(action)
        clear_favour_replay_timing(start)
        self.assertIs(start.turn_phase, TurnPhase.BUY_TILE_PAYMENT)
        one_paid = deepcopy(start)
        one_paid.apply_ai_action(V1_TRACE[len(prefix)])
        incomplete = capture_recording(one_paid, prefix, DISPLAY, favour_action_timing_version=1)
        self.assertEqual(one_paid.ai_action_mask(), start.ai_action_mask())
        self.assertIsNone(restore_recording(one_paid, incomplete))
        complete = capture_recording(
            one_paid, V1_TRACE[: len(prefix) + 1], DISPLAY, favour_action_timing_version=1
        )
        self.assertIsNotNone(restore_recording(one_paid, complete))
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            archived = save_played_game(
                text,
                map_num=1,
                player_count=3,
                setup_seed=1,
                human_seats=(1, 2, 3),
                action_trace=V1_TRACE,
                initial_favours=DISPLAY,
                root=directory,
                **rules,
            )
            opened = _OpenedHTN.read(archived)
            result = opened.review(opened.text, None, None)
            self.assertEqual(
                tuple(player.final_score for player in result.result.game.players), expected
            )
            self.assertFalse(hasattr(result.result.game, "_replay_legacy_favour_turn_end"))
            native = save_game(
                start,
                directory / "previous.hansa",
                desktop_htn=capture_recording(
                    start, prefix, DISPLAY, favour_action_timing_version=1
                ),
            )
            pygame.display.init()
            self.addCleanup(pygame.display.quit)
            resumed = GameWindow(
                load_game(native, restore_ai_model=False, restore_desktop_htn=True)
            )
            self.addCleanup(resumed.live_rollouts.close)
            self.assertEqual(resumed._htn_favour_timing_version, 1)
            buyer = resumed.game.current_player
            for action in V1_TRACE[len(prefix) : 106]:
                resumed._apply_action(action)
                self.assertFalse(hasattr(resumed.game, "_replay_legacy_favour_turn_end"))
            self.assertIs(resumed.game.current_player, buyer)
            self.assertFalse(resumed.game.ai_action_mask()[640])
            for action in V1_TRACE[106:]:
                resumed._apply_action(action)
            self.assertEqual(resumed._verified_completed_htn()[0], text)

            strict = load_game(native, restore_ai_model=False, restore_desktop_htn=False)
            for action in V1_TRACE[len(prefix) : 105]:
                strict.apply_ai_action(action)
            self.assertIsNot(strict.current_player, strict.players[0])
