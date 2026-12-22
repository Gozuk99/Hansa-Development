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
from game.game_runner import ReplayRecord, create_headless_game
from game.persistence import load_game, save_game
from map_data.map_attributes import BonusMarker
from notation import game_archive
from notation.desktop_recording import capture_recording, restore_recording
from notation.export_base import export_base_game
from notation.game_archive import read_game_archive
from notation.htn import HTNError, parse
from notation.played_archive import save_played_game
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

    def test_existing_native_pending_payment_finishes_but_cannot_start_repeat(self):
        with TemporaryDirectory() as directory:
            for stop in (106, 107, 108):
                with self.subTest(trace_length=stop):
                    old = _game()
                    old._replay_legacy_favour_timing = True
                    for index in OLD_TRACE[:stop]:
                        old.apply_ai_action(index)
                    del old._replay_legacy_favour_timing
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
                    self.assertEqual(version, 1 if expected else None)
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
        with self.assertRaisesRegex(InvalidActionError, "TileInteraction"):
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
            with self.assertRaisesRegex(HTNError, "TileInteraction"):
                HTNReview.open(text)
            with self.assertRaisesRegex(HTNError, "TileInteraction"):
                loaded.review(loaded.text + "\n", None, None)
            strict = _OpenedHTN.read(current)
            with self.assertRaisesRegex(HTNError, "TileInteraction"):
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
        with self.assertRaisesRegex(ValueError, "illegal"):
            _verified_decisions(
                text, parsed, record, DISPLAY, humans=(1, 2, 3), capture_example=lambda *_: None
            )
