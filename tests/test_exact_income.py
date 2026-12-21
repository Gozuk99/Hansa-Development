"""Verified desktop Income histories can express quantities the policy cannot."""

import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from game.action_schema import TILE
from game.game_actions import InvalidActionError
from game.game_runner import (
    ReplayRecord,
    create_headless_game,
    legal_action_indices,
    select_progress_action,
)
from game.persistence import load_game, save_game
from notation.desktop_recording import capture_recording, restore_recording
from notation.export_base import export_base_game
from notation.played_archive import save_played_game
from tools.audit_played_archive import _read_archive, _verified_decisions

from tests.htn_fixtures import rules_of


class ExactIncomeTests(unittest.TestCase):
    def test_withdrawal_is_positive_bounded_and_does_not_allow_other_phases(self):
        game = create_headless_game(2, 3, 124)
        player = game.current_player
        self.assertEqual(game.ordinary_income_choices(), ((1, 0), (2, 0), (3, 0)))
        self.assertEqual(game.ordinary_income_action_index(3, 0), 576)
        self.assertIsNone(game.ordinary_income_action_index(1, 0))
        for traders, merchants in ((0, 0), (-1, 1), (4, 0), (1, 1), (True, 0)):
            with self.subTest(traders=traders, merchants=merchants):
                with self.assertRaises(InvalidActionError):
                    game.apply_exact_income(traders, merchants)
                self.assertEqual((player.actions_remaining, player.general_stock_squares), (2, 6))
        game.begin_tribute_income_responses([player])
        self.assertEqual(game.ordinary_income_choices(), ())
        with self.assertRaises(InvalidActionError):
            game.apply_exact_income(1, 0)

    def test_partial_income_preserves_stock_for_income_favour(self):
        for intake in (1, 3):
            game = create_headless_game(2, 3, 124)
            game.set_interactive_errors(False)
            player = game.current_player
            game.OneIncomeIfOthersIncomeOwner = player
            game.apply_action(576)
            game.apply_exact_income(intake, 0)
            self.assertEqual(player.paid_actions_spent_this_turn, 2)
            self.assertIs(game.current_player, game.players[1])
            game.apply_action(576)
            self.assertEqual(bool(game.ai_action_mask()[TILE.start]), intake == 1)
            if intake == 1:
                paid = game.current_player.paid_actions_spent_this_turn
                game.apply_action(TILE.start)
                self.assertEqual(game.current_player.paid_actions_spent_this_turn, paid)
                self.assertEqual(player.general_stock_squares, 1)

    def test_exact_save_resume_htn_and_learning_provenance(self):
        game = create_headless_game(2, 3, 124)
        game.set_interactive_errors(False)
        game.apply_exact_income(1, 0)
        trace = [("income", 1, 0)]
        history = capture_recording(game, trace, None)
        self.assertEqual(history["version"], 2)
        self.assertEqual(capture_recording(game, [576], None)["version"], 1)
        for corrupt in (
            history | {"version": 1},
            history | {"action_trace": (("income", 3, 0),)},
            history | {"action_trace": (("income", True, 0),)},
            history | {"action_trace": (("income", 0, 0),)},
        ):
            self.assertIsNone(restore_recording(deepcopy(game), corrupt))
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            save = Path(directory) / "income.hansa"
            save_game(game, save, desktop_htn=history)
            loaded = load_game(save, restore_ai_model=False, restore_desktop_htn=True)
            restored, favours = restore_recording(loaded, loaded._saved_desktop_htn)
            self.assertEqual((restored, favours), (trace, None))
            self.assertEqual(loaded.current_player.general_stock_squares, 5)
            rng = Random(124)
            for _ in range(700):
                if loaded.game_end:
                    break
                index = select_progress_action(loaded, legal_action_indices(loaded), rng)
                loaded.apply_action(index)
                restored.append(index)
            self.assertTrue(loaded.game_end)
            record = ReplayRecord(2, 3, 124, tuple(restored), **rules_of(loaded))
            text = export_base_game(record)
            self.assertIn("1. 1: I1t", text)
            path = save_played_game(
                text,
                map_num=2,
                player_count=3,
                setup_seed=124,
                human_seats=(1,),
                action_trace=tuple(restored),
                root=directory,
                **rules_of(record),
            )
            _, source, record_notation, loaded_record, seats, initial_favours = _read_archive(
                path, directory
            )
            self.assertEqual(loaded_record.action_trace[0], ["income", 1, 0])
            decisions, scores, winners = _verified_decisions(
                source, record_notation, loaded_record, initial_favours, humans=seats
            )
            self.assertTrue(decisions)
            self.assertEqual(scores, tuple(player.final_score for player in loaded.players))
            self.assertEqual(winners, {player.order for player in loaded.end_the_game()})
