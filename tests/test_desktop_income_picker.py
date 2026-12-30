"""Desktop Income uses the full Bank and keeps saved turn boundaries."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pygame

from drawing.game_window import GameWindow
from drawing.win_odds import WIN_ODDS_WIDTH
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE, CONTROL, INCOME
from game.game_config import GameConfiguration, PlayerControl
from game.persistence import load_game
from game.loaded_state_validation import validate_loaded_game
from game.action_codec import DEFAULT_ACTION_CODEC
from game.structured_actions import BonusMarkerInteraction
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker
from tests.htn_fixtures import LEGACY_RULES, set_fixture_rules
from tests.test_htn_export_base import play_supported_match


class DesktopIncomePickerTests(unittest.TestCase):
    def make_window(self, map_num=2, *, legacy=False):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        game = GameConfiguration(map_num=map_num, player_count=3, seed=124).create_game()
        if legacy:
            set_fixture_rules(game, LEGACY_RULES)
        window = GameWindow(game, record_htn=True)
        self.addCleanup(window.live_rollouts.close)
        window.clock = Mock()
        window.display.resize(window.display.logical_size)
        return window

    def click_sequence(self, window, keys):
        keys = iter(keys)

        def events():
            key = next(keys, None)
            if key is None:
                return [pygame.event.Event(pygame.QUIT)]
            button = window.layout.action_rects[key]
            return [
                pygame.event.Event(
                    pygame.MOUSEBUTTONUP,
                    button=1,
                    pos=(button.centerx + WIN_ODDS_WIDTH, button.centery),
                )
            ]

        with patch("pygame.event.get", side_effect=events):
            window.run()

    def test_desktop_offers_every_full_mix_and_keeps_tribute_choices(self):
        window = self.make_window()
        game = window.game
        player = game.current_player
        income_indices = set(range(INCOME.start, INCOME.active_stop))
        for bank in (3, 5, 7, 50):
            for squares in range(9):
                for merchants in range(5):
                    player.bank = bank
                    player.general_stock_squares = squares
                    player.general_stock_circles = merchants
                    total = min(bank, squares + merchants)
                    expected = {
                        INCOME.start + count
                        for count in range(merchants + 1)
                        if total and 0 <= total - count <= squares
                    }
                    self.assertEqual(set(window.legal_actions()) & income_indices, expected)
        player.bank = 7
        player.general_stock_squares = player.general_stock_circles = 2
        game.begin_tribute_income_responses([player])
        self.assertEqual(set(window.legal_actions()) & income_indices, {576, 577, 578})

    def test_bank_all_desktop_click_has_one_choice_and_takes_every_shape(self):
        window = self.make_window()
        game = window.game
        player = game.current_player
        for _ in range(3):
            player.perform_upgrade("Bank")
            player.perform_upgrade("Book")
        player.general_stock_circles += player.personal_supply_circles
        player.personal_supply_circles = 0
        validate_loaded_game(game)
        stock = (player.general_stock_squares, player.general_stock_circles)
        supply = (player.personal_supply_squares, player.personal_supply_circles)
        choice = INCOME.start + stock[1]
        self.assertEqual(
            set(window.legal_actions()) & set(range(INCOME.start, INCOME.active_stop)),
            {choice},
        )
        self.assertFalse(game.ai_action_mask()[INCOME.start])
        self.click_sequence(window, [choice])
        self.assertEqual((player.general_stock_squares, player.general_stock_circles), (0, 0))
        self.assertEqual(
            (player.personal_supply_squares, player.personal_supply_circles),
            (supply[0] + stock[0], supply[1] + stock[1]),
        )
        self.assertEqual(window._htn_actions, [choice])

    def test_click_and_ai_use_the_same_filtered_income_choices(self):
        window = self.make_window()
        game = window.game
        player = game.current_player
        player.general_stock_squares, player.general_stock_circles = 1, 2
        legal = window.legal_actions()
        self.assertEqual(set(legal) & set(range(INCOME.start, INCOME.active_stop)), {578})
        self.assertTrue(game.ai_action_mask()[576])  # Historic partials retain their index.
        player.control = PlayerControl.MAGNUS
        ranked = [(index, 10.0 if index == 578 else 0.0) for index in legal]
        with (
            patch.object(game, "ai_model", Mock()),
            patch.object(window, "_rank_legal_actions", return_value=ranked) as rank,
        ):
            self.assertEqual(window.choose_ai_action(legal), 578)
            self.assertEqual(rank.call_args.args[1], legal)
        player.control = PlayerControl.HUMAN

        self.click_sequence(window, [578])

        self.assertEqual((player.general_stock_squares, player.general_stock_circles), (0, 0))
        self.assertEqual(window._htn_actions, [578])

    def test_final_income_keeps_move_three_and_end_turn_available(self):
        marker = DEFAULT_ACTION_CODEC.encode(
            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["Move3"])
        )
        for clicks, expected in (([576], (3, 0)), (None, None)):
            with self.subTest(clicks=clicks):
                window = self.make_window(legacy=True)
                game = window.game
                actor = game.current_player
                game.apply_action(576)
                post = next(
                    post
                    for route in game.selected_map.routes
                    for post in route.posts
                    if post.required_shape in (None, "square")
                )
                opponent = game.players[1]
                post.claim(opponent, "square")
                opponent.personal_supply_squares -= 1
                actor.bonus_markers.append(BonusMarker("Move3"))

                if clicks is None:
                    window._apply_action(576)
                    self.assertIs(game.current_player, opponent)
                    self.assertEqual(window._htn_actions, [576])
                    continue

                self.click_sequence(window, clicks)

                self.assertIs(game.current_player, actor)
                self.assertIs(game.turn_phase, TurnPhase.TURN_COMPLETE)
                self.assertIn(marker, window.legal_actions())
                self.assertIn(CONTROL.start + 1, window.legal_actions())
                self.assertEqual(window._htn_actions, [("income-hold", *expected)])
                self.click_sequence(window, [CONTROL.start + 1])
                self.assertIs(game.current_player, opponent)

    def test_save_reload_preserves_held_income_and_legacy_keeps_advancing(self):
        record, _ = play_supported_match()
        marker = DEFAULT_ACTION_CODEC.encode(
            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["Move3"])
        )
        window = self.make_window(map_num=1, legacy=True)
        for action in record.action_trace[:43]:
            window.game.apply_action(action)
            window._htn_actions.append(action)
        actor = window.game.active_player
        income = record.action_trace[43]
        self.assertEqual(window.game.ordinary_income_action_index(2, 1), income)

        with TemporaryDirectory() as directory:
            held = Path(directory) / "held.hansa"
            legacy = Path(directory) / "legacy.hansa"
            legacy_window = self.make_window(map_num=1, legacy=True)
            for action in record.action_trace[:44]:
                legacy_window._apply_action(action)
            with patch("drawing.game_window.choose_save_file", return_value=legacy):
                legacy_window.save_current_game()
            advanced = load_game(legacy, restore_ai_model=False, restore_desktop_htn=True)
            self.assertNotEqual(advanced.active_player, actor)
            self.assertEqual(advanced._saved_desktop_htn["version"], 1)
            self.assertEqual(advanced._saved_desktop_htn["action_trace"][-1], income)

            self.click_sequence(window, [income])
            with patch("drawing.game_window.choose_save_file", return_value=held):
                window.save_current_game()
            for restore_history in (False, True):
                with self.subTest(restore_history=restore_history):
                    game = load_game(
                        held, restore_ai_model=False, restore_desktop_htn=restore_history
                    )
                    saved_history = getattr(game, "_saved_desktop_htn", None)
                    resumed = GameWindow(game)
                    self.addCleanup(resumed.live_rollouts.close)
                    self.assertEqual(game.active_player, actor)
                    self.assertIs(game.turn_phase, TurnPhase.TURN_COMPLETE)
                    self.assertIn(marker, resumed.legal_actions())
                    self.assertIn(CONTROL.start + 1, resumed.legal_actions())
                    if restore_history:
                        self.assertEqual(saved_history["version"], 2)
                        self.assertEqual(resumed._htn_actions[-1], ("income-hold", 2, 1))
                    else:
                        self.assertIsNone(resumed._htn_actions)

    def test_modern_final_income_keeps_identical_indexed_human_and_ai_turns(self):
        marker = DEFAULT_ACTION_CODEC.encode(
            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["Move3"])
        )
        end = CONTROL.start + 1
        for clicked in (False, True):
            with self.subTest(clicked=clicked):
                window = self.make_window()
                game = window.game
                actor, opponent = game.players[:2]
                self.assertTrue(game.explicit_bonus_end_turn)
                game.apply_action(576)
                post = next(
                    post
                    for route in game.selected_map.routes
                    for post in route.posts
                    if post.required_shape in (None, "square")
                )
                post.claim(opponent, "square")
                opponent.personal_supply_squares -= 1
                game.selected_map.bonus_marker_pool.remove("Move3")
                actor.bonus_markers.append(BonusMarker("Move3", owner=actor))
                validate_loaded_game(game)

                if clicked:
                    self.click_sequence(window, [576])
                else:
                    window._apply_action(576)
                self.assertIs(game.current_player, actor)
                self.assertIs(game.turn_phase, TurnPhase.TURN_COMPLETE)
                self.assertEqual(set(window.legal_actions()), {marker, end})
                self.assertEqual(window._htn_actions, [576])
                self.assertEqual(actor.paid_actions_spent_this_turn, 2)
                if clicked:
                    self.click_sequence(window, [end])
                else:
                    window._apply_action(end)
                self.assertIs(game.current_player, opponent)
                self.assertEqual(window._htn_actions, [576, end])
                validate_loaded_game(game)

    def test_final_income_with_an_actual_favour_response_is_not_tagged_as_held(self):
        window = self.make_window()
        game = window.game
        actor, opponent = game.players[:2]
        game.apply_action(576)
        post = next(
            post
            for route in game.selected_map.routes
            for post in route.posts
            if post.required_shape in (None, "square")
        )
        post.claim(opponent, "square")
        opponent.personal_supply_squares -= 1
        actor.bonus_markers.append(BonusMarker("Move3"))
        game.OneIncomeIfOthersIncomeOwner = opponent

        self.click_sequence(window, [576])

        self.assertIs(game.pending_income_favour_owner, opponent)
        self.assertEqual(window._htn_actions, [576])
