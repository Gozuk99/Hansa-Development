"""Bank C is one all-stock action; explicitly recorded old partials only replay."""

import unittest
from copy import deepcopy

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.game_actions import InvalidActionError
from game.game_info import apply_replay_action
from game.game_runner import ReplayRecord, create_headless_game
from game.income_rules import (
    legacy_partial_bank_all_index,
    legacy_bank_all_replay_enabled,
    replay_legacy_bank_all_income,
)
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction, RouteInteraction
from notation.desktop_recording import capture_recording, restore_recording
from notation.export_base import export_base_game
from notation.htn import parse
from notation.recorded_action import apply_recorded_action
from tests import test_self_play_training as sp_tests
from tests.htn_fixtures import rules_of
from tools.audit_played_archive import _verified_decisions


class BankAllIncomeTests(unittest.TestCase):
    def game(self, map_num=1, squares=1, circles=2):
        game = create_headless_game(map_num, 3, seed=124)
        game.set_interactive_errors(False)
        p = game.current_player
        for _ in range(3):
            p.perform_upgrade("Bank")
            p.perform_upgrade("Book")
        total_squares = p.personal_supply_squares + p.general_stock_squares
        total_circles = p.personal_supply_circles + p.general_stock_circles
        p.general_stock_squares = squares
        p.general_stock_circles = circles
        p.personal_supply_squares = total_squares - squares
        p.personal_supply_circles = total_circles - circles
        validate_loaded_game(game)
        return game

    def test_current_mask_and_exact_choice_all_shapes_and_maps(self):
        for m in (1, 2, 3):
            for squares, circles in ((0, 0), (1, 0), (0, 1), (1, 2), (11, 4), (0, 4)):
                with self.subTest(map=m, squares=squares, circles=circles):
                    game = self.game(m, squares, circles)
                    p = game.current_player
                    expected = [IncomeInteraction(circles)] if squares + circles else []
                    actual = [
                        a for a in game.get_legal_actions() if isinstance(a, IncomeInteraction)
                    ]
                    self.assertEqual(actual, expected)
                    self.assertEqual(
                        game.ordinary_income_choices(), ((squares, circles),) if expected else ()
                    )
                    if expected:
                        index = CODEC.encode(expected[0])
                        self.assertEqual(game.ordinary_income_action_index(squares, circles), index)
                        for indexed in (True, False):
                            copy = deepcopy(game)
                            actor = copy.current_player
                            before = (actor.personal_supply_squares, actor.personal_supply_circles)
                            if indexed:
                                copy.apply_ai_action(index)
                            else:
                                copy.apply_exact_income(squares, circles)
                            self.assertEqual(
                                (actor.general_stock_squares, actor.general_stock_circles), (0, 0)
                            )
                            self.assertEqual(
                                (actor.personal_supply_squares, actor.personal_supply_circles),
                                (before[0] + squares, before[1] + circles),
                            )
                            self.assertEqual(actor.paid_actions_spent_this_turn, 1)
                            validate_loaded_game(copy)
                    else:
                        self.assertIsNone(game.ordinary_income_action_index(0, 0))
                        with self.assertRaises(InvalidActionError):
                            game.apply_exact_income(0, 0)
                    self.assertEqual(
                        (p.general_stock_squares, p.general_stock_circles), (squares, circles)
                    )

    def test_direct_call_cannot_take_partial_but_free_tribute_can(self):
        game = self.game()
        p = game.current_player
        for t, m in ((1, 0), (0, 2), (1, 1)):
            with self.subTest(t=t, m=m):
                with self.assertRaises(InvalidActionError):
                    game.apply_exact_income(t, m)
                with self.assertRaises(ValueError):
                    p.income_action(t, m)
                self.assertEqual((p.general_stock_squares, p.general_stock_circles), (1, 2))
        with self.assertRaises(InvalidActionError):
            game.apply_ai_action(576)
        p.income_action(1, 0, tribute_income=True)
        self.assertEqual((p.general_stock_squares, p.general_stock_circles), (0, 2))
        self.assertEqual(p.paid_actions_spent_this_turn, 0)

    def test_finite_bank_retains_legal_partial_choices(self):
        game = create_headless_game(1, 3, 124)
        p = game.current_player
        p.perform_upgrade("Book")
        p.general_stock_circles += p.personal_supply_circles
        p.personal_supply_circles = 0
        p.personal_supply_squares += p.general_stock_squares - 1
        p.general_stock_squares = 1
        validate_loaded_game(game)
        self.assertEqual(
            [a for a in game.get_legal_actions() if isinstance(a, IncomeInteraction)],
            [IncomeInteraction(0), IncomeInteraction(1), IncomeInteraction(2)],
        )
        game.apply_exact_income(1, 0)
        self.assertEqual(p.general_stock_circles, 2)

    def test_explicit_legacy_partial_replay_restores_strict_future_mask(self):
        for event in (576, ("income", 0, 1)):
            with self.subTest(event=event):
                game = self.game()
                p = game.current_player
                apply_recorded_action(game, event)
                self.assertEqual(
                    (p.general_stock_squares, p.general_stock_circles),
                    (0, 2) if isinstance(event, int) else (1, 1),
                )
                self.assertFalse(hasattr(game, "_replay_legacy_bank_all_income"))
                remaining = (p.general_stock_squares, p.general_stock_circles)
                self.assertEqual(game.ordinary_income_choices(), (remaining,))
                self.assertEqual(
                    [a for a in game.get_legal_actions() if isinstance(a, IncomeInteraction)],
                    [IncomeInteraction(remaining[1])],
                )
                if isinstance(event, int):
                    self.assertEqual(p.paid_actions_spent_this_turn, 1)

    def test_legacy_context_is_not_copied_or_persisted(self):
        game = self.game()
        with replay_legacy_bank_all_income(game):
            self.assertTrue(legacy_bank_all_replay_enabled(game))
            copy = deepcopy(game)
            self.assertFalse(legacy_bank_all_replay_enabled(copy))
            self.assertFalse(copy.ai_action_mask()[576])
            with self.assertRaises(ValueError):
                copy.current_player.income_action(1, 0)
            self.assertTrue(game.ai_action_mask()[576])
        self.assertFalse(legacy_bank_all_replay_enabled(game))
        self.assertFalse(game.ai_action_mask()[576])

    def test_current_winning_training_trace_has_no_partial_choice_or_new_penalty(self):
        game = self.game(1, 1, 2)
        p = game.current_player
        p.perform_upgrade("Actions")
        p.start_turn()
        game.turn_number = 4
        game.round_number = 2
        total = p.personal_supply_squares + p.general_stock_squares
        # Only one trader remains in GS and none in PS, making Income necessary.
        office = game.selected_map.routes[6].cities[0].offices[0]
        office.controller = p
        office.owner_piece_shape = "square"
        office.color = p.color
        game.current_full_cities_count = 1
        game.post_context(18)[1].claim(p, "square")
        need = total - 3
        for route in game.selected_map.routes:
            if need == 0:
                break
            if route is game.selected_map.routes[6] or route.bonus_marker or len(route.posts) < 2:
                continue
            route.posts[0].claim(p, "square")
            need -= 1
        self.assertEqual(need, 0)
        p.personal_supply_squares = 0
        p.score = 19
        validate_loaded_game(game)
        self.assertFalse(game.ai_action_mask()[576])
        self.assertTrue(game.ai_action_mask()[578])
        r = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, (578, 19, 262), completed=True, evaluation=False
        )
        self.assertEqual(r.winner_indices, (0,))
        self.assertEqual(r.decisions[0].immediate_reward, 0)
        self.assertEqual(r.spent_action_count, 3)

    def historical_game(self):
        """A genuine complete pre-fix game with two explicitly indexed partial C incomes."""
        game = create_headless_game(1, 3, 124)
        game.set_interactive_errors(False)
        plans = [
            [(21, 3)] * 3 + [(21, 1), (21, 2)] + [(21, 0)] * 20,
            [(6, 1), (6, 2)] + [(6, 0)] * 20,
            [(0, 3), (14, 3), (27, 1), (27, 2)] + [(27, 0)] * 20,
        ]
        positions = [0, 0, 0]
        trace = []
        legacy = []
        while not game.game_end and len(trace) < 500:
            player = game.current_player
            seat = game.active_player
            legal = game.get_legal_actions()
            route_slot, outcome = plans[seat][positions[seat]]
            route = game.selected_map.routes[route_slot]
            claim = RouteInteraction(route_slot, outcome)
            if claim in legal:
                action = claim
                positions[seat] += 1
            else:
                first_bank_circle = (
                    seat == 0
                    and positions[seat] == 0
                    and player.personal_supply_circles
                    and not any(
                        q.owner is player and q.owner_piece_shape == "circle" for q in route.posts
                    )
                )
                office_circle = (
                    outcome in (1, 2)
                    and route.cities[outcome - 1].get_next_open_office_shape() == "circle"
                    and not any(
                        q.owner is player and q.owner_piece_shape == "circle" for q in route.posts
                    )
                )
                shape = (
                    PieceShape.MERCHANT if first_bank_circle or office_circle else PieceShape.TRADER
                )
                action = next(
                    (
                        a
                        for a in legal
                        if isinstance(a, PostInteraction)
                        and a.shape == shape
                        and game.post_context(a.post_slot)[0] is route
                        and not game.post_context(a.post_slot)[1].is_owned()
                    ),
                    None,
                )
                if action is None:
                    if seat == 0 and legacy_partial_bank_all_index(game, 576):
                        action = IncomeInteraction(0)
                        legacy.append(len(trace))
                    else:
                        action = max(
                            (a for a in legal if isinstance(a, IncomeInteraction)),
                            key=lambda a: a.merchant_count
                            if shape is PieceShape.MERCHANT
                            else -a.merchant_count,
                        )
            index = CODEC.encode(action)
            trace.append(index)
            apply_replay_action(game, index)
        self.assertTrue(game.game_end)
        self.assertEqual(len(legacy), 2)
        return game, ReplayRecord(1, 3, 124, tuple(trace), **rules_of(game))

    def test_historical_complete_indexed_game_export_and_archive(self):
        game, record = self.historical_game()
        self.assertEqual(record.replay().projected_scores(), game.projected_scores())
        text = export_base_game(record)
        self.assertEqual(
            restore_recording(game, capture_recording(game, record.action_trace, None)),
            (list(record.action_trace), None),
        )
        decisions, scores, winners = _verified_decisions(
            text, parse(text), record, None, humans=(1, 2, 3)
        )
        self.assertTrue(decisions)
        self.assertEqual(scores, tuple(p.final_score for p in game.players))
        self.assertEqual(winners, {p.order for p in game.end_the_game()})
        self.assertFalse(hasattr(game, "_replay_legacy_bank_all_income"))


if __name__ == "__main__":
    unittest.main()
