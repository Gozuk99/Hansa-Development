import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import ADDITIONAL_TRADING_POST_SLOT, BONUS_MARKER_SLOT_BY_TYPE
from game.game_runner import run_game, select_progress_action
from game.structured_actions import (
    BonusMarkerInteraction,
    ControlInteraction,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase
from notation.export_base import _public_outcome, export_base_game
from notation.htn import parse
from notation.replay import replay

from tests.htn_fixtures import LEGACY_RULES


def _play(seed, marker_slots, *, avoid_unused_moves=False):
    origin = None

    def policy(game, legal, rng):
        nonlocal origin
        actions = [(index, DEFAULT_ACTION_CODEC.decode(index)) for index in legal]
        if game.waiting_for_bm_move3:
            if game.current_player.holding_pieces:
                end_pickups = next(
                    (i for i, action in actions if action == ControlInteraction(0)), None
                )
                if end_pickups is not None:
                    return end_pickups
            post = next((i for i, action in actions if isinstance(action, PostInteraction)), None)
            if post is not None:
                return post
        for index, action in actions:
            if isinstance(action, BonusMarkerInteraction) and action.marker_slot in marker_slots:
                return index
            if game.waiting_for_bm_place_adjacent and isinstance(action, RouteInteraction):
                return index
        if avoid_unused_moves and game.turn_phase == TurnPhase.ACTIONS:
            without_pickups = [
                i
                for i, action in actions
                if not isinstance(action, PostInteraction)
                or game.post_context(action.post_slot)[1].owner is not game.current_player
            ]
            selected = select_progress_action(game, without_pickups or legal, rng)
            action = DEFAULT_ACTION_CODEC.decode(selected)
            if isinstance(action, PostInteraction):
                origin = action.post_slot
            return selected
        if avoid_unused_moves and game.turn_phase == TurnPhase.MOVE_PIECES:
            alternatives = [
                i
                for i, action in actions
                if isinstance(action, PostInteraction)
                and action.post_slot != origin
                and not game.post_context(action.post_slot)[1].is_owned()
            ]
            if alternatives:
                return alternatives[0]
        return select_progress_action(game, legal, rng)

    with patch("game.game_runner.select_progress_action", side_effect=policy):
        return run_game(1, 3, seed, max_actions=500, **LEGACY_RULES).replay_record()


class OrdinaryMarkerExportTests(unittest.TestCase):
    def check_game(self, record, tokens):
        original = record.replay()
        text = export_base_game(record)
        for token in tokens:
            self.assertIn(token, text)
        arrivals = []
        movements = []
        imported = replay(
            parse(text),
            on_post_entry=lambda *event: arrivals.append(event),
            on_route_move=lambda *event: movements.append(event),
        ).game
        if any(token.startswith("B M3") for token in tokens):
            self.assertEqual(
                [event for event in movements if event[2] == "M3"],
                [(2, 1, "M3"), (1, 1, "M3")],
            )
            # The acting marker user moves an opponent's piece, not their own.
            self.assertIn((8, 2, "EMD-GRO.3", 1), arrivals)
            self.assertIn((28, 1, "EMD-GRO.2", 2), arrivals)
        self.assertTrue(imported.game_end)
        self.assertEqual(_public_outcome(imported), _public_outcome(original))
        self.assertEqual(
            [p.final_score for p in imported.players], [p.final_score for p in original.players]
        )
        self.assertEqual(
            [p.order for p in imported.end_the_game()], [p.order for p in original.end_the_game()]
        )

    def test_completed_game_exports_the_selected_office_pair(self):
        record = _play(131, {BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"]}, avoid_unused_moves=True)
        self.check_game(record, ["B EXg[STE#1,STE#2]"])

    def test_completed_game_exports_exact_gold_silver_lifts_and_extra_offices(self):
        record = _play(
            146,
            {
                BONUS_MARKER_SLOT_BY_TYPE["Move3"],
                BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"],
                ADDITIONAL_TRADING_POST_SLOT,
            },
        )
        self.check_game(
            record,
            [
                "B M3g[-BRE-MIN.1,+EMD-GRO.3<BRE-MIN.1]",
                "B M3s[-COE-WAR.2,+EMD-GRO.2<COE-WAR.2]",
                ">>HIL:t:g",
                ">>MIN:t:s",
            ],
        )
