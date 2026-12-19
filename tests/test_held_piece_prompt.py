import unittest
from types import SimpleNamespace

from drawing.action_ui import phase_prompt
from game.turn_state import TurnPhase


class HeldPiecePromptTests(unittest.TestCase):
    def test_move_shows_the_first_held_shape_and_updates_when_the_queue_changes(self):
        player = SimpleNamespace(
            actions_remaining=2,
            holding_pieces=[("circle", object(), None), ("square", object(), None)],
        )
        game = SimpleNamespace(
            players=[player],
            current_player=player,
            active_player=0,
            turn_phase=TurnPhase.MOVE_PIECES,
        )

        self.assertEqual(
            phase_prompt(game),
            "Finish moving every picked-up tradesman. Next placement: Merchant (2 held)",
        )
        player.holding_pieces.pop(0)
        self.assertIn("Next placement: Trader (1 held)", phase_prompt(game))
        player.holding_pieces.clear()
        self.assertEqual(phase_prompt(game), "Finish moving every picked-up tradesman")

    def test_displacement_shows_the_responder_piece_not_the_turn_owners_piece(self):
        owner = SimpleNamespace(actions_remaining=1, holding_pieces=[("square", object(), None)])
        responder = SimpleNamespace(holding_pieces=[("circle", object(), None)])
        game = SimpleNamespace(
            players=[owner, responder],
            current_player=owner,
            active_player=1,
            turn_phase=TurnPhase.DISPLACEMENT,
        )

        self.assertEqual(
            phase_prompt(game),
            "Resolve displacement on the nearest legal route. Next placement: Merchant (1 held)",
        )
        responder.holding_pieces.clear()
        self.assertEqual(phase_prompt(game), "Resolve displacement on the nearest legal route")

    def test_marker_workflow_keeps_its_prompt_and_only_shows_the_active_queue(self):
        owner = SimpleNamespace(actions_remaining=1, holding_pieces=[("square", object(), None)])
        game = SimpleNamespace(
            players=[owner],
            current_player=owner,
            active_player=0,
            turn_phase=TurnPhase.BONUS_MARKER_CHOICE,
        )

        self.assertEqual(
            phase_prompt(game),
            "Complete the selected bonus-marker effect. Next placement: Trader (1 held)",
        )
        game.turn_phase = TurnPhase.TRIBUTE_INCOME_RESPONSE
        self.assertEqual(phase_prompt(game), "Choose the two-piece Tribute income mix")
