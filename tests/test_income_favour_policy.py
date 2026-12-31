"""A single stocked shape is a free, deterministic AI Favour choice."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

from drawing.game_window import GameWindow
from experiments.human_teacher import eligible_actions
from experiments.save_search import _HansaBatchAdapter
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import ai_income_favour_indices
from game.game_runner import create_headless_game
from game.structured_actions import TileInteraction
from game.turn_state import TurnPhase
from training.self_play import training_action_mask


def indices(game):
    return tuple(i for i, enabled in enumerate(game.ai_action_mask()) if enabled)


class IncomeFavourPolicyTests(unittest.TestCase):
    def test_single_shape_is_always_taken_across_ai_entry_points(self):
        for map_num in (1, 2, 3):
            for n in (3, 4, 5):
                for squares, circles in ((2, 0), (0, 1), (2, 1), (0, 0)):
                    with self.subTest(map_num=map_num, players=n, squares=squares, circles=circles):
                        game = create_headless_game(map_num, n, seed=124)
                        actor, owner = game.players[:2]
                        game.OneIncomeIfOthersIncomeOwner = owner
                        owner.general_stock_squares = squares
                        owner.general_stock_circles = circles
                        game.begin_income_favour_response(actor)
                        raw = indices(game)
                        if not (squares or circles):
                            self.assertIsNone(game.pending_income_favour_owner)
                            self.assertEqual(ai_income_favour_indices(game, raw), raw)
                            continue
                        take = DEFAULT_ACTION_CODEC.encode(TileInteraction(0 if squares else 1))
                        decline = DEFAULT_ACTION_CODEC.encode(TileInteraction(2))
                        self.assertIn(decline, raw)
                        expected = raw if squares and circles else (take,)
                        self.assertEqual(ai_income_favour_indices(game, raw), expected)
                        mask = training_action_mask(game, disable_move_action=False)
                        self.assertEqual(tuple(mask.nonzero().flatten().tolist()), expected)
                        window = SimpleNamespace(game=game)
                        self.assertEqual(GameWindow._model_actions(window, raw), expected)
                        self.assertEqual(
                            GameWindow._model_actions(window, list(raw)), list(expected)
                        )
                        self.assertEqual(
                            eligible_actions(game, raw, full_income_square_green_city=False),
                            expected,
                        )
                        adapter = _HansaBatchAdapter(
                            None, None, None, DEFAULT_ACTION_CODEC, TurnPhase.ACTIONS, 1
                        )
                        self.assertEqual(adapter.decision(game).legal, expected)
                        # Human and historical explicit decline remain legal and unchanged.
                        replay = deepcopy(game)
                        replay.apply_action(decline)
                        self.assertIsNone(replay.pending_income_favour_owner)
                        self.assertEqual(
                            (
                                replay.players[1].general_stock_squares,
                                replay.players[1].general_stock_circles,
                            ),
                            (squares, circles),
                        )
                        before = (owner.personal_supply_squares, owner.personal_supply_circles)
                        paid = actor.actions_remaining
                        game.apply_action(take)
                        self.assertIsNone(game.pending_income_favour_owner)
                        self.assertEqual(game.active_player, game.current_player_index)
                        self.assertEqual(actor.actions_remaining, paid)
                        self.assertEqual(
                            (owner.personal_supply_squares, owner.personal_supply_circles),
                            (before[0] + bool(squares), before[1] + (not squares)),
                        )


if __name__ == "__main__":
    unittest.main()
