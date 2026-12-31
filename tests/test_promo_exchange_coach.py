"""Revealed Exchange choices follow useful public opportunities, not hidden markers."""

from copy import deepcopy
from unittest import TestCase

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import ACTION_SPACE_SIZE, BONUS_MARKER_TYPES, EXCHANGED_BONUS_MARKER_START
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.strategic_coach import exchange_response
from game.structured_actions import BonusMarkerInteraction, PlayerInteraction
from map_data.map_attributes import BonusMarker, Map


def legal(game):
    return tuple(i for i, allowed in enumerate(game.ai_action_mask()) if allowed)


def marker(name, exchanged=False):
    offset = EXCHANGED_BONUS_MARKER_START if exchanged else 0
    return CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_TYPES.index(name) + offset))


def fixture(m, n, used):
    supply = [
        name for name, count in Map.STANDARD_BONUS_MARKER_SUPPLY.items() for _ in range(count)
    ]
    supply.remove("PlaceAdjacent")
    supply.append("ExchangeBonusMarker")
    game = create_headless_game(m, n, seed=124, bonus_marker_supply=supply)
    p, rival = game.players[:2]
    game.selected_map.bonus_marker_pool.remove("ExchangeBonusMarker")
    p.bonus_markers.append(BonusMarker("ExchangeBonusMarker", p))
    for name in used:
        game.selected_map.bonus_marker_pool.remove(name)
        rival.used_bonus_markers.append(BonusMarker(name, rival))
    validate_game(game)
    return game


class PromoExchangeCoachTests(TestCase):
    def test_primary_choices_all_cells(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game = fixture(m, n, ("4Actions", "3Actions", "UpgradeAbility", "Move3"))
                    q = [0.0] * ACTION_SPACE_SIZE
                    q[marker("Move3", True)] = 1000.0
                    q[marker("3Actions", True)] = 900.0
                    q[marker("4Actions", True)] = 10.0
                    self.assertIsNone(exchange_response(game, legal(game), q))
                    game.apply_ai_action(marker("ExchangeBonusMarker"))
                    self.assertIsNone(exchange_response(game, legal(game), q))
                    game.apply_ai_action(CODEC.encode(PlayerInteraction(1)))
                    self.assertEqual(
                        exchange_response(game, legal(game), q), marker("UpgradeAbility", True)
                    )
                    game.current_player.perform_upgrade("Actions")
                    self.assertNotEqual(game.current_player.actions, 2)
                    pick = exchange_response(game, legal(game), q)
                    self.assertEqual(pick, marker("4Actions", True))
                    game.apply_ai_action(pick)
                    remaining = game.current_player.actions_remaining
                    game.apply_ai_action(marker("4Actions"))
                    self.assertEqual(game.current_player.actions_remaining, remaining + 4)
                    validate_game(game)

    def test_pre_reveal_never_changes_selection(self):
        a = fixture(1, 3, ("4Actions",))
        b = deepcopy(a)
        rival = b.players[1]
        i = b.selected_map.bonus_marker_pool.index("Move3")
        rival.used_bonus_markers[0].type, b.selected_map.bonus_marker_pool[i] = (
            b.selected_map.bonus_marker_pool[i],
            rival.used_bonus_markers[0].type,
        )
        q = [0.0] * ACTION_SPACE_SIZE
        for g in (a, b):
            g.apply_ai_action(marker("ExchangeBonusMarker"))
            self.assertIsNone(exchange_response(g, legal(g), q))
            g.apply_ai_action(CODEC.encode(PlayerInteraction(1)))
        self.assertEqual(exchange_response(a, legal(a), q), marker("4Actions", True))
        self.assertIsNone(exchange_response(b, legal(b), q))  # empty board: no Move3 opportunity

    def test_trainer_uses_only_revealed_choice_and_respects_epsilon(self):
        import torch
        from unittest.mock import patch
        from ai.ai_model import HansaNNOutput
        from training.self_play import SelfPlayTrainer, TrainingConfig, ActionSelection
        from tests.test_self_play_training import TinyDualHead, STATE

        game = fixture(1, 3, ("4Actions", "UpgradeAbility", "Move3"))
        game.apply_ai_action(marker("ExchangeBonusMarker"))
        game.apply_ai_action(CODEC.encode(PlayerInteraction(1)))
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        scores[0, marker("Move3", True)] = 1000
        for enabled, epsilon, expected in (
            (False, False, "Move3"),
            (True, False, "UpgradeAbility"),
            (True, True, "Move3"),
        ):
            with self.subTest(enabled=enabled, epsilon=epsilon):
                trainer = SelfPlayTrainer(
                    model=TinyDualHead(),
                    config=TrainingConfig(
                        max_actions=1, route_planning=enabled, disable_move_action=False
                    ),
                )

                def select(_scores, legal_indices, *_args):
                    index = marker("Move3", True)
                    self.assertIn(index, legal_indices)
                    return ActionSelection(index, epsilon, 1, len(legal_indices))

                with (
                    patch("training.self_play.load_game", return_value=deepcopy(game)),
                    patch.object(
                        trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
                    ),
                    patch.object(trainer, "_select_action", side_effect=select),
                    patch.object(trainer, "_select_workflow_action", side_effect=select),
                ):
                    result = trainer.collect_game(STATE, evaluation=True, capture_action_limit=True)
                self.assertEqual(result.action_trace, (marker(expected, True),))
                self.assertEqual(result.strategic_response_choices, int(enabled and not epsilon))
