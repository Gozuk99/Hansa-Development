from copy import deepcopy
import pickle
from unittest import TestCase
from game.action_codec import DEFAULT_ACTION_CODEC as C
from game.action_schema import ACTION_SPACE_SIZE
from game.invariants import validate_game
from game.strategic_coach import exchange_response
from game.structured_actions import BonusMarkerInteraction, PlayerInteraction
from map_data.map_attributes import BonusMarker
from tests.test_promo_exchange_coach import fixture, legal, marker
from game.action_schema import BONUS_MARKER_TYPES, EXCHANGED_BONUS_MARKER_START


def seed_board(target=1, score=19):
    g = fixture(1, 3, ("4Actions", "UpgradeAbility"))
    p, r = g.players[:2]
    if target == 2:
        g.players[2].used_bonus_markers[:] = r.used_bonus_markers
        for bm in g.players[2].used_bonus_markers:
            bm.owner = g.players[2]
        r.used_bonus_markers.clear()
    for _ in range(5):
        p.perform_upgrade("Actions")
    p.actions_remaining = 2
    p.paid_actions_spent_this_turn = p.actions_at_turn_start + p.actions_granted_this_turn - 2
    route = g.selected_map.routes[0]

    def spend():
        field = "personal_supply_squares" if p.personal_supply_squares else "general_stock_squares"
        setattr(p, field, getattr(p, field) - 1)

    spend()
    route.cities[0].offices[0].controller = p
    spend()
    route.posts[0].claim(p, "square")
    p.score = score
    g.round_number = 2
    g.turn_number = 4
    validate_game(g)
    return g


def revealed(name, target):
    return C.encode(
        BonusMarkerInteraction(
            EXCHANGED_BONUS_MARKER_START
            + (target - 1) * len(BONUS_MARKER_TYPES)
            + BONUS_MARKER_TYPES.index(name)
        )
    )


class ExchangeTerminalWinTests(TestCase):
    def test_revealed_only_and_exact_winning_alternative_each_rival(self):
        for target in (1, 2):
            g = seed_board(target)
            q = [0.0] * ACTION_SPACE_SIZE
            q[revealed("UpgradeAbility", target)] = 100.0
            self.assertIsNone(exchange_response(g, legal(g), q))
            g.apply_ai_action(marker("ExchangeBonusMarker"))
            self.assertIsNone(exchange_response(g, legal(g), q))
            g.apply_ai_action(C.encode(PlayerInteraction(target)))
            before = pickle.dumps(g)
            choose = exchange_response(g, legal(g), q, legal_for_board=legal)
            self.assertEqual(choose, revealed("4Actions", target))
            self.assertEqual(before, pickle.dumps(g))
            g.apply_ai_action(choose)
            g.apply_ai_action(marker("4Actions"))
            for index in (1, 2, 256):
                self.assertIn(index, legal(g))
                g.apply_ai_action(index)
                validate_game(g)
            self.assertTrue(g.game_end)
            self.assertEqual(g.end_the_game(), [g.players[0]])

    def test_hidden_other_rival_and_pool_order_do_not_affect_choice(self):
        g = seed_board()
        rival = g.players[2]
        pool = g.selected_map.bonus_marker_pool
        rival.used_bonus_markers.append(BonusMarker(pool.pop(), rival))
        v = deepcopy(g)
        pool = v.selected_map.bonus_marker_pool
        rival = v.players[2]
        i = next(i for i, name in enumerate(pool) if name != rival.used_bonus_markers[0].type)
        pool[i], rival.used_bonus_markers[0].type = rival.used_bonus_markers[0].type, pool[i]
        pool.reverse()
        q = [0.0] * ACTION_SPACE_SIZE
        q[revealed("UpgradeAbility", 1)] = 100.0
        for board in (g, v):
            board.apply_ai_action(marker("ExchangeBonusMarker"))
            board.apply_ai_action(C.encode(PlayerInteraction(1)))
            self.assertEqual(exchange_response(board, legal(board), q), revealed("4Actions", 1))

    def test_no_proof_preserves_ordinary_revealed_choice(self):
        for score in (0, 19):
            g = seed_board(score=score)
            if score == 19:
                rival = g.players[2]
                rival.score = 19
                for city in g.selected_map.cities:
                    if (
                        city.has_empty_office()
                        and city.offices[0].controller is None
                        and city.offices[0].shape == "square"
                        and rival.personal_supply_squares + rival.general_stock_squares
                    ):
                        field = (
                            "personal_supply_squares"
                            if rival.personal_supply_squares
                            else "general_stock_squares"
                        )
                        setattr(rival, field, getattr(rival, field) - 1)
                        city.offices[0].controller = rival
                        if g.projected_scores()[2] >= 40:
                            break
            g.apply_ai_action(marker("ExchangeBonusMarker"))
            g.apply_ai_action(C.encode(PlayerInteraction(1)))
            q = [0.0] * ACTION_SPACE_SIZE
            q[revealed("UpgradeAbility", 1)] = 100.0
            self.assertEqual(exchange_response(g, legal(g), q), revealed("UpgradeAbility", 1))

    def test_actual_collector_revealed_choice_then_same_turn_win(self):
        import torch
        from unittest.mock import patch
        from ai.ai_model import HansaNNOutput
        from training.self_play import SelfPlayTrainer, TrainingConfig, ActionSelection
        from tests.test_self_play_training import TinyDualHead, STATE

        g = seed_board()
        g.apply_ai_action(marker("ExchangeBonusMarker"))
        g.apply_ai_action(C.encode(PlayerInteraction(1)))
        ordinary = revealed("UpgradeAbility", 1)
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        scores[0, ordinary] = 100
        trainer = SelfPlayTrainer(
            model=TinyDualHead(),
            config=TrainingConfig(max_actions=5, route_planning=True, disable_move_action=False),
        )

        def choose(_scores, legal_indices, *args):
            index = ordinary if ordinary in legal_indices else legal_indices[0]
            return ActionSelection(index, False, 1, len(legal_indices))

        with (
            patch("training.self_play.record_shadow_policy_metrics"),
            patch("training.self_play.load_game", return_value=deepcopy(g)),
            patch.object(trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)),
            patch.object(trainer, "_select_action", side_effect=choose),
            patch.object(trainer, "_select_workflow_action", side_effect=choose),
        ):
            result = trainer.collect_game(STATE, evaluation=True, capture_action_limit=True)
        self.assertEqual(result.action_trace[0], revealed("4Actions", 1))
        self.assertEqual(result.action_trace[1], marker("4Actions"))
        self.assertEqual(len(result.action_trace), 5)
        self.assertEqual(result.route_plans_committed, 1)
