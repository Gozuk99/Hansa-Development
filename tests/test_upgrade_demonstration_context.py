from copy import deepcopy
from random import Random
from unittest import TestCase

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction, RouteInteraction
from training.upgrade_demonstrations import (
    _context_progress,
    _filler,
    generate_upgrade_demonstration,
    track_index,
)


class DemonstrationContextTests(TestCase):
    def test_reported_privilege_seed_preserves_exact_learner_and_stops_stocked_income(self):
        demo = generate_upgrade_demonstration(
            2, 5, 30249730745920000, "fresh", "Privilege", "place"
        )
        self.assertEqual((demo.actor_index, demo.route_slot), (2, 28))
        self.assertEqual(
            tuple(index for actor, index, teach in demo.collector_actions if teach),
            (208, 85, 86, 490),
        )
        game = deepcopy(demo.start_game)
        reserved = game.selected_map.routes[demo.route_slot]
        context_round_two = []
        for actor, index, teach in demo.collector_actions:
            self.assertEqual(game.active_player, actor)
            self.assertTrue(game.ai_action_mask()[index])
            self.assertFalse(teach and actor != demo.actor_index)
            action = CODEC.decode(index)
            if actor != demo.actor_index and game.round_number == 2:
                context_round_two.append(action)
                if isinstance(action, PostInteraction):
                    self.assertIsNot(game.post_context(action.post_slot)[0], reserved)
            game.apply_ai_action(index)
            validate_game(game)
        self.assertEqual(len(context_round_two), 4)
        self.assertEqual(sum(isinstance(a, RouteInteraction) for a in context_round_two), 2)
        self.assertFalse(any(isinstance(a, IncomeInteraction) for a in context_round_two))
        self.assertEqual(track_index(game.players[2], "Privilege"), 1)
        self.assertFalse(game.game_end)

    def test_opponent_only_prefers_safe_trader_placement_and_reserves_whole_route(self):
        for map_num in (1, 2, 3):
            for count in (3, 4, 5):
                with self.subTest(map=map_num, players=count):
                    game = create_headless_game(map_num, count, seed=124)
                    game.round_number = 2
                    game.turn_number = count + 1
                    legal = sorted(game.get_legal_actions(), key=CODEC.encode)
                    # Reserving only a donor slot protects its entire route.
                    reserved = game.post_context(0)[0]
                    learner = _filler(game, legal, {0}, Random(42))
                    self.assertIsInstance(learner, IncomeInteraction)
                    context = _filler(game, legal, {0}, Random(42), opponent_context=True)
                    self.assertIsInstance(context, PostInteraction)
                    self.assertEqual(context.shape, PieceShape.TRADER)
                    self.assertIsNot(game.post_context(context.post_slot)[0], reserved)
                    self.assertIn(context, legal)
                    game.apply_structured_action(context)
                    validate_game(game)

    def test_insufficient_personal_supply_keeps_existing_income_fallback(self):
        game = create_headless_game(1, 3, seed=124)
        game.round_number = 2
        game.turn_number = 4
        player = game.current_player
        player.general_stock_squares += player.personal_supply_squares
        player.personal_supply_squares = 0
        legal = sorted(game.get_legal_actions(), key=CODEC.encode)
        self.assertIsNone(_context_progress(game, legal, set(), Random(42)))
        self.assertIsInstance(
            _filler(game, legal, set(), Random(42), opponent_context=True), IncomeInteraction
        )
