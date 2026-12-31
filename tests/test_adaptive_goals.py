"""Public adaptive route ranking exercises actual engine legality."""

from copy import deepcopy
import pickle
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import ACTION_SPACE_SIZE
from game.adaptive_goals import (
    adaptive_goal_candidates,
    select_teacher_goal,
    _public_payback_horizon,
)
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.structured_actions import IncomeInteraction, PostInteraction, RouteInteraction
from map_data.map1 import Map1
from map_data.constants import ACTIONS_MAX_VALUES


def _legal(game):
    return tuple(index for index, available in enumerate(game.ai_action_mask()) if available)


def _apply(game, index):
    assert index in _legal(game)
    game._apply_prevalidated_ai_action(index, game.ai_action_mask())
    validate_game(game)


class AdaptiveGoalTests(unittest.TestCase):
    def test_fresh_legal_choices_all_nine_cells_without_mutating_board(self):
        for map_num in (1, 2, 3):
            for count in (3, 4, 5):
                with self.subTest(map=map_num, count=count):
                    game = create_headless_game(map_num, count, seed=124)
                    legal = _legal(game)
                    original = pickle.dumps(game)
                    q = [0.0] * ACTION_SPACE_SIZE
                    items = adaptive_goal_candidates(game, legal, q)
                    self.assertTrue(items)
                    self.assertEqual(items, adaptive_goal_candidates(game, legal, q))
                    self.assertEqual(original, pickle.dumps(game))
                    self.assertTrue(all(item.action_index in legal for item in items))
                    # Real execution, not a synthetic claim assertion.
                    _apply(game, items[0].action_index)

    def test_exact_teacher_proof_matches_first_action_without_live_mutation(self):
        for map_num in (1, 2, 3):
            game = create_headless_game(map_num, 4, seed=124)
            legal = _legal(game)
            before = pickle.dumps(game)
            goal = select_teacher_goal(game, legal, legal_for_board=_legal)
            self.assertIsNotNone(goal)
            self.assertIsNotNone(goal.verification)
            self.assertEqual(goal.action_index, goal.verification.action)
            self.assertIn(goal.verification.status, ("partial-handoff", "partial", "certified"))
            self.assertEqual(before, pickle.dumps(game))
            _apply(game, goal.action_index)

    def test_caller_policy_mask_controls_candidates_and_teacher(self):
        game = create_headless_game(2, 4, seed=124)
        legal = _legal(game)
        first = select_teacher_goal(game, legal, verify=False)
        self.assertIsNotNone(first)
        restricted = tuple(index for index in legal if index != first.action_index)
        result = adaptive_goal_candidates(game, restricted)
        self.assertTrue(result)
        self.assertNotIn(first.action_index, {item.action_index for item in result})
        self.assertIsNone(select_teacher_goal(game, restricted, candidates=(first,), verify=False))
        self.assertEqual(adaptive_goal_candidates(game, ()), ())

    def test_public_hidden_card_and_marker_order_invariance(self):
        original = create_headless_game(1, 3, seed=124, use_mission_cards=True)
        variant = deepcopy(original)
        actor = original.current_player_index
        rivals = [i for i in range(3) if i != actor]
        a, b = (variant.players[i] for i in rivals)
        a.mission_card, b.mission_card = b.mission_card, a.mission_card
        variant.selected_map.bonus_marker_pool.reverse()
        self.assertIn(
            frozenset(original.players[actor].mission_card),
            {frozenset(card) for card in Map1.MISSION_CARDS},
        )
        self.assertEqual(_legal(original), _legal(variant))
        self.assertEqual(
            adaptive_goal_candidates(original, _legal(original)),
            adaptive_goal_candidates(variant, _legal(variant)),
        )

    def test_actual_actions_claim_and_no_future_claim_when_blocked(self):
        game = create_headless_game(2, 4, seed=124)
        player = game.current_player
        # Complete the actual shortest Actions route with conserved stock.
        choices = [
            (len(route.posts), ri, endpoint, index)
            for ri, route in enumerate(game.selected_map.routes)
            for endpoint, city in enumerate(route.cities)
            for index, upgrade in enumerate(city.upgrade_city_type)
            if upgrade == "Actions"
            and all(post.required_shape in (None, "square") for post in route.posts)
        ]
        _, route_index, endpoint, upgrade_index = min(choices)
        route = game.selected_map.routes[route_index]
        for post in route.posts:
            if player.personal_supply_squares:
                player.personal_supply_squares -= 1
            else:
                player.general_stock_squares -= 1
            post.claim(player, "square")
        validate_game(game)
        claim = CODEC.encode(RouteInteraction(route_index, 3 + endpoint * 2 + upgrade_index))
        self.assertIn(claim, _legal(game))
        goal = next(
            item
            for item in adaptive_goal_candidates(game, _legal(game))
            if item.claim_index == claim
        )
        self.assertEqual(goal.step, "claim")
        self.assertEqual(goal.paid_cost, 1)
        old_index = player.actions_index
        _apply(game, claim)
        self.assertEqual(player.actions_index, old_index + 1)
        self.assertEqual(player.actions, ACTIONS_MAX_VALUES[old_index + 1])

        # Removing the goal's route control removes the direct-claim choice.
        self.assertNotIn(claim, _legal(game))
        self.assertFalse(
            any(
                item.ready and item.claim_index == claim
                for item in adaptive_goal_candidates(game, _legal(game))
            )
        )

    def test_private_terminal_claim_is_not_a_teacher_label(self):
        game = create_headless_game(1, 3, seed=124, use_mission_cards=True)
        player = game.current_player
        route = game.selected_map.routes[0]
        city = route.cities[0]
        self.assertEqual(city.offices[0].shape, "square")

        def spend_square():
            field = (
                "personal_supply_squares"
                if player.personal_supply_squares
                else "general_stock_squares"
            )
            setattr(player, field, getattr(player, field) - 1)

        spend_square()
        city.offices[0].controller = player
        for post in route.posts:
            spend_square()
            post.claim(player, "square")
        player.score = 19
        game.round_number = 2
        game.turn_number = 4
        validate_game(game)
        legal = _legal(game)
        claim = CODEC.encode(RouteInteraction(0, 0))
        self.assertIn(claim, legal)
        ready = next(
            item for item in adaptive_goal_candidates(game, legal) if item.claim_index == claim
        )
        self.assertTrue(ready.ready)
        before = pickle.dumps(game)
        self.assertIsNone(select_teacher_goal(game, legal, candidates=(ready,)))
        self.assertEqual(before, pickle.dumps(game))
        # The claim is still legal for ordinary gameplay; only teacher proof
        # is denied because the final winner may depend on private cards.
        _apply(game, claim)
        self.assertTrue(game.game_end)

    def test_end_pressure_shortens_upgrade_payback(self):
        game = create_headless_game(1, 3, seed=124)
        self.assertGreater(_public_payback_horizon(game), 1)
        game.players[1].score = 15
        self.assertEqual(_public_payback_horizon(game), 1)

    def test_income_fallback_only_when_legal_and_stock_available(self):
        game = create_headless_game(1, 3, seed=124)
        player = game.current_player
        player.general_stock_squares += player.personal_supply_squares
        player.personal_supply_squares = 0
        player.general_stock_circles += player.personal_supply_circles
        player.personal_supply_circles = 0
        # Starting turn restrictions are not manually bypassed: use actual
        # new-turn rules, with no generated offices or phantom pieces.
        game.round_number = 2
        game.turn_number = len(game.players) + 1
        validate_game(game)
        legal = tuple(
            index for index in _legal(game) if isinstance(CODEC.decode(index), IncomeInteraction)
        )
        self.assertTrue(legal)
        chosen = select_teacher_goal(game, legal, verify=False)
        self.assertEqual(chosen.kind, "Income")
        self.assertIn(chosen.action_index, legal)
        _apply(game, chosen.action_index)
        self.assertGreater(player.personal_supply_squares + player.personal_supply_circles, 0)

    def test_nonfinite_scores_do_not_create_teacher_actions(self):
        game = create_headless_game(1, 3, seed=124)
        legal = _legal(game)
        q = [0.0] * ACTION_SPACE_SIZE
        q[legal[0]] = float("nan")
        self.assertEqual(adaptive_goal_candidates(game, legal, q), ())
        self.assertIsNone(select_teacher_goal(game, legal, q, verify=False))


if __name__ == "__main__":
    unittest.main()
