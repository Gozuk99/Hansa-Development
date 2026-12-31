"""Real, inventory-conserving engine proofs for opt-in route planning."""

from copy import deepcopy
from dataclasses import replace
import pickle
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_groups import unmasked_action_groups
from game.action_schema import ACTION_SPACE_SIZE
from game.game_info import Game
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.route_planning import _dominates, _outcome, select_route_plan, step_matches
from game.structured_actions import PieceShape, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker


def _put(game, route_slot, post_slot=0):
    player = game.current_player
    if player.personal_supply_squares:
        player.personal_supply_squares -= 1
    else:
        player.general_stock_squares -= 1
    game.selected_map.routes[route_slot].posts[post_slot].claim(player, "square")


def _index(game, route_slot, post_slot=0):
    route = game.selected_map.routes[route_slot]
    slot = game._post_catalogue.index((route, route.posts[post_slot]))
    return CODEC.encode(PostInteraction(slot, PieceShape.TRADER))


def _legal(game):
    return tuple(index for index, allowed in enumerate(game.ai_action_mask()) if allowed)


def _fixture(map_num=1, count=3, *, missions=False, extra_action=True, randomized=False):
    game = (
        Game(
            map_num,
            count,
            seed=124,
            interactive_errors=False,
            use_mission_cards=missions,
            randomize_starting_bonus_marker_locations=True,
        )
        if randomized
        else create_headless_game(map_num, count, seed=124, use_mission_cards=missions)
    )
    game.set_interactive_errors(False)
    game.turn_number = count + 1
    game.round_number = 2
    player = game.current_player
    if extra_action:
        player.perform_upgrade("Actions")
    player.start_turn()
    a, b, target = {1: (1, 3, 31), 2: (0, 6, 11), 3: (13, 18, 20)}[map_num]
    for route in (a, b, target):
        _put(game, route)
    a, b, c = (_index(game, route) for route in (a, b, target))

    def scores(board):
        values = [0.0] * ACTION_SPACE_SIZE
        values[a], values[b], values[c] = 20.0, 10.0, 1.0
        for route_slot in range(len(board.selected_map.routes)):
            for choice in (1, 2):
                values[CODEC.encode(RouteInteraction(route_slot, choice))] = 4.0
        return values

    validate_game(game)
    return game, a, scores


def _plan(game, original, scores, *, policy=None):
    legal = _legal(game) if policy is None else policy(game)
    groups = unmasked_action_groups(game, legal)
    return select_route_plan(
        game, original, legal, groups, scores(game), scores, legal_for_board=policy
    )


class RoutePlanningTests(unittest.TestCase):
    def setUp(self):
        # During testing use operation limits rather than wall-clock noise.
        budget = patch("game.route_planning.MAX_SECONDS", 5.0)
        budget.start()
        self.addCleanup(budget.stop)

    def test_all_three_maps_plan_and_execute_full_capacity_move_and_claim(self):
        for map_num in (1, 2, 3):
            with self.subTest(map=map_num):
                game, original, scores = _fixture(map_num)
                saved = pickle.dumps(game)
                plan = _plan(game, original, scores)
                self.assertIsNotNone(plan)
                self.assertEqual(pickle.dumps(game), saved)
                self.assertEqual(len(plan.steps), 5)
                self.assertEqual(plan.steps[0].action_index, original)
                player = game.current_player
                for step in plan.steps:
                    self.assertTrue(step_matches(game, step, _legal(game)))
                    game.apply_ai_action(step.action_index)
                    validate_game(game)
                claim = CODEC.decode(plan.steps[-1].action_index)
                self.assertIsInstance(claim, RouteInteraction)
                self.assertEqual(plan.target, claim.route_slot)
                self.assertEqual(player.paid_actions_spent_this_turn, 2)
                self.assertEqual(player.paid_move_actions_spent_this_turn, 1)
                self.assertEqual(player.actions_remaining, 1)
                self.assertEqual(game.turn_phase, TurnPhase.ACTIONS)
                self.assertEqual(game.turn_number, 4)

    def test_two_paid_action_automatic_handoff_is_certified_not_scored(self):
        game, original, raw_scores = _fixture(extra_action=False)
        seen = []

        def scores(board):
            seen.append(board.active_player)
            self.assertEqual(board.active_player, 0)
            return raw_scores(board)

        plan = _plan(game, original, scores)
        self.assertIsNotNone(plan)
        player = game.current_player
        self.assertEqual(player.actions_remaining, 2)
        pool = tuple(game.selected_map.bonus_marker_pool)
        for step in plan.steps:
            self.assertTrue(step_matches(game, step, _legal(game)))
            game.apply_ai_action(step.action_index)
            validate_game(game)
        self.assertEqual(player.paid_actions_spent_this_turn, 2)
        self.assertEqual(game.current_player_index, 1)
        self.assertEqual(game.turn_number, 5)
        self.assertEqual(tuple(game.selected_map.bonus_marker_pool), pool)
        self.assertEqual(game.current_player.paid_actions_spent_this_turn, 0)
        self.assertTrue(seen)
        self.assertEqual(set(seen), {0})

    def test_direct_book_claim_is_not_delayed_by_move_planner(self):
        game, original, scores = _fixture()
        for slot in range(len(game.selected_map.routes[0].posts)):
            _put(game, 0, slot)
        validate_game(game)
        claim = CODEC.encode(RouteInteraction(0, 3))
        self.assertIn(claim, _legal(game))
        self.assertIsNone(_plan(game, original, scores))

    def test_equal_actual_rival_sequence_is_not_a_strict_improvement(self):
        game, original, _ = _fixture()
        donor = _index(game, 3)
        target = 31
        holes = [_index(game, target, slot) for slot in (1, 2)]
        claim = CODEC.encode(RouteInteraction(target, 1))

        def scores(board):
            values = [0.0] * ACTION_SPACE_SIZE
            if board.turn_phase is TurnPhase.ACTIONS:
                desired = claim if board.current_player.paid_actions_spent_this_turn else original
            elif board.current_player.pieces_to_pickup:
                desired = donor
            else:
                desired = next(index for index in holes if index in _legal(board))
            for group in unmasked_action_groups(board, _legal(board)):
                if desired in group:
                    for index in group:
                        values[index] = 100.0
            return values

        self.assertIsNone(_plan(game, original, scores))

    def test_nonfinite_rival_q_values_cannot_prove_a_preference(self):
        game, original, scores = _fixture()
        legal = _legal(game)
        seen = []

        def invalid_rival(board):
            seen.append(board.turn_phase)
            values = scores(board)
            values[_legal(board)[0]] = float("nan")
            return values

        self.assertIsNone(
            select_route_plan(
                game,
                original,
                legal,
                unmasked_action_groups(game, legal),
                scores(game),
                invalid_rival,
            )
        )
        self.assertEqual(seen, [TurnPhase.MOVE_PIECES])

    def test_policy_mask_removes_destinations_and_fails_closed(self):
        game, original, scores = _fixture()

        def policy(board):
            legal = _legal(board)
            if board.turn_phase is TurnPhase.MOVE_PIECES:
                return ()
            return legal

        self.assertIsNone(_plan(game, original, scores, policy=policy))

    def test_queue_rejects_any_actor_phase_turn_paid_count_or_mask_mismatch(self):
        game, original, scores = _fixture()
        step = _plan(game, original, scores).steps[0]
        self.assertTrue(step_matches(game, step, _legal(game)))
        for wrong in (
            replace(step, actor=1),
            replace(step, turn_number=step.turn_number + 1),
            replace(step, turn_phase=TurnPhase.MOVE_PIECES),
            replace(step, paid_actions_spent_this_turn=1),
        ):
            self.assertFalse(step_matches(game, wrong, _legal(game)))
        self.assertFalse(step_matches(game, step, ()))
        game.apply_ai_action(step.action_index)
        self.assertFalse(step_matches(game, step, _legal(game)))

    def test_legacy_or_unproven_supply_never_scores_a_clone(self):
        game, original, scores = _fixture()
        del game.route_planning_standard_supply
        calls = []

        def scorer(board):
            calls.append(board)
            return scores(board)

        legal = _legal(game)
        plan = select_route_plan(
            game, original, legal, unmasked_action_groups(game, legal), scores(game), scorer
        )
        self.assertIsNone(plan)
        self.assertEqual(calls, [])

    def test_better_points_with_fewer_immediately_available_pieces_do_not_dominate(self):
        game, _, _ = _fixture()
        baseline, better = _outcome(game, 0), _outcome(game, 0)
        better = replace(
            better,
            score=better.score + 1,
            margin=better.margin + 1,
            stock=(better.stock[0] + 1, better.stock[1]),
            personal_supply=(better.personal_supply[0] - 1, better.personal_supply[1]),
        )
        self.assertFalse(_dominates(better, baseline))
        self.assertTrue(
            _dominates(replace(better, personal_supply=baseline.personal_supply), baseline)
        )

    def test_randomized_public_starter_locations_preserve_standard_supply_proof(self):
        game, original, scores = _fixture(randomized=True, missions=True)
        variant = deepcopy(game)
        variant.selected_map.bonus_marker_pool.reverse()
        first = _plan(game, original, scores)
        second = _plan(variant, original, scores)
        self.assertIsNotNone(first)
        self.assertEqual(first, second)

    def test_hidden_opponent_mission_used_marker_and_pool_order_invariance(self):
        game, original, scores = _fixture(missions=True)
        pool = game.selected_map.bonus_marker_pool
        for player in game.players[1:]:
            player.used_bonus_markers.append(BonusMarker(pool.pop(), player))
        alternative = deepcopy(game)
        left, right = alternative.players[1:]
        left.mission_card, right.mission_card = right.mission_card, left.mission_card
        pool = alternative.selected_map.bonus_marker_pool
        pool.reverse()
        # Preserve the same public counts and multiset, but change the
        # opponent's private used marker and hidden draw order.
        marker = left.used_bonus_markers[0]
        old = marker.type
        swap_slot = next(i for i, value in enumerate(pool) if value != old)
        marker.type, pool[swap_slot] = pool[swap_slot], old
        validate_game(game)
        validate_game(alternative)

        def run(board):
            observations = []

            def score(view):
                observations.append(
                    (
                        tuple(tuple(p.mission_card or ()) for p in view.players),
                        tuple(tuple(m.type for m in p.used_bonus_markers) for p in view.players),
                        tuple(view.selected_map.bonus_marker_pool),
                    )
                )
                return scores(view)

            legal = _legal(board)
            result = select_route_plan(
                board, original, legal, unmasked_action_groups(board, legal), scores(board), score
            )
            return result, observations

        first, first_seen = run(game)
        second, second_seen = run(alternative)
        self.assertIsNotNone(first)
        self.assertEqual(first, second)
        self.assertTrue(first_seen)
        self.assertEqual(first_seen, second_seen)
