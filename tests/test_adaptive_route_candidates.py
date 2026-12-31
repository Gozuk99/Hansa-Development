"""Non-vacuous engine checks for adaptive route-goal witnesses."""

from copy import deepcopy
from random import Random
from unittest import TestCase

import torch

from ai.observation_encoder import ObservationEncoder
from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import ACTION_SPACE_SIZE
from game.adaptive_route_candidates import (
    CandidateBudget,
    RouteGoal,
    generate_route_candidates,
    revalidate_route_goal,
)
from game.game_runner import create_headless_game, select_progress_action
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.route_planning import step_matches
from game.structured_actions import IncomeInteraction, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker
from training.self_play import apply_full_income_square_green_city_policy, training_action_mask


def raw_legal(game):
    return tuple(index for index, allowed in enumerate(game.ai_action_mask()) if allowed)


def training_legal(game):
    mask = training_action_mask(game, disable_move_action=False, restrict_fresh_opening=True)
    return tuple(mask.nonzero(as_tuple=False).flatten().tolist())


def full_income_legal(game):
    mask = training_action_mask(game, disable_move_action=False, restrict_fresh_opening=True)
    if apply_full_income_square_green_city_policy(game, mask):
        return ()
    return tuple(mask.nonzero(as_tuple=False).flatten().tolist())


def put(game, route_slot, post_slot=0, seat=0, shape="square"):
    player = game.players[seat]
    field = f"personal_supply_{shape}s"
    if not getattr(player, field):
        field = f"general_stock_{shape}s"
    assert getattr(player, field) > 0
    setattr(player, field, getattr(player, field) - 1)
    game.selected_map.routes[route_slot].posts[post_slot].claim(player, shape)


def fixture(map_num, count, *, blocked=False):
    game = create_headless_game(map_num, count, seed=124, use_mission_cards=map_num == 1)
    game.set_interactive_errors(False)
    game.turn_number, game.round_number = count + 1, 2
    donors, target, ability = {
        1: ((1, 3), 31, "Actions"),
        2: ((0, 6), 11, "Actions"),
        3: (((13, 18) if count == 3 else (18, 23)), (20 if count == 3 else 25), "Book"),
    }[map_num]
    if blocked:
        posts = game.selected_map.routes[target].posts
        for slot in range(len(posts)):
            put(game, target, slot, seat=int(slot == len(posts) - 1))
    else:
        for route in (*donors, target):
            put(game, route)
    validate_loaded_game(game)
    return game, target, ability


def hidden_pair(game):
    # Move one marker into the opponent's used supply, preserving inventory.
    opponent = game.players[1]
    opponent.used_bonus_markers.append(
        BonusMarker(game.selected_map.bonus_marker_pool.pop(), opponent)
    )
    second = deepcopy(game)
    pool = second.selected_map.bonus_marker_pool
    marker = second.players[1].used_bonus_markers[0]
    slot = next(index for index, type_ in enumerate(pool) if type_ != marker.type)
    marker.type, pool[slot] = pool[slot], marker.type
    pool.reverse()
    if second.use_mission_cards:
        second.players[1].mission_card, second.selected_map.mission_cards[0] = (
            second.selected_map.mission_cards[0],
            second.players[1].mission_card,
        )
    validate_loaded_game(game)
    validate_loaded_game(second)
    return game, second


class AdaptiveRouteCandidateTests(TestCase):
    def replay(self, game, candidate, policy=raw_legal):
        for index, binding in zip(candidate.steps, candidate.bindings, strict=True):
            self.assertEqual(index, binding.action_index)
            self.assertTrue(step_matches(game, binding, policy(game)))
            game.apply_ai_action(index)
            validate_game(game)

    def test_hidden_pairs_all_nine_cells_and_actual_move_claims(self):
        encoder = ObservationEncoder()
        for map_num in (1, 2, 3):
            for count in (3, 4, 5):
                with self.subTest(map=map_num, count=count):
                    game, target, ability = fixture(map_num, count)
                    original, alternative = hidden_pair(game)
                    self.assertTrue(
                        torch.equal(
                            encoder.build(original).features, encoder.build(alternative).features
                        )
                    )
                    self.assertEqual(raw_legal(original), raw_legal(alternative))
                    outputs = []
                    for board in (original, alternative):
                        before = encoder.build(board).features.clone()
                        budget = CandidateBudget()
                        candidates = generate_route_candidates(
                            board,
                            requested_routes=(target,),
                            requested_ability=ability,
                            legal_for_board=raw_legal,
                            budget=budget,
                        )
                        self.assertTrue(torch.equal(before, encoder.build(board).features))
                        self.assertTrue(
                            any(c.method == "move" and c.status == "certified" for c in candidates)
                        )
                        self.assertTrue(any(c.status == "partial-handoff" for c in candidates))
                        for candidate in candidates:
                            copy = deepcopy(board)
                            self.replay(copy, candidate)
                            if candidate.status == "certified":
                                self.assertEqual(candidate.paid_cost, 2)
                                self.assertEqual(candidate.pending_claim, 0)
                                self.assertEqual(sum(v > 0 for v in candidate.upgrades_delta), 1)
                        outputs.append((candidates, dict(budget.count)))
                    self.assertEqual(*outputs)

    def test_hidden_pairs_all_nine_blocked_upgrade_cells_stop_for_response(self):
        encoder = ObservationEncoder()
        for map_num in (1, 2, 3):
            for count in (3, 4, 5):
                with self.subTest(map=map_num, count=count):
                    game, target, ability = fixture(map_num, count, blocked=True)
                    original, alternative = hidden_pair(game)
                    self.assertTrue(
                        torch.equal(
                            encoder.build(original).features, encoder.build(alternative).features
                        )
                    )
                    outputs = [
                        generate_route_candidates(
                            board,
                            requested_routes=(target,),
                            requested_ability=ability,
                            legal_for_board=raw_legal,
                        )
                        for board in (original, alternative)
                    ]
                    self.assertEqual(*outputs)
                    self.assertTrue(outputs[0])
                    candidate = outputs[0][0]
                    self.assertEqual(candidate.status, "contingent-response")
                    self.assertEqual(len(candidate.steps), 1)
                    self.assertEqual(candidate.paid_cost, 1)
                    self.assertEqual(candidate.pending_claim, 1)
                    self.assertEqual(candidate.remaining, 0)
                    self.replay(original, candidate)
                    self.assertEqual(original.active_player, 1)
                    self.assertEqual(
                        revalidate_route_goal(original, candidate.goal, 0), ("interrupted", ())
                    )
                    self.assertFalse(
                        step_matches(original, candidate.bindings[0], raw_legal(original))
                    )
                    if map_num == 1 and count > 3:
                        self.assertIn(33, candidate.response_risk_routes)

    def test_fresh_prefix_handoff_never_claims_the_future(self):
        for map_num in (1, 2, 3):
            for count in (3, 4, 5):
                with self.subTest(map=map_num, count=count):
                    game = create_headless_game(map_num, count, seed=124)
                    game.set_interactive_errors(False)
                    candidates = generate_route_candidates(
                        game,
                        requested_ability="Actions",
                        legal_for_board=training_legal,
                    )
                    self.assertTrue(candidates)
                    for candidate in candidates:
                        self.assertEqual(candidate.status, "partial-handoff")
                        self.assertEqual(candidate.pending_claim, 1)
                        self.assertEqual(candidate.paid_cost, 2)
                        self.assertGreater(candidate.remaining, 0)
                        self.replay(deepcopy(game), candidate, training_legal)

    def test_deliberate_blockade_replans_after_actual_response_and_completes_goal(self):
        game = create_headless_game(1, 4, seed=124)
        game.set_interactive_errors(False)
        initial = generate_route_candidates(
            game, requested_routes=(31,), requested_ability="Actions"
        )[0]
        goal = initial.goal
        self.replay(game, initial)
        self.assertEqual(game.active_player, 1)
        self.assertEqual(revalidate_route_goal(game, goal, 0), ("interrupted", ()))
        self.assertIn(100, raw_legal(game))
        game.apply_ai_action(100)  # Opponent deliberately blocks the remaining post.
        rng = Random(124)
        while game.active_player != 0:
            legal = raw_legal(game)
            action = next(
                (
                    index
                    for index in legal
                    if isinstance(CODEC.decode(index), PostInteraction)
                    and game.post_context(CODEC.decode(index).post_slot)[1].owner is None
                    and game.post_context(CODEC.decode(index).post_slot)[0]
                    is not game.selected_map.routes[31]
                ),
                None,
            )
            game.apply_ai_action(
                action if action is not None else select_progress_action(game, legal, rng)
            )
            validate_game(game)
        status, candidates = revalidate_route_goal(game, goal, 0)
        self.assertEqual(status, "available")
        displacement = next(c for c in candidates if c.goal.route == 31 and c.method == "displace")
        self.assertEqual(displacement.steps, (100,))
        self.assertEqual(displacement.status, "contingent-response")
        self.replay(game, displacement)
        self.assertEqual(revalidate_route_goal(game, goal, 0), ("interrupted", ()))
        while game.active_player != 0:
            game.apply_ai_action(select_progress_action(game, raw_legal(game), rng))
            validate_game(game)
        status, candidates = revalidate_route_goal(game, goal, 0)
        self.assertEqual(status, "available")
        claim = next(c for c in candidates if c.goal.route == 31 and c.status == "certified")
        self.assertEqual(claim.steps, (goal.claim,))
        self.replay(game, claim)
        self.assertEqual(game.players[0].actions, 3)
        self.assertEqual(revalidate_route_goal(game, goal, 0), ("completed", ()))

    def test_income_scarcity_and_inherited_exact_full_income_filter(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        game.turn_number, game.round_number = 4, 2
        player = game.current_player
        for slot in (0, 1):
            put(game, 31, slot)
        player.general_stock_squares += player.personal_supply_squares
        player.general_stock_circles += player.personal_supply_circles
        player.personal_supply_squares = player.personal_supply_circles = 0
        # Leave fewer traders than Bank capacity, so the inherited policy
        # genuinely filters an otherwise legal merchant-omitting Income.
        for route_slot in range(len(game.selected_map.routes)):
            if player.general_stock_squares <= 1:
                break
            if route_slot != 31:
                put(game, route_slot)
        player.grant_actions(1)
        validate_loaded_game(game)
        raw_income = {
            index for index in raw_legal(game) if isinstance(CODEC.decode(index), IncomeInteraction)
        }
        filtered_income = {
            index
            for index in full_income_legal(game)
            if isinstance(CODEC.decode(index), IncomeInteraction)
        }
        self.assertTrue(filtered_income and raw_income - filtered_income)
        rejected = next(iter(raw_income - filtered_income))
        self.assertEqual(
            generate_route_candidates(
                game,
                requested_routes=(31,),
                requested_ability="Actions",
                preferred_action=rejected,
                legal_for_board=full_income_legal,
            ),
            (),
        )
        preferred = next(iter(filtered_income))
        candidates = generate_route_candidates(
            game,
            requested_routes=(31,),
            requested_ability="Actions",
            preferred_action=preferred,
            legal_for_board=full_income_legal,
        )
        candidate = next(c for c in candidates if c.status == "certified" and c.method == "income")
        self.assertEqual(candidate.method, "income")
        self.assertEqual(candidate.action, preferred)
        self.assertEqual(candidate.paid_cost, 3)
        self.replay(game, candidate, full_income_legal)
        self.assertEqual(game.players[0].actions, 3)

    def test_same_ability_alternate_route_and_maxed_goal(self):
        game = create_headless_game(2, 3, seed=124)
        game.set_interactive_errors(False)
        game.turn_number, game.round_number = 4, 2
        for slot in (0, 1):
            put(game, 12, slot)
        for slot in range(3):
            put(game, 11, slot, seat=1)
        validate_loaded_game(game)
        goal = RouteGoal(11, CODEC.encode(RouteInteraction(11, 4)), "Actions", target_track_index=1)
        status, proposals = revalidate_route_goal(game, goal, 0)
        self.assertEqual(status, "available")
        self.assertTrue(any(c.goal.route == 12 and c.status == "certified" for c in proposals))
        self.assertTrue(
            any(c.goal.route == 11 and c.status == "contingent-response" for c in proposals)
        )
        player = game.current_player
        for _ in range(5):
            player.perform_upgrade("Actions")
        player.start_turn()
        validate_loaded_game(game)
        self.assertEqual(revalidate_route_goal(game, goal, 0), ("completed", ()))
        untethered = RouteGoal(11, goal.claim, "Actions")
        self.assertEqual(revalidate_route_goal(game, untethered, 0), ("maxed", ()))

    def test_preferred_first_action_and_deterministic_exhaustion(self):
        game = create_headless_game(1, 3, seed=124)
        game.set_interactive_errors(False)
        preferred = 100
        self.assertIn(preferred, raw_legal(game))
        candidates = generate_route_candidates(
            game,
            requested_routes=(31,),
            requested_ability="Actions",
            preferred_action=preferred,
        )
        self.assertTrue(candidates)
        self.assertTrue(all(c.action == preferred for c in candidates))
        budget = CandidateBudget(max_clones=2, max_steps=1, max_nodes=1)
        partial = generate_route_candidates(
            game,
            requested_routes=(31,),
            requested_ability="Actions",
            budget=budget,
        )
        self.assertTrue(partial)
        self.assertTrue(all(c.status != "certified" for c in partial))
        self.assertLessEqual(budget.count["clones"], 2)
        self.assertLessEqual(budget.count["steps"], 1)
        self.assertLessEqual(budget.count["nodes"], 1)

    def test_maritime_shape_and_regional_move_constraints(self):
        maritime = create_headless_game(2, 3, seed=124)
        maritime.turn_number, maritime.round_number = 4, 2
        for route, post in ((0, 0), (6, 0), (1, 2)):
            put(maritime, route, post)
        validate_loaded_game(maritime)
        # Two square donors cannot fill the two required merchant posts.
        options = generate_route_candidates(maritime, requested_routes=(1,))
        self.assertFalse(any(candidate.method == "move" for candidate in options))

        for donors, expected in (((13, 18), False), ((4, 5), True)):
            britain = create_headless_game(3, 3, seed=124)
            britain.turn_number, britain.round_number = 4, 2
            for route in (*donors, 3):
                put(britain, route)
            validate_loaded_game(britain)
            options = generate_route_candidates(
                britain,
                requested_routes=(3,),
                requested_ability="Actions",
            )
            # England cannot Move into Wales; Wales-to-Wales is a real proof.
            moves = [candidate for candidate in options if candidate.method == "move"]
            self.assertEqual(bool(moves), expected)
            for candidate in moves:
                self.assertEqual(candidate.status, "certified")
                self.replay(deepcopy(britain), candidate)

    def test_unknown_supply_returns_no_speculative_candidates(self):
        game = create_headless_game(1, 3, seed=124)
        del game.route_planning_standard_supply
        self.assertEqual(generate_route_candidates(game, requested_ability="Actions"), ())
