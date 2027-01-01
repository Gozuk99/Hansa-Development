"""Prove real held Move3 combinations through public engine actions and collector."""

from copy import deepcopy
import pickle
from unittest import TestCase, mock

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import ACTION_SPACE_SIZE
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.move3_planning import MOVE3, _clear_route, _proofs, productive_move3_plan
from game.route_planning import _observer_clone, _observer_knowledge, step_matches
from game.strategic_coach import action_route
from game.structured_actions import PostInteraction, RouteInteraction
from map_data.constants import DARK_GREEN
from tests.test_marker_resolution import spend_fixture_piece
from tests.test_marker_workflow_serialization import grant_from_pool
from tests.test_strategic_coach import apply, legal, q


def fixture(map_num, players=3, *, donors=True, region_offices=True, one_blocker=False):
    game = create_headless_game(map_num, players, seed=144)
    p, rival1, rival2 = game.players[:3]
    route = next(
        r
        for r in game.selected_map.routes
        if action_route(r) and r.region is None and len(r.posts) == (3 if map_num == 2 else 4)
    )
    enemies = (rival1,) if one_blocker else (rival1, rival2)
    for post in route.posts[: -len(enemies)]:
        spend_fixture_piece(p, "square")
        post.claim(p, "square")
    for post, owner in zip(route.posts[-len(enemies) :], enemies, strict=True):
        spend_fixture_piece(owner, "square")
        post.claim(owner, "square")
    if donors:
        candidates = [
            post
            for rr in game.selected_map.routes
            if rr is not route
            and rr.region is None
            and not rr.permanent_bonus_marker
            and not rr.bonus_marker
            and not any(post.required_shape for post in rr.posts)
            for post in rr.posts
            if post.region == route.posts[0].region
        ]
        for post in candidates[:2]:
            spend_fixture_piece(p, "square")
            post.claim(p, "square")
    if map_num == 3 and region_offices:
        # Already-established regional control avoids a different,
        # legitimately valuable first regional office dominating the upgrade.
        for region in ("Wales", "Scotland") if players > 3 else ("Wales",):
            city = next(
                c
                for c in game.selected_map.regional_scoring_cities(region)
                if c not in route.cities
                and c.has_empty_office()
                and c.get_next_open_office_shape() == "square"
                and p.player_can_claim_office(c.get_next_open_office_color())
            )
            spend_fixture_piece(p, "square")
            city.update_next_open_office_ownership(game)
    keep = 1 if one_blocker else 0
    p.general_stock_squares += p.personal_supply_squares - keep
    p.personal_supply_squares = keep
    p.general_stock_circles += p.personal_supply_circles
    p.personal_supply_circles = 0
    grant_from_pool(game, "Move3")
    validate_game(game)
    ri = game.selected_map.routes.index(route)
    claim = CODEC.encode(
        next(
            RouteInteraction(ri, 3 + 2 * i + city.upgrade_city_type.index("Actions"))
            for i, city in enumerate(route.cities)
            if "Actions" in city.upgrade_city_type
        )
    )
    return game, route, claim


class Move3PlanningTests(TestCase):
    def test_actual_two_action_upgrade_all_six_variants(self):
        for m in (2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, route, claim = fixture(m, n)
                    actor = game.current_player
                    original = pickle.dumps(game)
                    proof = productive_move3_plan(game, legal(game), q, legal)
                    self.assertIsNotNone(proof)
                    self.assertEqual(original, pickle.dumps(game))
                    hidden_permutation = deepcopy(game)
                    hidden_permutation.selected_map.bonus_marker_pool.reverse()
                    self.assertEqual(
                        proof,
                        productive_move3_plan(
                            hidden_permutation, legal(hidden_permutation), q, legal
                        ),
                    )
                    self.assertEqual(proof[0].action_index, MOVE3)
                    self.assertEqual(proof[-1].action_index, claim)
                    for step in proof:
                        self.assertTrue(step_matches(game, step, legal(game)))
                        apply(game, step.action_index)
                    self.assertEqual(actor.actions, 3)
                    self.assertEqual(actor.paid_actions_spent_this_turn, 2)
                    self.assertTrue(all(post.owner is None for post in route.posts))
                    self.assertFalse(any(marker.type == "Move3" for marker in actor.bonus_markers))

    def test_one_blocker_place_claim_without_donors(self):
        for m in (2, 3):
            game, route, claim = fixture(m, donors=False, one_blocker=True)
            p = game.current_player
            proof = productive_move3_plan(game, legal(game), q, legal)
            self.assertIsNotNone(proof)
            self.assertEqual(proof[-1].action_index, claim)
            for step in proof:
                apply(game, step.action_index)
            self.assertEqual(p.paid_actions_spent_this_turn, 2)
            self.assertEqual(p.actions, 3)

    def test_conserves_if_insufficient_actions_or_no_movable_supply(self):
        game, _, _ = fixture(2)
        game.current_player.spend_action()
        self.assertIsNone(productive_move3_plan(game, legal(game), q, legal))
        game, _, _ = fixture(2, donors=False)
        self.assertIsNone(productive_move3_plan(game, legal(game), q, legal))
        self.assertIn(MOVE3, legal(game))

    def test_conserves_if_only_legal_policy_destinations_would_help_rival(self):
        game, target, _ = fixture(2)
        candidates_seen = []

        def risky_destinations(board):
            indices = legal(board)
            if not board.waiting_for_bm_move3 or board.current_player.pieces_to_pickup:
                return indices
            if not board.current_player.holding_pieces:
                return indices
            result = tuple(
                index
                for index in indices
                if isinstance(CODEC.decode(index), PostInteraction)
                and action_route(board.post_context(CODEC.decode(index).post_slot)[0])
                and board.post_context(CODEC.decode(index).post_slot)[0]
                is not board.selected_map.routes[game.selected_map.routes.index(target)]
            )
            candidates_seen.extend(result)
            return result

        original = pickle.dumps(game)
        self.assertIsNone(productive_move3_plan(game, legal(game), q, risky_destinations))
        self.assertTrue(candidates_seen)  # Engine-legal, but not strategically safe.
        self.assertEqual(original, pickle.dumps(game))
        self.assertIn(MOVE3, legal(game))

    def test_conserves_if_all_marker_destinations_masked(self):
        game, _, _ = fixture(3)
        original = pickle.dumps(game)

        def unavailable(board):
            if board.waiting_for_bm_move3 and not board.current_player.pieces_to_pickup:
                return ()
            return legal(board)

        self.assertIsNone(productive_move3_plan(game, legal(game), q, unavailable))
        self.assertEqual(original, pickle.dumps(game))

    def test_does_not_spend_marker_instead_of_readily_available_win(self):
        game, target, _ = fixture(2)
        p = game.current_player
        route = next(
            r
            for r in game.selected_map.routes
            if r is not target
            and not r.bonus_marker
            and not r.permanent_bonus_marker
            and r.region is None
            and all(post.owner in (None, p) for post in r.posts)
            and any(post.owner is p for post in r.posts)
            and all(post.required_shape in (None, "square") for post in r.posts)
        )
        for post in route.posts:
            if post.owner is None:
                spend_fixture_piece(p, "square")
                post.claim(p, "square")
        city = next(
            c
            for c in route.cities
            if c.has_empty_office()
            and c.get_next_open_office_shape() == "square"
            and p.player_can_claim_office(c.get_next_open_office_color())
        )
        spend_fixture_piece(p, "square")
        city.update_next_open_office_ownership(game)
        p.score = 19
        validate_game(game)
        claim = CODEC.encode(RouteInteraction(game.selected_map.routes.index(route), 0))
        self.assertIn(claim, legal(game))
        copy = deepcopy(game)
        apply(copy, claim)
        self.assertTrue(copy.game_end)
        self.assertEqual(copy.end_the_game(), [copy.players[0]])
        self.assertIsNone(productive_move3_plan(game, legal(game), q, legal))

    def test_prefers_profitable_ordinary_office_when_marker_combo_is_legal(self):
        for m in (2, 3):
            game, target, claim = fixture(m)
            p = game.current_player
            for _ in range(4):
                p.perform_upgrade("Keys")
            p.general_stock_squares += p.personal_supply_squares
            p.personal_supply_squares = 0
            route = next(
                r
                for r in game.selected_map.routes
                if r is not target
                and not r.bonus_marker
                and not r.permanent_bonus_marker
                and r.region is None
                and all(
                    post.owner is None and post.required_shape in (None, "square")
                    for post in r.posts
                )
                and all(
                    city.color != DARK_GREEN
                    and city.has_empty_office()
                    and city.get_next_open_office_shape() == "square"
                    and p.player_can_claim_office(city.get_next_open_office_color())
                    for city in r.cities
                )
            )
            for post in route.posts:
                spend_fixture_piece(p, "square")
                post.claim(p, "square")
            spend_fixture_piece(p, "square")
            route.cities[1].update_next_open_office_ownership(game)
            validate_game(game)

            # Verify that the rejected option genuinely could complete the
            # Actions claim, and the competing ready office gains real points.
            route_slot = game.selected_map.routes.index(target)
            base = _observer_clone(game, 0, _observer_knowledge(game, 0))
            cleared, _ = _clear_route(base, 0, route_slot, legal)
            self.assertIn(
                claim,
                [proof.goal.claim for proof in _proofs(cleared, route_slot, q, legal)],
            )
            board = deepcopy(game)
            before = sum(board.projected_score_breakdown(board.current_player).values())
            index = CODEC.encode(RouteInteraction(game.selected_map.routes.index(route), 1))
            apply(board, index)
            after = sum(board.projected_score_breakdown(board.current_player).values())
            self.assertGreaterEqual(after - before, 7)
            self.assertFalse(board.game_end)
            self.assertIsNone(productive_move3_plan(game, legal(game), q, legal))
            self.assertIn(MOVE3, legal(game))

    def test_terminal_only_does_not_preempt_with_an_ordinary_move3_plan(self):
        game, _, _ = fixture(2)
        grant_from_pool(game, "3Actions")
        validate_game(game)
        self.assertIsNotNone(productive_move3_plan(game, legal(game), q, legal))
        self.assertIsNone(
            productive_move3_plan(game, legal(game), q, legal, only_terminal_win=True)
        )

    def test_actual_collector_prioritizes_terminal_move3_over_productive_grant(self):
        import torch

        from ai.ai_model import HansaNNOutput
        from game.action_grant_combos import grant_combo_plan
        from tests import test_self_play_training as fixtures
        from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig

        game = create_headless_game(3, 3, seed=144)
        p, rival1, rival2 = game.players
        target = next(
            r
            for r in game.selected_map.routes
            if {c.name for c in r.cities} == {"Chester", "Hereford"}
        )
        for post, owner in zip(target.posts, (p, p, rival1, rival2), strict=True):
            spend_fixture_piece(owner, "square")
            post.claim(owner, "square")
        city = next(
            c
            for c in target.cities
            if c.has_empty_office()
            and c.get_next_open_office_shape() == "square"
            and p.player_can_claim_office(c.get_next_open_office_color())
        )
        spend_fixture_piece(p, "square")
        city.update_next_open_office_ownership(game)
        # Two profitable but nonterminal Place–Claim goals.
        ordinary_routes = [
            next(
                route
                for route in game.selected_map.routes
                if {city.name for city in route.cities} == pair
            )
            for pair in ({"Carlisle", "Richmond"}, {"Newcastle", "Durham"})
        ]
        for route in ordinary_routes:
            for post in route.posts[:-1]:
                spend_fixture_piece(p, "square")
                post.claim(p, "square")
        # Keep the two normal Move donors on separate safe routes, so neither
        # donor is a ready or nearly-ready ordinary claim.
        donors = [
            route.posts[0]
            for route in game.selected_map.routes
            if route is not target
            and route not in ordinary_routes
            and not route.bonus_marker
            and not route.permanent_bonus_marker
            and route.region is None
            and len(route.posts) >= 3
            and not any(post.required_shape for post in route.posts)
            and route.posts[0].region == target.posts[0].region
        ]
        for post in donors[:2]:
            spend_fixture_piece(p, "square")
            post.claim(p, "square")
        p.general_stock_squares += p.personal_supply_squares - 2
        p.personal_supply_squares = 2
        p.score = 19
        grant_from_pool(game, "Move3")
        grant_from_pool(game, "3Actions")
        validate_game(game)

        # Establish that grant-first really would commit an attractive
        # sequence, not merely that both markers happen to be held.
        grant = grant_combo_plan(game, legal(game), q, legal)
        self.assertIsNotNone(grant)
        board = deepcopy(game)
        apply(board, grant[0])
        for step in grant[1].bindings:
            apply(board, step.action_index)
        self.assertFalse(board.game_end)
        self.assertEqual(board.players[0].score, 19)
        self.assertEqual(board.players[0].actions_remaining, 1)
        self.assertGreater(grant[1].margin_delta, 0)

        winning = productive_move3_plan(game, legal(game), q, legal, only_terminal_win=True)
        self.assertIsNotNone(winning)
        board = deepcopy(game)
        for step in winning:
            self.assertTrue(step_matches(board, step, legal(board)))
            apply(board, step.action_index)
        self.assertTrue(board.game_end)
        self.assertEqual(board.players[0].score, 20)
        self.assertEqual(board.end_the_game(), [board.players[0]])
        self.assertTrue(any(marker.type == "3Actions" for marker in board.players[0].bonus_markers))

        trainer = SelfPlayTrainer(
            model=fixtures.TinyDualHead(),
            config=TrainingConfig(
                route_planning=True, max_actions=len(winning), disable_move_action=False
            ),
        )
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        calls = []

        def choose(_scores, indices, _tier, groups=None, semantic_q_scores=None):
            group = groups[0]
            calls.append(group[0])
            return ActionSelection(group[0], False, 1, len(groups), group, (0.0,) * len(groups))

        with (
            mock.patch("training.self_play.load_game", return_value=deepcopy(game)),
            mock.patch.object(
                trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
            ),
            mock.patch.object(trainer, "_select_action", side_effect=choose),
            mock.patch.object(trainer.optimizer, "step") as optimizer_step,
        ):
            result = trainer.collect_game(
                fixtures.STATE, evaluation=True, capture_action_limit=True
            )
        optimizer_step.assert_not_called()
        self.assertEqual(len(calls), 1)
        self.assertTrue(result.completed)
        self.assertEqual(result.winner_indices, (0,))
        self.assertEqual(result.spent_action_count, 2)
        self.assertEqual(result.route_plans_committed, 1)
        self.assertEqual(result.route_plans_converted, 1)
        self.assertEqual(result.strategic_grant_plans, 0)
        self.assertEqual(result.action_trace, tuple(step.action_index for step in winning))
        self.assertTrue(all(row.route_planned for row in result.decisions))

    def test_actual_collector_commits_and_never_overrides_epsilon(self):
        import torch

        from ai.ai_model import HansaNNOutput
        from tests import test_self_play_training as fixtures
        from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig

        game, _, claim = fixture(2)
        proof = productive_move3_plan(game, legal(game), q, legal)
        self.assertIsNotNone(proof)
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        for epsilon in (False, True):
            trainer = SelfPlayTrainer(
                model=fixtures.TinyDualHead(),
                config=TrainingConfig(
                    route_planning=True,
                    max_actions=1 if epsilon else len(proof),
                    disable_move_action=False,
                ),
            )
            calls = []

            def choose(_scores, indices, _tier, groups=None, semantic_q_scores=None):
                group = groups[0]
                calls.append(group[0])
                return ActionSelection(
                    group[0], epsilon, 1, len(groups), group, (0.0,) * len(groups)
                )

            with (
                mock.patch("training.self_play.load_game", return_value=deepcopy(game)),
                mock.patch.object(
                    trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
                ),
                mock.patch.object(trainer, "_select_action", side_effect=choose),
                mock.patch.object(trainer.optimizer, "step") as optimizer_step,
            ):
                result = trainer.collect_game(
                    fixtures.STATE, evaluation=True, capture_action_limit=True
                )
            optimizer_step.assert_not_called()
            self.assertEqual(len(calls), 1)
            self.assertEqual(result.route_plans_committed, int(not epsilon))
            self.assertEqual(result.route_plans_converted, int(not epsilon))
            self.assertEqual(result.route_plans_aborted, 0)
            if not epsilon:
                self.assertEqual(result.action_trace[0], MOVE3)
                self.assertEqual(result.action_trace[-1], claim)
                self.assertTrue(all(row.route_planned for row in result.decisions))
            else:
                self.assertFalse(any(row.route_planned for row in result.decisions))
