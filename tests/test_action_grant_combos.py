"""Same-turn action marker chains use actual legal claims and conserve the marker."""

from copy import deepcopy
import pickle
from unittest import TestCase, mock

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_grant_combos import grant_combo_plan, possible_grant_combo
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.route_planning import _outcome, _step, step_matches
from game.strategic_coach import grant_plan
from game.structured_actions import RouteInteraction
from tests.test_marker_resolution import spend_fixture_piece
from tests.test_marker_workflow_serialization import grant_from_pool


def legal(game):
    return tuple(index for index, allowed in enumerate(game.ai_action_mask()) if allowed)


def apply(game, index):
    assert index in legal(game)
    game._apply_prevalidated_ai_action(index, game.ai_action_mask())
    validate_game(game)


def fixture(map_num=2, players=3, marker="3Actions"):
    game = create_headless_game(map_num, players, seed=144)
    actor = game.current_player
    for ability, count in (("Keys", 4), ("Actions", 5)):
        for _ in range(count):
            assert actor.perform_upgrade(ability)
    game.players[1].score = 15
    pairs = (
        (("Allenstein", "Thorn"), ("Krackau", "Breslau"))
        if map_num == 2
        else (("Carlisle", "Richmond"), ("Coventry", "Hereford"))
    )
    routes = [
        next(
            route
            for route in game.selected_map.routes
            if {c.name for c in route.cities} == set(pair)
        )
        for pair in pairs
    ]
    for route in routes:
        assert len(route.posts) == 3 and not route.bonus_marker and not route.permanent_bonus_marker
        for post in route.posts[:2]:
            spend_fixture_piece(actor, "square")
            post.claim(actor, "square")
        spend_fixture_piece(actor, "square")
        route.cities[1].update_next_open_office_ownership(game)
    while actor.actions_remaining > 1:
        actor.spend_action()
    marker_index = CODEC.encode(grant_from_pool(game, marker))
    validate_game(game)
    return game, routes, marker_index


class ActionGrantComboTests(TestCase):
    def test_two_distinct_claims_for_both_markers_across_maps_and_sizes(self):
        for map_num in (2, 3):
            for players in (3, 4, 5):
                for marker in ("3Actions", "4Actions"):
                    with self.subTest(map=map_num, players=players, marker=marker):
                        game, routes, marker_index = fixture(map_num, players, marker)
                        original = pickle.dumps(game)
                        self.assertIsNone(grant_plan(game, legal(game), None, legal))
                        proof = grant_combo_plan(game, legal(game), None, legal)
                        self.assertEqual(pickle.dumps(game), original)
                        self.assertIsNotNone(proof)
                        index, chain = proof
                        self.assertEqual(index, marker_index)
                        if (map_num, players, marker) == (3, 3, "4Actions"):
                            # Five paid actions permit a better certified single
                            # goal (+14 margin rather than the pair's +10).
                            self.assertEqual(len(chain.claims), 1)
                            self.assertEqual(chain.margin_delta, 14)
                            self.assertGreater(chain.paid, 1)
                            before = _outcome(game, 0)
                            for step in (_step(game, index), *chain.bindings):
                                self.assertTrue(step_matches(game, step, legal(game)))
                                apply(game, step.action_index)
                            self.assertEqual(_outcome(game, 0).margin - before.margin, 14)
                            continue
                        self.assertEqual(chain.paid, 4)
                        self.assertEqual(len(chain.claims), 2)
                        claimed_routes = {
                            game.selected_map.routes[CODEC.decode(a).route_slot]
                            for a in chain.claims
                        }
                        self.assertEqual(claimed_routes, set(routes))
                        old = _outcome(game, 0)
                        for step in (_step(game, index), *chain.bindings):
                            self.assertTrue(step_matches(game, step, legal(game)))
                            apply(game, step.action_index)
                        self.assertTrue(
                            all(
                                c.determine_controller() is game.players[0]
                                for r in routes
                                for c in r.cities
                            )
                        )
                        new = _outcome(game, 0)
                        self.assertEqual(new.score - old.score, chain.score_delta)
                        self.assertEqual(new.margin - old.margin, chain.margin_delta)
                        self.assertGreaterEqual(chain.score_delta, 10)

    def test_terminal_only_preview_does_not_commit_productive_nonterminal_chain(self):
        game, _, _ = fixture()
        self.assertIsNotNone(grant_combo_plan(game, legal(game), None, legal))
        self.assertIsNone(grant_combo_plan(game, legal(game), None, legal, only_terminal_win=True))

    def test_observer_safe_and_policy_mask_replayed(self):
        game, routes, marker = fixture()
        clone = deepcopy(game)
        clone.selected_map.bonus_marker_pool.reverse()
        self.assertEqual(
            grant_combo_plan(game, legal(game), None, legal),
            grant_combo_plan(clone, legal(clone), None, legal),
        )
        self.assertIsNone(
            grant_combo_plan(game, tuple(i for i in legal(game) if i != marker), None, legal)
        )
        # Mask out every claim on either near-ready route on ALL boards.
        target = {game.selected_map.routes.index(route) for route in routes}

        def masked(board):
            return tuple(
                i
                for i in legal(board)
                if not (
                    isinstance(CODEC.decode(i), RouteInteraction)
                    and CODEC.decode(i).route_slot in target
                )
            )

        self.assertIsNone(grant_combo_plan(game, masked(game), None, masked))

    def test_conserve_marker_for_blocked_route_insufficient_stock_or_no_extra_need(self):
        game, routes, _ = fixture()
        spend_fixture_piece(game.players[1], "square")
        routes[0].posts[-1].claim(game.players[1], "square")
        validate_game(game)
        self.assertFalse(possible_grant_combo(game))
        self.assertIsNone(grant_combo_plan(game, legal(game), None, legal))

        game, _, _ = fixture()
        actor = game.current_player
        actor.general_stock_squares += actor.personal_supply_squares - 1
        actor.personal_supply_squares = 1
        actor.general_stock_circles += actor.personal_supply_circles
        actor.personal_supply_circles = 0
        validate_game(game)
        self.assertIsNone(grant_combo_plan(game, legal(game), None, legal))

        game, _, _ = fixture()
        game.current_player.grant_actions(3)
        validate_game(game)
        self.assertFalse(possible_grant_combo(game))
        self.assertIsNone(grant_combo_plan(game, legal(game), None, legal))

    def test_preserve_ready_public_winning_claim(self):
        game, routes, _ = fixture()
        actor = game.current_player
        actor.score = 19
        route = routes[0]
        spend_fixture_piece(actor, "square")
        route.posts[-1].claim(actor, "square")
        validate_game(game)
        claim = CODEC.encode(RouteInteraction(game.selected_map.routes.index(route), 1))
        branch = deepcopy(game)
        apply(branch, claim)
        self.assertTrue(_outcome(branch, 0).won)
        self.assertIsNone(grant_combo_plan(game, legal(game), None, legal))

    def test_actual_collector_late_game_executes_entire_chain(self):
        import torch

        from ai.ai_model import HansaNNOutput
        from game.action_schema import ACTION_SPACE_SIZE
        from tests import test_self_play_training as fixtures
        from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig

        game, routes, marker = fixture()
        game.round_number = 12
        game.turn_number = 34
        validate_game(game)
        trainer = SelfPlayTrainer(
            model=fixtures.TinyDualHead(),
            config=TrainingConfig(
                seed=144, route_planning=True, max_actions=5, disable_move_action=False
            ),
        )
        scores = torch.zeros((1, ACTION_SPACE_SIZE))

        def prefer_other(values, indices, tier, equivalent_groups=None, semantic_q_scores=None):
            groups = equivalent_groups or tuple((i,) for i in indices)
            choice = next((index for index in indices if index != marker), indices[0])
            group = next(g for g in groups if choice in g)
            return ActionSelection(choice, False, 1, len(groups), group, (0.0,) * len(groups))

        with (
            mock.patch("training.self_play.load_game", return_value=game),
            mock.patch.object(
                trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
            ),
            mock.patch.object(trainer, "_select_action", side_effect=prefer_other),
        ):
            result = trainer.collect_game(
                fixtures.STATE, evaluation=True, capture_action_limit=True
            )
        self.assertEqual(result.route_plans_converted, 1)
        self.assertEqual(result.strategic_grant_plans, 1)
        self.assertEqual(result.route_plan_interactions, 5)
        self.assertEqual(result.route_plans_aborted, 0)
        self.assertTrue(
            all(c.determine_controller() is game.players[0] for r in routes for c in r.cities)
        )
