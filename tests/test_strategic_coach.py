"""Engine verification for strategic choice and action-grant helpers."""

from copy import deepcopy
import pickle
from unittest import TestCase

from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.route_planning import step_matches
from game.action_schema import ACTION_SPACE_SIZE
from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.structured_actions import PostInteraction, PieceShape, RouteInteraction
from map_data.map_attributes import BonusMarker
from game.strategic_coach import (
    strategic_goal_candidates as candidates,
    action_route,
    displacement_response,
    grant_plan,
    recovery_plan,
)
from game.adaptive_goals import select_teacher_goal, adaptive_goal_candidates


def legal(g):
    return tuple(i for i, a in enumerate(g.ai_action_mask()) if a)


def apply(g, a):
    assert a in legal(g)
    g._apply_prevalidated_ai_action(a, g.ai_action_mask())
    validate_game(g)


q = [0.0] * ACTION_SPACE_SIZE


def blocked_board(ps, own=False):
    g = create_headless_game(1, 3, seed=431)
    p = g.current_player
    r = g.players[1]
    route = next(rte for rte in g.selected_map.routes if action_route(rte))
    for post in route.posts[:2]:
        who = p if own else r
        who.personal_supply_squares -= 1
        post.claim(who, "square")
    if own:
        r.personal_supply_circles -= 1
        route.posts[-1].claim(r, "circle")
        p.general_stock_squares += p.personal_supply_squares - 1
        p.personal_supply_squares = 1
        p.general_stock_circles += p.personal_supply_circles
        p.personal_supply_circles = 0
        g.round_number = 2
        g.turn_number = 4
    else:
        r.general_stock_squares += r.personal_supply_squares - (ps - 1)
        r.personal_supply_squares = ps - 1
    validate_game(g)
    return g


class StrategicCoachTests(TestCase):
    def test_openings_respect_mask_and_hidden_information(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                g = create_headless_game(m, n, seed=512, use_mission_cards=m == 1)
                v = deepcopy(g)
                v.selected_map.bonus_marker_pool.reverse()
                if m == 1:
                    v.players[1].mission_card, v.players[2].mission_card = (
                        v.players[2].mission_card,
                        v.players[1].mission_card,
                    )
                original = pickle.dumps(g)
                l = legal(g)
                cs = candidates(g, l, q)
                assert cs and all(c.action_index in l for c in cs)
                assert legal(v) == l and cs == candidates(v, l, q)
                assert original == pickle.dumps(g)

    def test_block_shape_and_reserve(self):
        for ps in (1, 2, 3):
            g = blocked_board(ps)
            cs = candidates(g, legal(g), None)
            blocks = [c for c in cs if c.kind == "Deny"]
            assert len(blocks) == (2 if ps == 1 else 1 if ps == 2 else 0)
            if ps == 1:
                assert CODEC.decode(cs[0].action_index).shape == PieceShape.TRADER
            if ps == 2:
                assert CODEC.decode(cs[0].action_index).shape == PieceShape.MERCHANT
            for b in blocks:
                apply(deepcopy(g), b.action_index)
        g = blocked_board(2, True)
        reserve = next(c for c in candidates(g, legal(g), None) if c.kind == "Reserve")
        apply(g, reserve.action_index)

    def test_real_displacement_responses(self):
        for m in (1, 2):
            g = create_headless_game(m, 3, seed=431)
            p = g.current_player
            r = g.players[1]
            target = next(
                rte for rte in g.selected_map.routes if action_route(rte) and len(rte.posts) == 3
            )
            adjacent = next(
                rte
                for c in target.cities
                for rte in c.routes
                if rte is not target
                and rte.region is None
                and all(t.required_shape in (None, "square") for t in rte.posts)
            )
            r.personal_supply_squares -= 2
            target.posts[0].claim(r, "square")
            adjacent.posts[0].claim(r, "square")
            validate_game(g)
            a = next(
                i
                for i in legal(g)
                if isinstance(CODEC.decode(i), PostInteraction)
                and CODEC.decode(i).shape == PieceShape.TRADER
                and g.post_context(CODEC.decode(i).post_slot)[1] is adjacent.posts[0]
            )
            apply(g, a)
            for step in range(2):
                original = pickle.dumps(g)
                response = displacement_response(g, legal(g), None)
                assert (
                    response is not None
                    and g.post_context(CODEC.decode(response).post_slot)[0] is target
                )
                assert original == pickle.dumps(g)
                apply(g, response)
            assert all(t.owner is r for t in target.posts)

    def test_action_marker_without_scoring_delta(self):
        for m in (1, 2, 3):
            g = create_headless_game(m, 3, seed=144)
            p = g.current_player
            pool = g.selected_map.bonus_marker_pool
            for name in ("PlaceAdjacent", "SwapOffice"):
                pool.remove(name)
                p.bonus_markers.append(BonusMarker(name, p))
            r = next(
                r
                for r in g.selected_map.routes
                if not r.bonus_marker
                and not r.permanent_bonus_marker
                and len(r.posts) == 3
                and r.region is None
                and all(t.required_shape in (None, "square") for t in r.posts)
                and not any(c.upgrade_city_type for c in r.cities)
            )
            pool.remove("4Actions")
            r.assign_map_new_bonus_marker("4Actions")
            for t in r.posts:
                p.personal_supply_squares -= 1
                t.claim(p, "square")
            g.round_number = 2
            g.turn_number = 4
            validate_game(g)
            claim = CODEC.encode(RouteInteraction(g.selected_map.routes.index(r), 0))
            assert g.get_bonus_marker_points(3) == g.get_bonus_marker_points(2)
            assert not any(x.claim_index == claim for x in adaptive_goal_candidates(g, legal(g)))
            cand = next(x for x in candidates(g, legal(g), None) if x.claim_index == claim)
            assert (
                cand.ready
                and select_teacher_goal(g, legal(g), legal_for_board=legal, candidates=(cand,))
                is not None
            )
            apply(g, claim)
            assert any(b.type == "4Actions" for b in p.bonus_markers)

    def test_productive_grant_or_hold(self):
        for m in (1, 2, 3):
            g = create_headless_game(m, 3, seed=144)
            p = g.current_player
            g.selected_map.bonus_marker_pool.remove("4Actions")
            p.bonus_markers.append(BonusMarker("4Actions", p))
            g.round_number = 2
            g.turn_number = 4
            validate_game(g)
            original = pickle.dumps(g)
            idx, proof = grant_plan(g, legal(g), q, legal)
            assert original == pickle.dumps(g)
            before = p.paid_actions_spent_this_turn
            cap = p.actions
            offices = sum(o.controller is p for c in g.selected_map.cities for o in c.offices)
            markers = len(p.bonus_markers) + len(p.used_bonus_markers)
            apply(g, idx)
            for a in proof.steps:
                apply(g, a)
            assert p.paid_actions_spent_this_turn - before >= 4
            assert (
                p.actions > cap
                or sum(o.controller is p for c in g.selected_map.cities for o in c.offices)
                > offices
                or len(p.bonus_markers) + len(p.used_bonus_markers) > markers
            )
        g = create_headless_game(1, 3, seed=144)
        p = g.current_player
        g.selected_map.bonus_marker_pool.remove("4Actions")
        p.bonus_markers.append(BonusMarker("4Actions", p))
        p.general_stock_squares += p.personal_supply_squares
        p.personal_supply_squares = 0
        p.general_stock_circles += p.personal_supply_circles
        p.personal_supply_circles = 0
        g.round_number = 2
        g.turn_number = 4
        validate_game(g)
        assert grant_plan(g, legal(g), q, legal) is None

    def test_no_stock_move_claim_all_maps_and_sizes(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                g = create_headless_game(m, n, seed=712, use_mission_cards=m == 1)
                p = g.current_player
                assert recovery_plan(g, legal) is None
                choices = [
                    r
                    for r in g.selected_map.routes
                    if r.region is None
                    and len(r.posts) in (2, 3)
                    and not r.permanent_bonus_marker
                    and all(t.required_shape in (None, "square") for t in r.posts)
                    and any(
                        c.has_empty_office()
                        and p.player_can_claim_office(c.get_next_open_office_color())
                        and c.get_next_open_office_shape() == "square"
                        for c in r.cities
                    )
                ]
                target = choices[0]
                posts = [
                    t
                    for r in g.selected_map.routes
                    if r is not target and r.region is None
                    for t in r.posts
                    if t.required_shape in (None, "square")
                ]
                p.general_stock_squares += p.personal_supply_squares
                p.personal_supply_squares = 0
                p.general_stock_circles += p.personal_supply_circles
                p.personal_supply_circles = 0
                if len(target.posts) == 3:
                    p.general_stock_squares -= 1
                    target.posts[0].claim(p, "square")
                for t in posts[: p.general_stock_squares]:
                    t.claim(p, "square")
                    p.general_stock_squares -= 1
                for t in posts:
                    if p.general_stock_circles == 0:
                        break
                    if t.owner is None and t.required_shape in (None, "circle"):
                        t.claim(p, "circle")
                        p.general_stock_circles -= 1
                assert p.general_stock_circles == p.general_stock_squares == 0
                g.round_number = 2
                g.turn_number = n + 1
                validate_game(g)
                original = pickle.dumps(g)
                proof = recovery_plan(g, legal)
                assert (
                    proof is not None
                    and pickle.dumps(g) == original
                    and proof.status == "certified"
                )
                hidden = deepcopy(g)
                hidden.selected_map.bonus_marker_pool.reverse()
                if m == 1:
                    hidden.players[1].mission_card, hidden.players[2].mission_card = (
                        hidden.players[2].mission_card,
                        hidden.players[1].mission_card,
                    )
                assert recovery_plan(hidden, legal) == proof

                old_score = p.score
                old_offices = sum(
                    o.controller is p for c in g.selected_map.cities for o in c.offices
                )
                old_markers = len(p.bonus_markers)
                up = (p.actions_index, p.book, p.bank, p.privilege, p.keys_index)
                for binding in proof.bindings:
                    assert step_matches(g, binding, legal(g))
                    apply(g, binding.action_index)
                assert (
                    p.score > old_score
                    or sum(o.controller is p for c in g.selected_map.cities for o in c.offices)
                    > old_offices
                    or len(p.bonus_markers) > old_markers
                    or up != (p.actions_index, p.book, p.bank, p.privilege, p.keys_index)
                )

    def test_collector_queues_recovery_and_preserves_epsilon(self):
        from unittest import mock
        import torch
        from ai.ai_model import HansaNNOutput
        from tests import test_self_play_training as fixtures
        from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig
        from tests.test_route_planning_trainer import route_fixture

        g = route_fixture()
        p = g.current_player
        target = g.selected_map.routes[31]
        for shape in ("square", "circle"):
            personal = f"personal_supply_{shape}s"
            general = f"general_stock_{shape}s"
            count = getattr(p, personal) + getattr(p, general)
            setattr(p, personal, 0)
            setattr(p, general, 0)
            posts = [
                t
                for route in g.selected_map.routes
                if route is not target
                for t in route.posts
                if t.owner is None and t.required_shape in (None, shape)
            ]
            for post in posts[:count]:
                post.claim(p, shape)
        validate_game(g)
        proof = recovery_plan(g, legal, q)
        self.assertIsNotNone(proof)
        self.assertGreaterEqual(proof.paid, 2)
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        trainer = SelfPlayTrainer(
            model=fixtures.TinyDualHead(),
            config=TrainingConfig(
                route_planning=True, max_actions=len(proof.bindings), disable_move_action=False
            ),
        )
        calls = []

        def ordinary(_scores, indices, _tier, groups=None, semantic_q_scores=None):
            group = groups[0]
            calls.append(group[0])
            return ActionSelection(group[0], False, 1, len(groups), group, (0.0,) * len(groups))

        with (
            mock.patch("training.self_play.load_game", return_value=deepcopy(g)),
            mock.patch.object(
                trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
            ),
            mock.patch.object(trainer, "_select_action", side_effect=ordinary),
        ):
            result = trainer.collect_game(
                fixtures.STATE, evaluation=True, capture_action_limit=True
            )
        self.assertEqual(result.strategic_recovery_plans, 1)
        self.assertEqual(result.route_plans_committed, 1)
        self.assertEqual(result.route_plans_converted, 1)
        self.assertEqual(result.route_plans_aborted, 0)
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(row.route_planned for row in result.decisions))
        self.assertTrue(
            all(not row.used_epsilon and row.model_rank == 0 for row in result.decisions)
        )

        # The same state must not invoke the fallback for an exploratory choice.
        trainer.config = TrainingConfig(
            route_planning=True, max_actions=1, disable_move_action=False
        )

        def explore(_scores, indices, _tier, groups=None, semantic_q_scores=None):
            group = groups[0]
            return ActionSelection(group[0], True, 1, len(groups), group, (0.0,) * len(groups))

        with (
            mock.patch("training.self_play.load_game", return_value=deepcopy(g)),
            mock.patch.object(
                trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
            ),
            mock.patch.object(trainer, "_select_action", side_effect=explore),
            mock.patch("training.self_play.recovery_plan") as recovery,
        ):
            outcome = trainer.collect_game(
                fixtures.STATE, evaluation=True, capture_action_limit=True
            )
        recovery.assert_not_called()
        self.assertEqual(outcome.strategic_recovery_plans, 0)
