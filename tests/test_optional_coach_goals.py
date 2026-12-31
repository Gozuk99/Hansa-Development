"""Coach coverage for real prestige, mission and extra-action-tile choices."""

from copy import deepcopy
from unittest import TestCase

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_PAYMENT_TYPES
from game.adaptive_goals import (
    adaptive_goal_candidates,
    select_teacher_goal,
    _public_payback_horizon,
)
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.structured_actions import BonusMarkerInteraction, RouteInteraction, PostInteraction
from game.tile_planning import ACTION_TILE, action_tile_savings, choose_action_tile_payment
from tests.test_marker_resolution import spend_fixture_piece
from tests.test_marker_workflow_serialization import grant_from_pool
from tests.test_strategic_coach import apply, legal, q


class OptionalCoachGoalsTests(TestCase):
    def test_prestige_is_a_real_option_and_sole_merchant_matters_early(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game = create_headless_game(m, n, seed=712)
                    player = game.current_player
                    idx, route = next(
                        (i, r)
                        for i, r in enumerate(game.selected_map.routes)
                        if any("SpecialPrestigePoints" in c.upgrade_city_type for c in r.cities)
                    )
                    for j, post in enumerate(route.posts):
                        shape = post.required_shape or ("circle" if j == 0 else "square")
                        spend_fixture_piece(player, shape)
                        post.claim(player, shape)
                    validate_game(game)
                    early = adaptive_goal_candidates(game, legal(game))
                    prestige = next(x for x in early if x.kind == "Prestige" and x.ready)
                    ordinary = next(
                        x for x in early if x.kind == "Office" and x.route == idx and x.ready
                    )
                    self.assertLess(prestige.priority, ordinary.priority)
                    game.players[1].score = 15
                    late = adaptive_goal_candidates(game, legal(game))
                    item = next(x for x in late if x.kind == "Prestige" and x.ready)
                    self.assertGreater(item.priority, prestige.priority)
                    proof = select_teacher_goal(game, legal(game), candidates=(item,))
                    self.assertIsNotNone(proof)
                    before = game.projected_scores()[0]
                    apply(game, item.action_index)
                    self.assertEqual(game.projected_scores()[0] - before, 7)
                    self.assertEqual(
                        player.personal_supply_circles + player.general_stock_circles, 0
                    )

    def test_known_mission_bonus_not_rivals_hidden_cards(self):
        for n in (3, 4, 5):
            game = create_headless_game(1, n, seed=716, use_mission_cards=True)
            player = game.current_player
            cities = [
                next(c for c in game.selected_map.cities if c.name == name)
                for name in player.mission_card
            ]
            target = cities[0]
            for city in cities[1:]:
                office = city.offices[0]
                spend_fixture_piece(player, office.shape)
                office.controller = player
            route = next(
                r for r in target.routes if not r.bonus_marker and not r.permanent_bonus_marker
            )
            for post in route.posts:
                shape = post.required_shape or "square"
                spend_fixture_piece(player, shape)
                post.claim(player, shape)
            game.current_full_cities_count = sum(c.city_is_full() for c in game.selected_map.cities)
            validate_game(game)
            action = CODEC.encode(
                RouteInteraction(
                    game.selected_map.routes.index(route), route.cities.index(target) + 1
                )
            )
            candidates = adaptive_goal_candidates(game, legal(game))
            item = next(c for c in candidates if c.action_index == action and c.kind == "Office")
            hidden = deepcopy(game)
            hidden.players[1].mission_card, hidden.players[2].mission_card = (
                hidden.players[2].mission_card,
                hidden.players[1].mission_card,
            )
            self.assertEqual(candidates, adaptive_goal_candidates(hidden, legal(hidden)))
            before = game.projected_scores()[0]
            initial_mission = game.get_mission_card_points(player)
            apply(game, action)
            self.assertEqual(game.get_mission_card_points(player) - initial_mission, 6)
            self.assertEqual(game.projected_scores()[0] - before, 8)
            self.assertEqual(item.estimated_gain, 8)

    def test_action_tile_early_option_and_preserves_action_grants(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                game = create_headless_game(m, n, seed=712, use_emperors_favour=True)
                if "+1Action" not in game.tile_pool:
                    game.tile_pool[0] = "+1Action"
                grant_from_pool(game, "SwapOffice")
                grant_from_pool(game, "Move3")
                grant_from_pool(game, "4Actions")
                horizon = _public_payback_horizon(game)
                self.assertGreater(action_tile_savings(game, legal(game), horizon), 0)
                candidates = adaptive_goal_candidates(game, legal(game))
                self.assertTrue(
                    any(
                        c.kind == "ActionTile" and c.action_index == ACTION_TILE for c in candidates
                    )
                )
                actor = game.current_player
                marker_points = game.get_bonus_marker_points(
                    len(actor.bonus_markers) + len(actor.used_bonus_markers)
                )
                apply(game, ACTION_TILE)
                for expected in ("SwapOffice", "Move3"):
                    index = choose_action_tile_payment(game, legal(game), q, horizon)
                    self.assertEqual(
                        BONUS_MARKER_PAYMENT_TYPES[CODEC.decode(index).marker_slot], expected
                    )
                    apply(game, index)
                self.assertIs(game.OneActionOwner, actor)
                self.assertEqual([marker.type for marker in actor.bonus_markers], ["4Actions"])
                self.assertEqual(
                    game.get_bonus_marker_points(
                        len(actor.bonus_markers) + len(actor.used_bonus_markers)
                    ),
                    marker_points,
                )
                self.assertEqual(actor.actions_remaining, 0)
                self.assertIsNot(game.current_player, actor)
                # Let actual engine turn handoffs return to the buyer.
                for _ in range(n * 4):
                    if game.current_player is actor:
                        break
                    index = next(
                        i
                        for i in legal(game)
                        if isinstance(CODEC.decode(i), PostInteraction)
                        and game.post_context(CODEC.decode(i).post_slot)[1].owner is None
                    )
                    apply(game, index)
                self.assertIs(game.current_player, actor)
                self.assertEqual(actor.actions_remaining, actor.actions + 1)
                validate_game(game)

    def test_action_tile_is_not_pushed_for_two_strong_grants_or_late(self):
        for late in (False, True):
            game = create_headless_game(1, 3, seed=712, use_emperors_favour=True)
            if "+1Action" not in game.tile_pool:
                game.tile_pool[0] = "+1Action"
            for kind in ("SwapOffice", "Move3") if late else ("3Actions", "4Actions"):
                grant_from_pool(game, kind)
            if late:
                game.players[1].score = 15
            horizon = _public_payback_horizon(game)
            self.assertIn(ACTION_TILE, legal(game))
            self.assertEqual(action_tile_savings(game, legal(game), horizon), 0)
            self.assertFalse(
                any(c.kind == "ActionTile" for c in adaptive_goal_candidates(game, legal(game)))
            )
