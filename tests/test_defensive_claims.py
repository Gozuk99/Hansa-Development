"""Actual legal displacement witnesses for exact defensive reward exceptions."""

import unittest
from copy import deepcopy

from game.action_codec import DEFAULT_ACTION_CODEC
from game.structured_actions import RouteInteraction
from game.game_runner import create_headless_game
from game.invariants import validate_game
from map_data.map_attributes import BonusMarker, Map
from tests import test_self_play_training as sp_tests
from training.self_play import assign_training_targets, valuable_completed_route_slots


def take_stock(player, shape):
    for prefix in ("general_stock_", "personal_supply_"):
        attr = prefix + shape + "s"
        if getattr(player, attr):
            setattr(player, attr, getattr(player, attr) - 1)
            return
    raise AssertionError("Fixture cannot invent stock")


def occupy_office(office, player):
    office.controller, office.owner_piece_shape, office.color = player, office.shape, player.color
    take_stock(player, office.shape)


def replay(game, script):
    trial = deepcopy(game)
    for index in script:
        assert trial.ai_action_mask()[index], index
        trial.apply_ai_action(index)
        validate_game(trial)
    return trial


class DefensiveClaimTests(unittest.TestCase):
    def duplicate_game(self, map_num, player_count, *, variant="same", bonus_marker_supply=None):
        game = create_headless_game(
            map_num, player_count, seed=124, bonus_marker_supply=bonus_marker_supply
        )
        game.set_interactive_errors(False)
        actor, defender, other = game.players[:3]
        defender.perform_upgrade("Book")
        if variant != "two_advances":
            defender.perform_upgrade("Book")
        other.perform_upgrade("Privilege")
        city = next(
            c
            for c in game.selected_map.cities
            if c.name == ("Breslau" if map_num == 2 else "Norwich")
        )
        source, alternate = city.routes
        for route in city.routes:
            for post in route.posts:
                post.claim(defender, "square")
                take_stock(defender, "square")
        for endpoint in {c for route in city.routes for c in route.cities}:
            if endpoint is not city and endpoint in source.cities and variant == "office_open":
                continue
            owner = (
                actor
                if endpoint is not city
                and endpoint in source.cities
                and variant == "different_points"
                else other
            )
            occupy_office(endpoint.offices[0], owner)
        if variant == "alternate_not_ready":
            alternate.posts[-1].reset_post()
            defender.general_stock_squares += 1
        validate_game(game)
        return game, source, alternate

    def collect(self, game, script):
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(game, script)
        return assign_training_targets(result.decisions, (0,) * len(game.players), 0.99)

    def test_same_ready_last_upgrade_cannot_earn_false_defensive_bonus(self):
        for map_num, player_count, kick, drops, extra, claim in (
            (2, 3, 66, (63, 64), (0, 1), 464),
            (3, 5, 71, (62, 63), (40, 41), 480),
        ):
            with self.subTest(map_num=map_num, player_count=player_count):
                game, source, alternate = self.duplicate_game(map_num, player_count)
                self.assertEqual(len(valuable_completed_route_slots(game, game.players[1])), 2)
                displace = (kick, *drops, extra[0], claim)
                control = (*extra, claim)
                a, b = replay(game, displace), replay(game, control)
                self.assertEqual(a.players[1].book, 5)
                self.assertEqual(a.players[1].book, b.players[1].book)
                self.assertEqual(a.players[1].actions_remaining, b.players[1].actions_remaining)
                self.assertEqual(a.projected_scores(), b.projected_scores())
                rows = self.collect(game, displace)
                self.assertEqual(rows[0].immediate_reward, 0)
                self.assertEqual(rows[0].reward_to_go, 0)
                self.assertEqual(
                    rows[-1].immediate_reward, self.collect(game, control)[-1].immediate_reward
                )

    def test_real_disruption_retains_reward_when_alternate_does_not_substitute_exactly(self):
        for variant in ("two_advances", "different_points", "office_open", "alternate_not_ready"):
            with self.subTest(variant=variant):
                game, source, alternate = self.duplicate_game(2, 3, variant=variant)
                script = (66, 63, 64)
                replay(game, script)
                rows = self.collect(game, script)
                self.assertEqual(rows[0].immediate_reward, 25)
                self.assertEqual(rows[0].reward_to_go, 25)
                self.assertEqual([d.immediate_reward for d in rows[1:]], [0, 0])

    def test_move_block_of_redundant_final_book_route_does_not_earn_bonus(self):
        for variant, reward in (("same", 0), ("two_advances", 25), ("office_open", 25)):
            with self.subTest(variant=variant):
                game, source, alternate = self.duplicate_game(2, 3, variant=variant)
                actor, defender = game.players[:2]
                source.posts[-1].reset_post()
                defender.general_stock_squares += 1
                for slot in (0, 1):
                    game.post_context(slot)[1].claim(actor, "square")
                    take_stock(actor, "square")
                validate_game(game)
                script = (0, 1, 68, 1)
                replay(game, script)
                rows = self.collect(game, script)
                self.assertEqual(rows[2].immediate_reward, reward)
                self.assertEqual(rows[2].reward_to_go, reward)
                self.assertEqual(rows[-1].immediate_reward, 0)

    def one_short_game(self, variant="same", supply_limit=None):
        supply = None
        if variant == "block_fee":
            supply = [
                kind
                for kind, count in Map.STANDARD_BONUS_MARKER_SUPPLY.items()
                for _ in range(count)
            ]
            supply.remove("PlaceAdjacent")
            supply.append("BlockTradeRoute")
        game, source, alternate = self.duplicate_game(
            2, 3, variant=variant, bonus_marker_supply=supply
        )
        actor, defender, other = game.players
        for route in (source, alternate):
            route.posts[-1].reset_post()
            defender.general_stock_squares += 1
        for slot in (0, 1):
            game.post_context(slot)[1].claim(actor, "square")
            take_stock(actor, "square")
        if supply_limit is not None:
            for shape in ("square", "circle"):
                ps, gs = f"personal_supply_{shape}s", f"general_stock_{shape}s"
                keep = supply_limit if shape == "square" else 0
                setattr(defender, gs, getattr(defender, gs) + getattr(defender, ps) - keep)
                setattr(defender, ps, keep)
        if variant == "block_fee":
            game.selected_map.bonus_marker_pool.remove("BlockTradeRoute")
            other.used_bonus_markers.append(BonusMarker("BlockTradeRoute", owner=other))
            take_stock(other, "square")
            alternate.establish_blocked_route(other)
        validate_game(game)
        return game

    def test_two_one_short_routes_preserve_same_cost_final_upgrade(self):
        game = self.one_short_game()
        block = (0, 1, 68, 1, 27, 71, 464)
        control = (27, 28, 71, 464)
        blocked, unblocked = replay(game, block), replay(game, control)
        self.assertEqual(blocked.players[1].book, 5)
        self.assertEqual(blocked.players[1].book, unblocked.players[1].book)
        self.assertEqual(
            blocked.players[1].actions_remaining, unblocked.players[1].actions_remaining
        )
        self.assertEqual(blocked.projected_scores(), unblocked.projected_scores())
        self.assertEqual(self.collect(game, block)[2].reward_to_go, 0)

    def test_both_alternatives_blocked_preserves_one_flat_defense_reward(self):
        game = self.one_short_game(supply_limit=1)
        script = (0, 1, 68, 71, 27)
        blocked = replay(game, script)
        self.assertEqual(blocked.players[1].book, 4)
        self.assertFalse(blocked.ai_action_mask()[68])
        self.assertFalse(blocked.ai_action_mask()[71])
        rows = self.collect(game, script)
        self.assertEqual([rows[2].immediate_reward, rows[3].immediate_reward], [12.5, 12.5])
        self.assertEqual(sum(d.immediate_reward for d in rows), 25)

    def test_one_short_alternate_without_exact_legal_direct_place_keeps_bonus(self):
        for variant, stock in (
            ("same", 0),
            ("block_fee", 1),
            ("different_points", None),
            ("two_advances", None),
            ("office_open", None),
        ):
            with self.subTest(variant=variant, stock=stock):
                game = self.one_short_game(variant=variant, supply_limit=stock)
                script = (0, 1, 68, 1)
                replay(game, script)
                self.assertEqual(self.collect(game, script)[2].immediate_reward, 25)

    def test_surviving_last_privilege_does_not_hide_newly_unlocked_office(self):
        game = create_headless_game(3, 3, seed=124)
        game.set_interactive_errors(False)
        _, defender, other = game.players
        for _ in range(2):
            defender.perform_upgrade("Privilege")
            other.perform_upgrade("Book")
        for _ in range(3):
            other.perform_upgrade("Privilege")
        for route_slot in (24, 34):
            for post in game.selected_map.routes[route_slot].posts:
                post.claim(defender, "square")
                take_stock(defender, "square")
        cities = {city.name: city for city in game.selected_map.cities}
        for office in cities["London"].offices[:4]:
            occupy_office(office, other)
        for name in ("Cambridge", "Canterbury"):
            for office in cities[name].offices:
                occupy_office(office, other)
        game.current_full_cities_count = 2
        validate_game(game)
        # The second London route can still upgrade Privilege, but then
        # the first could also claim the newly unlocked BLACK office.
        claim_priv = DEFAULT_ACTION_CODEC.encode(RouteInteraction(34, 5))
        claim_office = DEFAULT_ACTION_CODEC.encode(RouteInteraction(24, 1))
        control = replay(game, (40, 41, claim_priv, claim_office))
        self.assertEqual(control.players[1].privilege, "BLACK")
        self.assertTrue(cities["London"].offices[4].controller is None)
        self.assertEqual(control.projected_scores()[1], 5)
        replay(game, (74, 64, 65))
        self.assertEqual(self.collect(game, (74, 64, 65))[0].immediate_reward, 25)

    def inert_game(self, n, *, variant="inert"):
        game = create_headless_game(2, n, seed=124)
        game.set_interactive_errors(False)
        actor, defender, other = game.players[:3]
        defender.perform_upgrade("Book")
        if variant == "own_points":
            defender.perform_upgrade("Book")
        for _ in range(2 if variant == "actual_privilege" else 3):
            defender.perform_upgrade("Privilege")
        for _ in range(2):
            other.perform_upgrade("Book")
            other.perform_upgrade("Privilege")
        route = game.selected_map.routes[2]
        for post in route.posts:
            shape = post.required_shape or "square"
            post.claim(defender, shape)
            take_stock(defender, shape)
        for city in route.cities:
            for idx, office in enumerate(city.offices):
                if (
                    variant == "office_open"
                    and city is route.cities[0]
                    and idx == len(city.offices) - 1
                ):
                    continue
                occupant = (
                    defender if variant == "own_points" and city is route.cities[0] else other
                )
                occupy_office(office, occupant)
        if variant == "terminal_points":
            other.score = 18
        validate_game(game)
        return game

    def test_inert_permanent_privilege_claim_not_a_defensive_opportunity(self):
        for n in (3, 4, 5):
            with self.subTest(players=n):
                game = self.inert_game(n)
                self.assertEqual(valuable_completed_route_slots(game, game.players[1]), {2})
                replay(game, (8, 5, 10, 0))
                rows = self.collect(game, (8, 5, 10, 0))
                self.assertEqual(rows[0].immediate_reward, 0)
                self.assertEqual(rows[0].reward_to_go, 0)
                self.assertEqual(self.collect(game, (0, 1, 258))[-1].immediate_reward, -200)

    def test_permanent_privilege_route_with_real_benefit_is_still_defensible(self):
        for variant in ("actual_privilege", "own_points", "office_open", "terminal_points"):
            with self.subTest(variant=variant):
                game = self.inert_game(3, variant=variant)
                replay(game, (8, 5, 10))
                self.assertEqual(self.collect(game, (8, 5, 10))[0].immediate_reward, 25)
                if variant == "terminal_points":
                    self.assertTrue(replay(game, (0, 1, 258)).game_end)


if __name__ == "__main__":
    unittest.main()
