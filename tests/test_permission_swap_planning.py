"""Legal public permission/marker chains, including exact terminal score checks."""

from copy import deepcopy
import pickle
from unittest import TestCase

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE, city_pair_catalogue
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.public_seat_facts import public_seat_facts
from game.regional_permission_planning import regional_permission_plan
from game.route_planning import step_matches
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    PostInteraction,
    RouteInteraction,
)
from game.swap_terminal_planning import winning_swap_plan
from game.tactical_finish import find_tactical_finish
from map_data.constants import DARK_GREEN, PRIVILEGE_COLORS
from map_data.map_attributes import BonusMarker
from tests.test_strategic_coach import apply, legal


def _spend(player, shape):
    for attr in (f"personal_supply_{shape}s", f"general_stock_{shape}s"):
        if getattr(player, attr):
            setattr(player, attr, getattr(player, attr) - 1)
            return
    raise AssertionError("fixture lacks a piece")


def _own_office(player, office):
    while PRIVILEGE_COLORS.index(player.privilege) < PRIVILEGE_COLORS.index(
        office.printed_privilege
    ):
        player.perform_upgrade("Privilege")
    _spend(player, office.shape)
    office.controller = player
    office.owner_piece_shape = office.shape
    office.color = player.color


def _city(game, name):
    return next(city for city in game.selected_map.cities if city.name == name)


def _route(game, first, second):
    return next(
        (i, route)
        for i, route in enumerate(game.selected_map.routes)
        if {city.name for city in route.cities} == {first, second}
    )


def _office_action(slot, route, city):
    return CODEC.encode(RouteInteraction(slot, route.cities.index(city) + 1))


def _region_fixture(players, *, block_alternatives=True):
    game = create_headless_game(3, players, seed=124)
    actor, rival = game.players[:2]
    actor.perform_upgrade("Privilege")
    actor.perform_upgrade("Privilege")
    actor.perform_upgrade("Actions")
    actor.start_turn()
    london = _city(game, "London")
    for office in london.offices[:2]:
        _own_office(rival, office)
    capital_slot, capital = _route(game, "London", "Oxford")
    target_slot, target = _route(game, "Pembroke", "Cardiff")
    for post in (*capital.posts, *target.posts[:-1]):
        actor.general_stock_squares -= 1
        post.claim(actor, "square")
    actor.refresh_map3_priv_actions(game)
    actor.score, rival.score = 3, 4
    if block_alternatives:
        regions = ("Wales", "Scotland") if players > 3 else ("Wales",)
        regional = {
            city for region in regions for city in game.selected_map.regional_scoring_cities(region)
        }
        third = game.players[2]
        # Real competing English access to regional points must not be ignored.
        # This variant blocks those routes, leaving the capital permission
        # chain as the better known certified three-action choice.
        for route in game.selected_map.routes:
            if (
                not route.region
                and route is not capital
                and any(city in regional for city in route.cities)
            ):
                post = next(
                    (post for post in route.posts if post.required_shape in (None, "square")), None
                )
                if post is not None:
                    _spend(third, "square")
                    post.claim(third, "square")
    validate_game(game)
    return game, capital_slot, target_slot


def _swap_fixture(map_num, players, *, missions=False, direct_win=False):
    game = create_headless_game(map_num, players, seed=712, use_mission_cards=missions)
    actor, rival, third = game.players[:3]
    options = [
        (i, route, city, other)
        for i, route in enumerate(game.selected_map.routes)
        if route.region is None
        and not route.bonus_marker
        and not route.permanent_bonus_marker
        and not any(city.upgrade_city_type or city.color == DARK_GREEN for city in route.cities)
        and all(post.required_shape in (None, "square") for post in route.posts)
        for city, other in (route.cities, route.cities[::-1])
        if len(city.offices) == 2
        and all(office.shape == "square" for office in city.offices)
        and len(other.offices) <= 3
        and sum(office.shape == "circle" for office in other.offices) <= 1
    ]
    slot, route, city, other = options[0]
    _own_office(actor, city.offices[0])
    _own_office(rival, city.offices[1])
    for office in other.offices:
        _own_office(actor if direct_win else third, office)
    for post in route.posts:
        _spend(actor, "square")
        post.claim(actor, "square")
    actor.score, rival.score = 19, 17 if direct_win else 19
    actor.actions_remaining = 1
    actor.paid_actions_spent_this_turn = actor.actions_at_turn_start - 1
    game.selected_map.bonus_marker_pool.remove("SwapOffice")
    actor.bonus_markers.append(BonusMarker("SwapOffice", owner=actor))
    if map_num == 3:
        actor.refresh_map3_priv_actions(game)
    validate_game(game)
    activation = CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"]))
    pair = CODEC.encode(
        CityInteraction(city_pair_catalogue(game.selected_map.cities).index((city, (0, 1))))
    )
    claim = CODEC.encode(RouteInteraction(slot, 0))
    return game, (activation, pair, claim)


class RegionalPermissionPlanningTests(TestCase):
    def test_rightmost_london_permission_immediately_funds_scoring_claim(self):
        for players in (3, 4, 5):
            with self.subTest(players=players):
                game, capital_slot, target_slot = _region_fixture(players)
                actor, rival = game.players[:2]
                london = _city(game, "London")
                self.assertIs(london.determine_controller(), rival)
                self.assertEqual(actor.london_priv_count, 0)
                initial = pickle.dumps(game)
                before = public_seat_facts(game)[0][-1]
                plan = regional_permission_plan(game, legal(game), None, legal)
                self.assertIsNotNone(plan)
                self.assertEqual(
                    plan[0].action_index,
                    _office_action(capital_slot, game.selected_map.routes[capital_slot], london),
                )
                self.assertEqual(len(plan), 3)
                self.assertEqual(pickle.dumps(game), initial)
                self.assertNotIn(plan[1].action_index, legal(game))
                apply(game, plan[0].action_index)
                self.assertEqual(actor.london_priv_count, 1)
                self.assertIs(london.determine_controller(), rival)
                self.assertTrue(step_matches(game, plan[1], legal(game)))
                apply(game, plan[1].action_index)
                self.assertEqual(actor.london_priv_count, 0)
                self.assertTrue(step_matches(game, plan[2], legal(game)))
                apply(game, plan[2].action_index)
                self.assertEqual(CODEC.decode(plan[2].action_index).route_slot, target_slot)
                self.assertGreaterEqual(public_seat_facts(game)[0][-1] - before, 10)
                self.assertEqual(actor.paid_actions_spent_this_turn, 3)

    def test_regional_chain_does_not_supplant_better_ordinary_plan(self):
        for players in (3, 4, 5):
            game, _, _ = _region_fixture(players, block_alternatives=False)
            self.assertIsNone(regional_permission_plan(game, legal(game), None, legal))

    def test_terminal_regional_chain_is_proven_before_nonterminal_strategy(self):
        for players in (3, 4, 5):
            game, _, target_slot = _region_fixture(players)
            actor = game.current_player
            actor.score = 19
            game.players[1].score = 15
            _own_office(actor, _city(game, "Pembroke").offices[0])
            validate_game(game)
            plan = regional_permission_plan(game, legal(game), None, legal, only_terminal_win=True)
            self.assertIsNotNone(plan)
            self.assertEqual(CODEC.decode(plan[-1].action_index).route_slot, target_slot)
            for step in plan:
                self.assertTrue(step_matches(game, step, legal(game)))
                apply(game, step.action_index)
            self.assertTrue(game.game_end)
            self.assertEqual(game.end_the_game(), [actor])

    def test_spent_or_existing_permission_and_insufficient_actions_conserve_plan(self):
        for players in (3, 4, 5):
            for case in ("spent", "have", "short", "enemy"):
                with self.subTest(players=players, case=case):
                    game, _, target_slot = _region_fixture(players)
                    actor, rival = game.players[:2]
                    if case == "spent":
                        game.regional_permissions_spent = frozenset({"London"})
                    elif case == "have":
                        _own_office(actor, _city(game, "Cardiff").offices[0])
                        actor.refresh_map3_priv_actions(game)
                    elif case == "short":
                        actor.actions_remaining = 2
                        actor.paid_actions_spent_this_turn = 1
                    else:
                        _spend(rival, "square")
                        game.selected_map.routes[target_slot].posts[-1].claim(rival, "square")
                    validate_game(game)
                    self.assertIsNone(regional_permission_plan(game, legal(game), None, legal))

    def test_policy_mask_and_hidden_pool_order(self):
        for players in (3, 4, 5):
            game, _, target_slot = _region_fixture(players)
            normal = regional_permission_plan(game, legal(game), None, legal)
            self.assertIsNotNone(normal)
            alternate = deepcopy(game)
            alternate.selected_map.bonus_marker_pool.reverse()
            self.assertEqual(
                regional_permission_plan(alternate, legal(alternate), None, legal), normal
            )

            def masked(board):
                return tuple(
                    index
                    for index in legal(board)
                    if not (
                        isinstance(CODEC.decode(index), PostInteraction)
                        and board.post_context(CODEC.decode(index).post_slot)[0]
                        is board.selected_map.routes[target_slot]
                    )
                )

            self.assertIsNone(regional_permission_plan(game, legal(game), None, masked))

    def test_existing_direct_win_is_not_replaced(self):
        game, capital_slot, _ = _region_fixture(3)
        actor = game.current_player
        actor.score = 19
        _own_office(actor, _city(game, "Oxford").offices[0])
        validate_game(game)
        direct = CODEC.encode(RouteInteraction(capital_slot, 0))
        replay = deepcopy(game)
        apply(replay, direct)
        self.assertTrue(replay.game_end)
        self.assertIs(replay.end_the_game()[0], replay.players[0])
        self.assertIsNone(regional_permission_plan(game, legal(game), None, legal))


class SwapTerminalPlanningTests(TestCase):
    def test_swap_then_claim_winner_all_maps_and_player_sizes(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, line = _swap_fixture(m, n)
                    old = deepcopy(game)
                    apply(old, line[-1])
                    self.assertIs(old.end_the_game()[0], old.players[1])
                    self.assertTrue(old.game_end)
                    winning = deepcopy(game)
                    for index in line:
                        apply(winning, index)
                    self.assertTrue(winning.game_end)
                    scores = tuple(player.final_score for player in winning.players)
                    proof = winning_swap_plan(game, legal(game), legal)
                    finish = find_tactical_finish(game, max_seconds=3)
                    if scores[0] <= max(scores[1:]):
                        self.assertIsNone(proof)
                        self.assertIsNone(finish)
                        continue
                    self.assertIsNotNone(proof)
                    self.assertIsNotNone(finish)
                    self.assertEqual(proof.final_scores, scores)
                    self.assertEqual(finish.final_scores, scores)
                    self.assertEqual(tuple(step.action_index for step in proof.bindings), line)
                    self.assertEqual(finish.action_indices, line)
                    original = pickle.dumps(game)
                    alternate = deepcopy(game)
                    alternate.selected_map.bonus_marker_pool.reverse()
                    self.assertEqual(winning_swap_plan(alternate, legal(alternate), legal), proof)
                    self.assertEqual(pickle.dumps(game), original)
                    for step in proof.bindings:
                        self.assertTrue(step_matches(game, step, legal(game)))
                        apply(game, step.action_index)
                    self.assertEqual(game.players[0].paid_actions_spent_this_turn, 2)
                    self.assertTrue(game.game_end)
                    self.assertEqual(game.end_the_game(), [game.players[0]])

    def test_opponent_triggers_end_but_actor_wins_on_actual_final_score(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, line = _swap_fixture(m, n)
                    actor, rival, third = game.players[:3]
                    actor.score = 18
                    route = game.selected_map.routes[CODEC.decode(line[-1]).route_slot]
                    # Rival owns the other endpoint and therefore gets the
                    # 20th point even after the strategic swap.
                    city = next(
                        c for c in route.cities if all(o.controller is third for o in c.offices)
                    )
                    for office in city.offices:
                        attr = f"general_stock_{office.owner_piece_shape}s"
                        setattr(third, attr, getattr(third, attr) + 1)
                        _own_office(rival, office)
                    choices = [
                        c
                        for c in game.selected_map.cities
                        if c not in route.cities
                        and c.color != DARK_GREEN
                        and c.get_next_open_office_shape() == "square"
                        and not c.has_office_owned_by(actor)
                    ]
                    if m == 3 and n == 3:
                        extras = [_city(game, "IsleOfMan")]
                    else:
                        count = 4 if m == 1 and n > 3 else 3 if m in (1, 2) else 1
                        extras = choices[:count]
                    for extra in extras:
                        _own_office(actor, extra.offices[0])
                    validate_game(game)
                    plain = deepcopy(game)
                    apply(plain, line[-1])
                    self.assertIs(plain.end_the_game()[0], plain.players[1])
                    finish = find_tactical_finish(game, max_seconds=3)
                    self.assertIsNotNone(finish)
                    self.assertEqual(finish.action_indices, line)
                    for index in finish.action_indices:
                        apply(game, index)
                    self.assertEqual((actor.score, rival.score), (19, 20))
                    self.assertTrue(game.game_end)
                    self.assertEqual(game.end_the_game(), [actor])
                    self.assertGreater(actor.final_score, rival.final_score)

    def test_swap_not_used_for_direct_win_or_without_marker(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                game, line = _swap_fixture(m, n, direct_win=True)
                self.assertIsNone(winning_swap_plan(game, legal(game), legal))
                self.assertEqual(
                    find_tactical_finish(game, max_seconds=3).action_indices, (line[-1],)
                )
                self.assertEqual(
                    find_tactical_finish(game, max_seconds=3, max_lines=1).action_indices,
                    (line[-1],),
                )
                game, _ = _swap_fixture(m, n)
                player = game.current_player
                player.bonus_markers.remove(
                    next(mark for mark in player.bonus_markers if mark.type == "SwapOffice")
                )
                game.selected_map.bonus_marker_pool.append("SwapOffice")
                validate_game(game)
                self.assertIsNone(winning_swap_plan(game, legal(game), legal))

    def test_swap_no_hidden_mission_or_masked_selection(self):
        game, _ = _swap_fixture(1, 4, missions=True)
        self.assertIsNone(winning_swap_plan(game, legal(game), legal))
        self.assertIsNone(find_tactical_finish(game))
        game, line = _swap_fixture(2, 3)
        self.assertIsNone(
            winning_swap_plan(
                game, legal(game), lambda board: tuple(i for i in legal(board) if i != line[1])
            )
        )
        self.assertIsNone(find_tactical_finish(game, max_lines=0))
        self.assertIsNone(find_tactical_finish(game, should_stop=lambda: True))
