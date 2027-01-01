"""Bank payback is realizable stock usage, not speculation after the game ends."""

from copy import deepcopy
from unittest import TestCase

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.adaptive_goals import (
    _imminent_bank_draw,
    _office_estimates,
    _public_payback_horizon,
    adaptive_goal_candidates,
)
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.public_seat_facts import public_seat_facts
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction, RouteInteraction
from map_data.constants import ACTIONS_MAX_VALUES, DARK_GREEN
from tests.test_coach_upgrade_value import ready_route
from tests.test_marker_workflow_serialization import grant_from_pool
from tests.test_marker_resolution import spend_fixture_piece
from tests.test_strategic_coach import apply, legal


def _bank_fixture(map_num, player_count, *, maximum_actions=False, near_end=True, bank=3):
    game = create_headless_game(map_num, player_count, seed=712)
    player = game.current_player
    while player.bank < bank:
        player.perform_upgrade("Bank")
    if maximum_actions:
        while player.actions_index < len(ACTIONS_MAX_VALUES) - 1:
            player.perform_upgrade("Actions")
    route, claim = ready_route(game, "Bank")
    for post in route.posts:
        shape = post.required_shape or "square"
        spend_fixture_piece(player, shape)
        post.claim(player, shape)
    player.general_stock_squares += player.personal_supply_squares
    player.personal_supply_squares = 0
    player.general_stock_circles += player.personal_supply_circles
    player.personal_supply_circles = 0
    game.players[1].score = 19 if near_end else 0
    player.start_turn()
    if maximum_actions:
        marker = grant_from_pool(game, "4Actions")
        apply(game, CODEC.encode(marker))
        assert player.actions_remaining == 9
    else:
        player.paid_actions_spent_this_turn = player.actions_remaining - 1
        player.actions_remaining = 1
    validate_game(game)
    return game, route, claim


def _ready_bank(game, claim):
    return next(
        goal
        for goal in adaptive_goal_candidates(game, legal(game))
        if goal.action_index == claim and goal.kind == "Bank"
    )


def _office_options(game, bank_route, holes):
    player = game.current_player
    for slot, route in enumerate(game.selected_map.routes):
        if (
            route is bank_route
            or route.region is not None
            or route.permanent_bonus_marker
            or route.bonus_marker
            or len(route.posts) != holes
            or any(post.required_shape not in (None, "square") for post in route.posts)
        ):
            continue
        for endpoint, city in enumerate(route.cities):
            if (
                city.color != DARK_GREEN
                and city.has_empty_office()
                and city.get_next_open_office_shape() == "square"
                and player.player_can_claim_office(city.get_next_open_office_color())
            ):
                yield route, CODEC.encode(RouteInteraction(slot, endpoint + 1))


class BankPaybackHorizonTests(TestCase):
    def test_last_action_bank_keeps_piece_but_not_future_savings(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, route, claim = _bank_fixture(m, n)
                    player = game.current_player
                    self.assertEqual(_public_payback_horizon(game), 1)
                    self.assertIn(claim, legal(game))
                    before = public_seat_facts(game)[0][-1]
                    candidate = _ready_bank(game, claim)
                    self.assertEqual(candidate.estimated_saved_actions, 0)
                    self.assertEqual(candidate.estimated_gain, 0.25)
                    for alternative in adaptive_goal_candidates(game, legal(game)):
                        if alternative.route != game.selected_map.routes.index(route):
                            continue
                        if alternative.kind != "Office" or not alternative.ready:
                            continue
                        self.assertGreater(alternative.priority, candidate.priority)
                        office_game = deepcopy(game)
                        apply(office_game, alternative.action_index)
                        self.assertGreater(public_seat_facts(office_game)[0][-1], before)
                    apply(game, claim)
                    self.assertEqual(player.bank, 5)
                    self.assertEqual(player.personal_supply_squares, 1)
                    self.assertEqual(public_seat_facts(game)[0][-1], before)

    def test_early_returned_stock_savings_are_unchanged(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, route, claim = _bank_fixture(m, n, near_end=False)
                    p = game.current_player
                    self.assertGreater(_public_payback_horizon(game), 1)
                    returned_stock = (
                        p.general_stock_squares + p.general_stock_circles + len(route.posts)
                    )
                    old_draws = (returned_stock + 2) // 3
                    new_draws = (returned_stock + 4) // 5
                    candidate = _ready_bank(game, claim)
                    self.assertEqual(candidate.estimated_saved_actions, old_draws - new_draws)
                    self.assertGreater(candidate.estimated_saved_actions, 0)

    def test_last_action_max_bank_keeps_real_endgame_points(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, _, claim = _bank_fixture(m, n, bank=7)
                    p = game.current_player
                    before = public_seat_facts(game)[0][-1]
                    candidate = _ready_bank(game, claim)
                    self.assertEqual(candidate.estimated_saved_actions, 0)
                    self.assertEqual(candidate.estimated_gain, 4.25)
                    apply(game, claim)
                    self.assertEqual(p.bank, 50)
                    self.assertEqual(p.personal_supply_squares, 1)
                    self.assertEqual(public_seat_facts(game)[0][-1] - before, 4)

    def test_late_bank_saving_remains_when_granted_actions_can_use_extra_income(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, bank_route, claim = _bank_fixture(m, n, maximum_actions=True)
                    p = game.current_player
                    self.assertEqual(_public_payback_horizon(game), 1)
                    first, second = next(
                        ((a, a_claim), (b, b_claim))
                        for a, a_claim in _office_options(game, bank_route, 2)
                        for b, b_claim in _office_options(game, bank_route, 3)
                        if set(a.cities).isdisjoint(b.cities)
                    )
                    candidate = _ready_bank(game, claim)
                    self.assertGreater(candidate.estimated_saved_actions, 0)
                    self.assertLessEqual(candidate.estimated_saved_actions, 1)
                    # Proof of actual utility: one Income funds five new placements.
                    # With old Bank3 and the released trader, one Income funds four.
                    apply(game, claim)
                    before_income = p.personal_supply_squares
                    self.assertEqual(before_income, 1)
                    apply(game, CODEC.encode(IncomeInteraction(0)))
                    self.assertEqual(p.personal_supply_squares, before_income + 5)
                    before_goals = public_seat_facts(game)[0][-1]
                    for route, route_claim in (first, second):
                        for post in route.posts:
                            a = next(
                                index
                                for index in legal(game)
                                if isinstance(CODEC.decode(index), PostInteraction)
                                and CODEC.decode(index).shape == PieceShape.TRADER
                                and game.post_context(CODEC.decode(index).post_slot)[1] is post
                            )
                            apply(game, a)
                        self.assertIn(route_claim, legal(game))
                        apply(game, route_claim)
                    self.assertEqual(p.personal_supply_squares, 1)
                    self.assertGreater(public_seat_facts(game)[0][-1], before_goals)
                    self.assertEqual(p.paid_actions_spent_this_turn, 9)

    def test_terminal_bank_claim_cannot_pay_back_even_with_granted_actions(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, route, claim = _bank_fixture(m, n, maximum_actions=True)
                    player, rival = game.players[:2]
                    office = next(office for office in route.cities[0].offices if office.is_open())
                    spend_fixture_piece(rival, office.shape)
                    office.controller = rival
                    office.owner_piece_shape = office.shape
                    office.color = rival.color
                    validate_game(game)
                    office_info = _office_estimates(
                        game, player, game.calculate_largest_network(player)
                    )
                    stock = (
                        player.general_stock_squares
                        + player.general_stock_circles
                        + len(route.posts)
                    )
                    self.assertEqual(
                        _imminent_bank_draw(game, player, route, 1, office_info, 3, 5, stock), 0
                    )
                    apply(game, claim)
                    self.assertEqual(rival.score, 20)
                    self.assertTrue(game.game_end)
