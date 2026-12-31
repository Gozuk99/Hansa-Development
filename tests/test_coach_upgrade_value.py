"""Actual upgrade receipts and public future options remain distinct from rewards."""

from copy import deepcopy
from math import ceil
from unittest import TestCase

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_config import GameConfiguration, human_players
from map_data.map_attributes import Map
from tests.test_marker_workflow_serialization import grant_from_pool
from tests.test_promo_bonus_markers import first_post_action
from game.adaptive_goals import adaptive_goal_candidates, _released_piece_displacement_savings
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.structured_actions import (
    RouteInteraction,
    PostInteraction,
    BonusMarkerInteraction,
    PieceShape,
)
from game.strategic_coach import displacement_response
from tests.test_marker_resolution import spend_fixture_piece
from tests.test_strategic_coach import apply, legal


def ready_route(game, ability):
    routes = game.selected_map.routes
    slot, route = next(
        (i, r)
        for i, r in enumerate(routes)
        if r.region is None
        and not r.permanent_bonus_marker
        and sum(post.required_shape == "circle" for post in r.posts)
        <= game.current_player.personal_supply_circles + game.current_player.general_stock_circles
        and any(ability in c.upgrade_city_type for c in r.cities)
    )
    city_index, city = next(
        (i, c) for i, c in enumerate(route.cities) if ability in c.upgrade_city_type
    )
    action = CODEC.encode(
        RouteInteraction(slot, 3 + 2 * city_index + city.upgrade_city_type.index(ability))
    )
    return route, action


class CoachUpgradeValueTests(TestCase):
    def test_bank_uses_returned_stock_on_actual_claim(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                game = create_headless_game(m, n, seed=712)
                player = game.current_player
                route, index = ready_route(game, "Bank")
                for post in route.posts:
                    shape = post.required_shape or "square"
                    attr = f"personal_supply_{shape}s"
                    setattr(player, attr, getattr(player, attr) - 1)
                    post.claim(player, shape)
                validate_game(game)
                self.assertIn(index, legal(game))
                candidate = next(
                    x
                    for x in adaptive_goal_candidates(game, legal(game))
                    if x.action_index == index
                )
                prior = player.general_stock_squares + player.general_stock_circles
                old_bank = player.bank
                apply(game, index)
                after = player.general_stock_squares + player.general_stock_circles
                self.assertEqual(after, prior + len(route.posts))
                self.assertEqual(
                    candidate.estimated_saved_actions,
                    ceil(after / old_bank) - ceil(after / player.bank),
                )

    def test_all_free_upgrades_are_available_without_forcing_priority(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                for ability in ("Actions", "Bank", "Book", "Privilege", "Keys"):
                    with self.subTest(map=m, players=n, ability=ability):
                        game = create_headless_game(m, n, seed=712)
                        player = game.current_player
                        route, index = ready_route(game, ability)
                        for post in route.posts:
                            shape = post.required_shape or "square"
                            spend_fixture_piece(player, shape)
                            post.claim(player, shape)
                        validate_game(game)
                        self.assertIn(index, legal(game))
                        item = next(
                            x
                            for x in adaptive_goal_candidates(game, legal(game))
                            if x.action_index == index
                        )
                        self.assertEqual(item.kind, ability)
                        self.assertTrue(item.ready)
                        prior = (
                            player.actions_index,
                            player.bank,
                            player.book,
                            player.privilege,
                            player.keys_index,
                        )
                        apply(game, index)
                        self.assertNotEqual(
                            prior,
                            (
                                player.actions_index,
                                player.bank,
                                player.book,
                                player.privilege,
                                player.keys_index,
                            ),
                        )

    def test_privilege_accounts_for_a_newly_accessible_prestige_box(self):
        for m in (1, 2, 3):
            game = create_headless_game(m, 3, seed=712)
            player = game.current_player
            player.perform_upgrade("Book")  # A spare merchant makes prestige worthwhile.
            route, index = ready_route(game, "Privilege")
            special = next(
                r
                for r in game.selected_map.routes
                if any("SpecialPrestigePoints" in c.upgrade_city_type for c in r.cities)
            )
            for post in route.posts:
                spend_fixture_piece(player, "square")
                post.claim(player, "square")
            for j, post in enumerate(special.posts):
                shape = "circle" if j == 0 else "square"
                spend_fixture_piece(player, shape)
                post.claim(player, shape)
            validate_game(game)
            item = next(
                x for x in adaptive_goal_candidates(game, legal(game)) if x.action_index == index
            )
            blocked = deepcopy(game)
            rival = blocked.players[1]
            spend_fixture_piece(rival, "circle")
            prestige = blocked.selected_map.specialprestigepoints
            self.assertTrue(prestige.claim_prestige(rival, 7))
            validate_game(blocked)
            candidate = next(
                x
                for x in adaptive_goal_candidates(blocked, legal(blocked))
                if x.action_index == index
            )
            self.assertGreater(candidate.estimated_gain, item.estimated_gain)
            self.assertFalse(prestige.can_claim_prestige(blocked.current_player, 8))
            apply(blocked, index)
            self.assertTrue(prestige.can_claim_prestige(blocked.current_player, 8))
            special_slot = game.selected_map.routes.index(special)
            self.assertIn(CODEC.encode(RouteInteraction(special_slot, 4)), legal(blocked))

    def test_released_piece_opens_actual_displacement_thresholds(self):
        for m in (1, 2, 3):
            for blocked_shape, prior_ps in (("square", 1), ("circle", 2)):
                game = create_headless_game(m, 3, seed=712)
                player, rival = game.players[:2]
                upgrade, claim = ready_route(game, "Bank")
                destination = next(
                    r
                    for r in game.selected_map.routes
                    if r is not upgrade
                    and r.region is None
                    and not r.permanent_bonus_marker
                    and not r.bonus_marker
                    and len(r.posts) >= 2
                    and all(p.required_shape is None for p in r.posts)
                )
                for post in upgrade.posts:
                    spend_fixture_piece(player, "square")
                    post.claim(player, "square")
                spend_fixture_piece(player, "square")
                destination.posts[0].claim(player, "square")
                spend_fixture_piece(rival, blocked_shape)
                destination.posts[1].claim(rival, blocked_shape)
                # Exactly one fewer than the real paid displacement threshold.
                player.general_stock_squares += player.personal_supply_squares - prior_ps
                player.personal_supply_squares = prior_ps
                player.general_stock_circles += player.personal_supply_circles
                player.personal_supply_circles = 0
                validate_game(game)
                target = destination.posts[1]

                def legal_displace(board):
                    return any(
                        isinstance(CODEC.decode(i), PostInteraction)
                        and board.post_context(CODEC.decode(i).post_slot)[1] is target
                        for i in legal(board)
                    )

                self.assertFalse(legal_displace(game))
                self.assertEqual(
                    _released_piece_displacement_savings(game, player, upgrade, claim), 1
                )
                apply(game, claim)
                self.assertEqual(
                    player.personal_supply_squares + player.personal_supply_circles, prior_ps + 1
                )
                self.assertTrue(legal_displace(game))

    def test_block_marker_spending_changes_actual_followup_displacement(self):
        for m in (1, 2, 3):
            for shape, cost in (("square", 2), ("circle", 3)):
                with self.subTest(map=m, blocked_shape=shape):
                    supply = [
                        kind
                        for kind, count in Map.STANDARD_BONUS_MARKER_SUPPLY.items()
                        for _ in range(count)
                    ]
                    supply[-1] = "BlockTradeRoute"
                    game = GameConfiguration(
                        map_num=m,
                        player_count=3,
                        player_controls=human_players(3),
                        seed=712,
                        use_promo_markers=True,
                        promo_marker_mode="manual",
                        promo_markers=tuple(supply),
                    ).create_game()
                    player, rival = game.players[:2]
                    grant_from_pool(game, "BlockTradeRoute")
                    upgrade, claim = ready_route(game, "Bank")
                    destination = next(
                        r
                        for r in game.selected_map.routes
                        if r is not upgrade
                        and r.region is None
                        and not r.permanent_bonus_marker
                        and not r.bonus_marker
                        and len(r.posts) >= 2
                        and all(p.required_shape is None for p in r.posts)
                    )
                    unrelated = next(
                        r
                        for r in game.selected_map.routes
                        if r not in (upgrade, destination)
                        and r.region is None
                        and not r.permanent_bonus_marker
                    )
                    for post in upgrade.posts:
                        spend_fixture_piece(player, "square")
                        post.claim(player, "square")
                    spend_fixture_piece(player, "square")
                    destination.posts[0].claim(player, "square")
                    spend_fixture_piece(rival, shape)
                    destination.posts[1].claim(rival, shape)
                    player.general_stock_squares += player.personal_supply_squares - cost
                    player.personal_supply_squares = cost
                    player.general_stock_circles += player.personal_supply_circles
                    player.personal_supply_circles = 0
                    validate_game(game)
                    target = destination.posts[1]

                    def displacement_legal():
                        return any(
                            isinstance(CODEC.decode(i), PostInteraction)
                            and game.post_context(CODEC.decode(i).post_slot)[1] is target
                            for i in legal(game)
                        )

                    self.assertTrue(displacement_legal())
                    gs_before = player.general_stock_squares
                    activation = CODEC.encode(
                        BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["BlockTradeRoute"])
                    )
                    apply(game, activation)
                    apply(game, first_post_action(game, unrelated))
                    self.assertEqual(player.personal_supply_squares, cost - 1)
                    self.assertEqual(player.general_stock_squares, gs_before)
                    self.assertFalse(displacement_legal())
                    self.assertEqual(
                        _released_piece_displacement_savings(game, player, upgrade, claim), 1
                    )
                    apply(game, claim)
                    self.assertEqual(player.personal_supply_squares, cost)
                    self.assertTrue(displacement_legal())

    def test_displaced_setup_can_convert_to_any_adjacent_unrestricted_upgrade(self):
        abilities = {"Actions", "Bank", "Book", "Privilege", "Keys"}
        expected_pairs = {1: (2, 5, 5), 2: (7, 7, 7), 3: (10, 12, 12)}
        tested = 0
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                reference = create_headless_game(m, n, seed=712)
                routes = reference.selected_map.routes
                pairs = [
                    (i, j)
                    for i, source in enumerate(routes)
                    for j, target in enumerate(routes)
                    if i != j
                    and set(source.cities) & set(target.cities)
                    and all(
                        any(abilities.intersection(c.upgrade_city_type) for c in route.cities)
                        for route in (source, target)
                    )
                ]
                self.assertEqual(len(pairs), 2 * expected_pairs[m][n - 3])
                for i, j in pairs:
                    game = create_headless_game(m, n, seed=712)
                    rival = game.players[1]
                    source, target = game.selected_map.routes[i], game.selected_map.routes[j]
                    if any(
                        route.region or any(post.required_shape for post in route.posts)
                        for route in (source, target)
                    ):
                        continue  # These need their own permission/merchant fixtures.
                    with self.subTest(map=m, players=n, source=i, target=j):
                        spend_fixture_piece(rival, "square")
                        source.posts[0].claim(rival, "square")
                        for post in target.posts[:-2]:
                            spend_fixture_piece(rival, "square")
                            post.claim(rival, "square")
                        validate_game(game)
                        displacement = next(
                            index
                            for index in legal(game)
                            if isinstance(CODEC.decode(index), PostInteraction)
                            and CODEC.decode(index).shape == PieceShape.TRADER
                            and game.post_context(CODEC.decode(index).post_slot)[1]
                            is source.posts[0]
                        )
                        apply(game, displacement)
                        for _ in range(2):
                            response = displacement_response(game, legal(game), None)
                            self.assertIsNotNone(response)
                            self.assertIs(
                                game.post_context(CODEC.decode(response).post_slot)[0], target
                            )
                            apply(game, response)
                        self.assertTrue(all(post.owner is rival for post in target.posts))
                        validate_game(game)
                        tested += 1
        self.assertEqual(tested, 116)

    def test_displacement_priority_changes_with_game_state(self):
        cases = (
            (
                1,
                ("Goslar", "Quedlinburg"),
                ("Gottingen", "Quedlinburg"),
                ("Halle", "Quedlinburg"),
                ("Paderborn", "Minden", "Hildesheim"),
            ),
            (
                2,
                ("Thorn", "Krackau"),
                ("Krackau", "Breslau"),
                ("Dresden", "Krackau"),
                ("Danzig", "Belgard", "Anklam"),
            ),
            (3, ("Coventry", "Cambridge"), ("Norwich", "Cambridge"), ("London", "Cambridge"), ()),
        )
        for m, source_names, early_names, late_names, network_cities in cases:
            for late in (False, True):
                with self.subTest(map=m, late=late):
                    game = create_headless_game(m, 3, seed=712)
                    actor, rival = game.players[:2]
                    source, early, later = (
                        next(
                            route
                            for route in game.selected_map.routes
                            if {c.name for c in route.cities} == set(names)
                        )
                        for names in (source_names, early_names, late_names)
                    )
                    if late:
                        actor.score = 15
                        if m == 3:
                            rival.perform_upgrade("Privilege")
                            rival.perform_upgrade("Privilege")
                        for city in game.selected_map.cities:
                            if city.name in network_cities:
                                office = city.offices[0]
                                spend_fixture_piece(rival, "square")
                                office.controller = rival
                                office.owner_piece_shape = "square"
                                office.color = rival.color
                        self.assertEqual(game.calculate_largest_network(rival), len(network_cities))
                    for route in (early, later):
                        for post in route.posts[:-2]:
                            spend_fixture_piece(rival, "square")
                            post.claim(rival, "square")
                    spend_fixture_piece(rival, "square")
                    source.posts[0].claim(rival, "square")
                    validate_game(game)
                    displacement = next(
                        i
                        for i in legal(game)
                        if isinstance(CODEC.decode(i), PostInteraction)
                        and CODEC.decode(i).shape == PieceShape.TRADER
                        and game.post_context(CODEC.decode(i).post_slot)[1] is source.posts[0]
                    )
                    apply(game, displacement)
                    destination = later if late else early
                    for _ in range(2):
                        response = displacement_response(game, legal(game), None)
                        self.assertIsNotNone(response)
                        self.assertIs(
                            game.post_context(CODEC.decode(response).post_slot)[0], destination
                        )
                        apply(game, response)
                    self.assertTrue(all(post.owner is rival for post in destination.posts))
                    validate_game(game)
