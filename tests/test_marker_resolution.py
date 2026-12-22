import unittest

from game.action_schema import (
    BONUS_MARKER_SLOT_BY_TYPE,
    GREEN_CITY_SLOT_START,
    green_city_catalogue,
)
from game.game_actions import InvalidActionError
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    AbilityInteraction,
    BonusMarkerInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker


def spend_fixture_piece(player, shape):
    suffix = "circles" if shape == "circle" else "squares"
    for pool in ("general_stock", "personal_supply"):
        attr = f"{pool}_{suffix}"
        if getattr(player, attr):
            setattr(player, attr, getattr(player, attr) - 1)
            return
    raise AssertionError(f"No {shape} for fixture")


def complete_marker_route(game, marker):
    for index, route in enumerate(game.selected_map.routes):
        if route.has_permanent_bm_type == marker:
            for post in route.posts:
                shape = post.required_shape or "square"
                spend_fixture_piece(game.current_player, shape)
                post.claim(game.current_player, shape)
            return index, route
    raise AssertionError(f"No {marker} route")


class MarkerResolutionTests(unittest.TestCase):
    def test_develop_ability_rejects_maxed_track_without_losing_choice(self):
        game = create_headless_game(1, 3, seed=124)
        player = game.current_player
        for _ in range(4):
            player.perform_upgrade("Keys")
        marker = BonusMarker("UpgradeAbility", owner=player)
        player.bonus_markers.append(marker)
        game.selected_map.bonus_marker_pool.remove(marker.type)
        validate_loaded_game(game)

        game.apply_structured_action(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[marker.type]))
        choices = {
            upgrade.upgrade_type: AbilityInteraction(index)
            for index, upgrade in enumerate(game.selected_map.upgrade_cities)
        }
        self.assertNotIn(choices["Keys"], game.get_legal_actions())
        with self.assertRaises(InvalidActionError):
            game.apply_structured_action(choices["Keys"])
        self.assertIs(game.turn_phase, TurnPhase.BONUS_MARKER_CHOICE)

        previous_bank = player.bank
        game.apply_structured_action(choices["Bank"])
        self.assertGreater(player.bank, previous_bank)
        self.assertIn(marker, player.used_bonus_markers)
        validate_loaded_game(game)

    def test_tribute_is_resolved_before_either_permanent_place_two_choice(self):
        for map_num, marker in (
            (2, "Place2TradesmenFromRoute"),
            (3, "Place2ScotlandOrWales"),
        ):
            with self.subTest(map_num=map_num):
                game = create_headless_game(map_num, 4, seed=124)
                claimant, owner = game.players[:2]
                if map_num == 3:
                    claimant.perform_upgrade("Book")
                for _ in range(3):
                    claimant.perform_upgrade("Privilege")
                index, route = complete_marker_route(game, marker)
                owner.personal_supply_squares -= 1
                route.establish_tribute_on_route(owner)
                validate_loaded_game(game)

                game.apply_structured_action(RouteInteraction(index, 2))
                self.assertIs(game.turn_phase, TurnPhase.TRIBUTE_INCOME_RESPONSE)
                self.assertIs(game.players[game.active_player], owner)
                self.assertEqual(game.get_legal_actions(), [IncomeInteraction(0)])
                stock = owner.general_stock_squares
                game.apply_structured_action(IncomeInteraction(0))
                self.assertEqual(owner.general_stock_squares, stock - 2)
                self.assertEqual(claimant.holding_pieces, [])
                self.assertIs(game.turn_phase, TurnPhase.PERMANENT_ROUTE_PIECE_SELECTION)
                self.assertIs(game.players[game.active_player], claimant)
                validate_loaded_game(game)

                game.apply_structured_action(game.get_legal_actions()[0])
                self.assertEqual(len(claimant.holding_pieces), 2)
                self.assertEqual(owner.general_stock_squares, stock - 2)
                validate_loaded_game(game)

    def test_tribute_pays_each_marker_touching_only_the_city_where_an_office_is_claimed(self):
        for office in (False, True):
            with self.subTest(office=office):
                game = create_headless_game(1, 3, seed=124)
                claimant, first, second = game.players
                city = next(city for city in game.selected_map.cities if city.name == "Emden")
                claimed, neighboring = city.routes
                for index, post in enumerate(claimed.posts):
                    shape = "circle" if index == 0 else "square"
                    spend_fixture_piece(claimant, shape)
                    post.claim(claimant, shape)

                for player, route in ((first, claimed), (second, neighboring)):
                    player.personal_supply_squares -= 1
                    route.establish_tribute_on_route(player)
                unrelated = next(
                    route for route in game.selected_map.routes if route not in city.routes
                )
                claimant.personal_supply_squares -= 1
                unrelated.establish_tribute_on_route(claimant)
                # A second marker from the same player pays separately (one stock remains).
                second.personal_supply_squares -= 1
                neighboring.establish_tribute_on_route(second)
                second.personal_supply_squares += second.general_stock_squares - 3
                second.general_stock_squares = 3
                validate_loaded_game(game)

                slot = 1 + claimed.cities.index(city) if office else 0
                action = RouteInteraction(game.selected_map.routes.index(claimed), slot)
                self.assertIn(action, game.get_legal_actions())
                game.apply_structured_action(action)
                if not office:
                    self.assertEqual(game.pending_tribute_income_owners, [])
                    continue

                self.assertEqual(game.pending_tribute_income_owners, [first, second, second])
                first_before = first.personal_supply_squares
                second_before = second.personal_supply_squares
                for receiver in (first, second, second):
                    self.assertIs(game.players[game.active_player], receiver)
                    game.apply_structured_action(IncomeInteraction(0))
                self.assertEqual(first.personal_supply_squares, first_before + 2)
                self.assertEqual(second.personal_supply_squares, second_before + 3)
                self.assertEqual(game.pending_tribute_income_owners, [])
                self.assertIs(game.players[game.active_player], claimant)
                validate_loaded_game(game)

    def test_cross_route_tribute_resolves_before_place_two(self):
        game = create_headless_game(2, 3, 124)
        claimant, recipient = game.players[:2]
        completed = game.selected_map.routes[4]  # Malmo–Danzig, Place 2 from Route
        tribute_route = next(
            route
            for route in game.selected_map.routes
            if {city.name for city in route.cities} == {"Danzig", "Konigsberg"}
        )
        tribute_route.establish_tribute_on_route(recipient)
        recipient.personal_supply_squares -= 1
        for post in completed.posts:
            shape = post.required_shape or "square"
            post.claim(claimant, shape)
            if shape == "circle":
                claimant.personal_supply_circles -= 1
            else:
                claimant.personal_supply_squares -= 1
        validate_game(game)

        actions_before = claimant.actions_remaining
        stock_before = recipient.general_stock_squares
        supply_before = recipient.personal_supply_squares
        office_claim = RouteInteraction(4, 2)
        self.assertIn(office_claim, game.get_legal_actions())
        game.apply_structured_action(office_claim)

        self.assertEqual(game.pending_tribute_income_owners, [recipient])
        self.assertTrue(game.pending_route_piece_choices)
        self.assertIs(game.current_player, claimant)
        self.assertEqual(game.active_player, recipient.order - 1)
        game.apply_structured_action(IncomeInteraction(0))
        self.assertEqual(recipient.general_stock_squares, stock_before - 2)
        self.assertEqual(recipient.personal_supply_squares, supply_before + 2)
        self.assertEqual(game.active_player, claimant.order - 1)
        self.assertFalse(game.pending_tribute_income_owners)

        self.assertIn(IncomeInteraction(1), game.get_legal_actions())
        game.apply_structured_action(IncomeInteraction(1))
        self.assertEqual([piece[0] for piece in claimant.holding_pieces], ["circle", "square"])
        for shape in (PieceShape.MERCHANT, PieceShape.TRADER):
            placement = next(
                action
                for action in game.get_legal_actions()
                if isinstance(action, PostInteraction) and action.shape is shape
            )
            game.apply_structured_action(placement)

        self.assertFalse(claimant.holding_pieces)
        self.assertFalse(game.waiting_for_place2_from_route)
        self.assertEqual(claimant.actions_remaining, actions_before - 1)
        validate_game(game)

    def test_self_tribute_cannot_take_pieces_reserved_for_eastern_place_two(self):
        game = create_headless_game(2, 3, 124)
        claimant = game.current_player
        route = game.selected_map.routes[4]  # Malmo–Danzig
        city = route.cities[1]
        nearby = [candidate for candidate in city.routes if candidate is not route]
        for marker_route in nearby[:2]:
            claimant.personal_supply_squares -= 1
            marker_route.establish_tribute_on_route(claimant)
        for post in route.posts:
            shape = post.required_shape or "square"
            spend_fixture_piece(claimant, shape)
            post.claim(claimant, shape)
        claimant.personal_supply_squares += claimant.general_stock_squares
        claimant.personal_supply_circles += claimant.general_stock_circles
        claimant.general_stock_squares = claimant.general_stock_circles = 0
        validate_loaded_game(game)

        game.apply_structured_action(RouteInteraction(4, 2))
        self.assertEqual(game.pending_tribute_income_owners, [claimant, claimant])
        self.assertIs(game.turn_phase, TurnPhase.PERMANENT_ROUTE_PIECE_SELECTION)
        game.apply_structured_action(IncomeInteraction(1))
        validate_loaded_game(game)
        self.assertEqual([piece[0] for piece in claimant.holding_pieces], ["circle", "square"])
        self.assertIs(game.turn_phase, TurnPhase.TRIBUTE_INCOME_RESPONSE)
        self.assertEqual(game.get_legal_actions(), [IncomeInteraction(0)])
        game.apply_structured_action(IncomeInteraction(0))
        self.assertFalse(game.pending_tribute_income_owners)
        self.assertEqual((claimant.general_stock_squares, claimant.general_stock_circles), (0, 0))
        for shape in (PieceShape.MERCHANT, PieceShape.TRADER):
            game.apply_structured_action(
                next(
                    action
                    for action in game.get_legal_actions()
                    if isinstance(action, PostInteraction) and action.shape is shape
                )
            )
        self.assertFalse(claimant.holding_pieces)
        self.assertFalse(game.waiting_for_place2_from_route)
        validate_loaded_game(game)

    def test_tribute_pays_for_the_permanent_green_city_office(self):
        game = create_headless_game(2, 3, seed=124)
        claimant, owner = game.players[:2]
        index, _ = complete_marker_route(game, "ClaimGreenCity")
        city = next(city for city in game.selected_map.cities if city.name == "Waren")
        owner.personal_supply_squares -= 1
        city.routes[0].establish_tribute_on_route(owner)
        validate_loaded_game(game)

        game.apply_structured_action(RouteInteraction(index, 0))
        choices = green_city_catalogue(game.selected_map.cities)
        action = next(
            action
            for action in game.get_legal_actions()
            if choices[action.city_interaction_slot - GREEN_CITY_SLOT_START] == (city, "square")
        )
        game.apply_structured_action(action)
        self.assertIs(city.offices[0].controller, claimant)
        self.assertEqual(game.pending_tribute_income_owners, [owner])
        before = owner.personal_supply_squares
        game.apply_structured_action(IncomeInteraction(0))
        self.assertEqual(owner.personal_supply_squares, before + 2)
        self.assertIs(game.players[game.active_player], claimant)
        validate_loaded_game(game)

    def test_green_office_scores_east_west_before_the_game_ends(self):
        for with_tribute in (False, True):
            with self.subTest(with_tribute=with_tribute):
                self._check_green_office_east_west(with_tribute)

    def _check_green_office_east_west(self, with_tribute):
        game = create_headless_game(2, 3, seed=124)
        claimant, tribute_owner, _ = game.players
        cities = {city.name: city for city in game.selected_map.cities}
        for name in ("Lubeck", "Mismar", "Stettin", "Kulm", "Elbing", "Braunsberg", "Danzig"):
            office = cities[name].offices[0]
            spend_fixture_piece(claimant, office.shape)
            office.controller = claimant
            office.owner_piece_shape = office.shape
            office.color = claimant.color
        if with_tribute:
            tribute_owner.personal_supply_squares -= 1
            cities["Waren"].routes[0].establish_tribute_on_route(tribute_owner)
        claimant.score = 13
        index, _ = complete_marker_route(game, "ClaimGreenCity")
        validate_loaded_game(game)

        endpoints = game.selected_map.east_west_cities
        self.assertFalse(game.has_east_west_connection(*endpoints))
        game.apply_structured_action(RouteInteraction(index, 0))
        choices = green_city_catalogue(game.selected_map.cities)
        waren = next(
            action
            for action in game.get_legal_actions()
            if choices[action.city_interaction_slot - GREEN_CITY_SLOT_START]
            == (cities["Waren"], "square")
        )
        game.apply_structured_action(waren)

        self.assertTrue(game.has_east_west_connection(*endpoints))
        self.assertEqual(claimant.score, 20)
        self.assertEqual(game.east_west_completed_count, 1)
        if with_tribute:
            self.assertFalse(game.game_end)
            self.assertTrue(game.game_end_pending_immediate_resolution)
            self.assertIs(game.turn_phase, TurnPhase.TRIBUTE_INCOME_RESPONSE)
            self.assertIs(game.players[game.active_player], tribute_owner)
            self.assertEqual(game.get_legal_actions(), [IncomeInteraction(0)])
            stock = tribute_owner.general_stock_squares
            game.apply_structured_action(IncomeInteraction(0))
            self.assertEqual(tribute_owner.general_stock_squares, stock - 2)
            self.assertEqual(claimant.score, 20)
            self.assertEqual(game.east_west_completed_count, 1)
        self.assertTrue(game.game_end)
        self.assertIs(game.current_player, claimant)
        self.assertEqual(game.end_the_game(), [claimant])
        validate_loaded_game(game)
