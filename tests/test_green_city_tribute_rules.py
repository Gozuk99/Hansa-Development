from copy import deepcopy
from unittest import TestCase

from game.action_codec import DEFAULT_ACTION_CODEC as codec
from game.action_schema import (
    ADDITIONAL_TRADING_POST_SLOT,
    GREEN_CITY_SLOT_START,
    green_city_catalogue,
)
from game.game_actions import InvalidActionError
from game.game_info import Game, GREEN_CITY_SKIP_INDEX, apply_replay_action
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    IncomeInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker, Map


def green_tribute_game(count=3, *, version=1, recipient="self", terminal=False, circles=False):
    supply = [
        marker for marker, amount in Map.STANDARD_BONUS_MARKER_SUPPLY.items() for _ in range(amount)
    ]
    supply.remove("PlaceAdjacent")
    supply.append("Tribute4EstablishingTP")
    game = Game(
        2,
        count,
        seed=124,
        interactive_errors=False,
        bonus_marker_supply=supply,
        green_city_tribute_rules_version=version,
    )
    actor = game.current_player
    actor.perform_upgrade("Privilege")
    if terminal or circles:
        actor.perform_upgrade("Book")
    if circles:
        actor.perform_upgrade("Book")
    route = next(r for r in game.selected_map.routes if r.has_permanent_bm_type == "ClaimGreenCity")
    if terminal:
        office = route.cities[0].offices[0]
        office.controller, office.owner_piece_shape, office.color = actor, "circle", actor.color
        actor.personal_supply_circles -= 1
        actor.score = 19
    for post in route.posts:
        shape = "circle" if circles else post.required_shape or "square"
        attr = "personal_supply_circles" if shape == "circle" else "personal_supply_squares"
        setattr(actor, attr, getattr(actor, attr) - 1)
        post.owner, post.owner_piece_shape = actor, shape
    if recipient != "none":
        owner = actor if recipient == "self" else game.players[1]
        game.selected_map.bonus_marker_pool.remove("Tribute4EstablishingTP")
        owner.used_bonus_markers.append(BonusMarker("Tribute4EstablishingTP", owner))
        owner.personal_supply_squares -= 1
        route.establish_tribute_on_route(owner)
        if recipient == "empty-other":
            owner.personal_supply_squares += owner.general_stock_squares
            owner.general_stock_squares = 0
            owner.personal_supply_circles += owner.general_stock_circles
            owner.general_stock_circles = 0
    actor.general_stock_squares += actor.personal_supply_squares
    actor.general_stock_circles += actor.personal_supply_circles
    actor.personal_supply_squares = actor.personal_supply_circles = 0
    game.check_for_game_end()
    validate_loaded_game(game)
    return game, route


class GreenCityTributeRulesTests(TestCase):
    def test_own_immediate_tribute_supplies_green_office_in_all_player_counts(self):
        for count in (3, 4, 5):
            for terminal in (False, True):
                with self.subTest(count=count, terminal=terminal):
                    game, route = green_tribute_game(count, terminal=terminal)
                    actor = game.current_player
                    action = RouteInteraction(game.selected_map.routes.index(route), 2)
                    self.assertIn(action, game.get_legal_actions())
                    game.apply_structured_action(action)
                    self.assertEqual(game.turn_phase, TurnPhase.TRIBUTE_INCOME_RESPONSE)
                    self.assertTrue(game.waiting_for_bm_green_city)
                    self.assertFalse(game.green_city_bonus_active)
                    self.assertEqual(actor.personal_supply_squares, 0)
                    self.assertEqual(actor.paid_actions_spent_this_turn, 1)
                    self.assertEqual(game.game_end_pending_immediate_resolution, terminal)
                    validate_loaded_game(game)
                    stock = actor.general_stock_squares
                    game.apply_structured_action(IncomeInteraction(0))
                    self.assertTrue(game.green_city_bonus_active)
                    self.assertFalse(game.game_end)
                    self.assertEqual(
                        game.get_legal_actions(),
                        [CityInteraction(GREEN_CITY_SLOT_START + 2 * i) for i in range(3)],
                    )
                    self.assertEqual(actor.personal_supply_squares, 2)
                    self.assertEqual(actor.general_stock_squares, stock - 2)
                    city, _ = green_city_catalogue(game.selected_map.cities)[0]
                    game.apply_structured_action(CityInteraction(GREEN_CITY_SLOT_START))
                    self.assertEqual(actor.personal_supply_squares, 1)
                    self.assertIs(city.get_controller(), actor)
                    self.assertFalse(game.waiting_for_bm_green_city)
                    self.assertEqual(actor.paid_actions_spent_this_turn, 1)
                    self.assertEqual(game.game_end, terminal)
                    validate_loaded_game(game)

    def test_no_claimant_tribute_cannot_create_green_office_without_personal_supply(self):
        for count in (3, 4, 5):
            for recipient in ("none", "other", "empty-other"):
                with self.subTest(count=count, recipient=recipient):
                    game, route = green_tribute_game(count, recipient=recipient)
                    actor = game.current_player
                    game.apply_structured_action(
                        RouteInteraction(game.selected_map.routes.index(route), 2)
                    )
                    self.assertFalse(game.waiting_for_bm_green_city)
                    if recipient == "other":
                        self.assertEqual(game.turn_phase, TurnPhase.TRIBUTE_INCOME_RESPONSE)
                        game.apply_structured_action(IncomeInteraction(0))
                    self.assertEqual(game.turn_phase, TurnPhase.ACTIONS)
                    self.assertFalse(game.waiting_for_bm_green_city)
                    self.assertEqual(actor.personal_supply_squares, 0)
                    self.assertEqual(actor.personal_supply_circles, 0)
                    validate_loaded_game(game)

    def test_old_indexed_tail_and_missing_version_preserve_historical_behavior(self):
        game, _ = green_tribute_game(version=0)
        missing = deepcopy(game)
        del missing.green_city_tribute_rules_version
        for historical in (game, missing):
            for index in (303, 576, 0):
                apply_replay_action(historical, index)
            self.assertEqual(historical.projected_scores(), (4, 0, 0))
            self.assertEqual(historical.turn_phase, TurnPhase.ACTIONS)
            self.assertEqual(historical.turn_number, 2)
            validate_loaded_game(historical)
        corrected, _ = green_tribute_game()
        for index in (303, 576):
            apply_replay_action(corrected, index)
        self.assertTrue(corrected.green_city_bonus_active)
        with self.assertRaises(InvalidActionError):
            apply_replay_action(corrected, 0)
        apply_replay_action(corrected, GREEN_CITY_SKIP_INDEX)
        apply_replay_action(corrected, 0)
        self.assertEqual(corrected.projected_scores(), game.projected_scores())
        self.assertEqual(corrected.turn_number, game.turn_number)
        self.assertEqual(corrected.ai_action_mask(), game.ai_action_mask())
        validate_loaded_game(corrected)

    def test_circle_only_tribute_preserves_historical_circle_action_and_optional_skip(self):
        for count in (3, 4, 5):
            with self.subTest(count=count):
                game, route = green_tribute_game(count, circles=True)
                actor = game.current_player
                game.apply_structured_action(
                    RouteInteraction(game.selected_map.routes.index(route), 2)
                )
                self.assertIn(IncomeInteraction(2), game.get_legal_actions())
                game.apply_structured_action(IncomeInteraction(2))
                self.assertEqual(actor.personal_supply_squares, 0)
                self.assertEqual(actor.personal_supply_circles, 2)
                self.assertEqual(
                    game.get_legal_actions(),
                    [CityInteraction(GREEN_CITY_SLOT_START + 2 * i + 1) for i in range(3)],
                )
                skipped = deepcopy(game)
                skipped.decline_green_city_bonus()
                self.assertEqual(skipped.current_player.personal_supply_circles, 2)
                self.assertFalse(skipped.waiting_for_bm_green_city)
                validate_loaded_game(skipped)
                game.apply_structured_action(CityInteraction(GREEN_CITY_SLOT_START + 1))
                self.assertEqual(actor.personal_supply_circles, 1)
                self.assertEqual(
                    green_city_catalogue(game.selected_map.cities)[0][0]
                    .offices[0]
                    .owner_piece_shape,
                    "circle",
                )
                validate_loaded_game(game)

    def test_additional_trading_post_claim_can_use_same_own_tribute(self):
        for count in (3, 4, 5):
            for version in (0, 1):
                with self.subTest(count=count, version=version):
                    game, route = green_tribute_game(count, version=version)
                    actor, opponent = game.players[:2]
                    city = route.cities[1]
                    office = city.offices[0]
                    opponent.personal_supply_circles -= 1
                    office.controller = opponent
                    office.owner_piece_shape = "circle"
                    office.color = opponent.color
                    game.selected_map.bonus_marker_pool.remove("PlaceAdjacent")
                    actor.bonus_markers.append(BonusMarker("PlaceAdjacent", actor))
                    game.check_for_game_end()
                    validate_loaded_game(game)
                    game.apply_structured_action(
                        BonusMarkerInteraction(ADDITIONAL_TRADING_POST_SLOT)
                    )
                    action = RouteInteraction(game.selected_map.routes.index(route), 5)
                    self.assertIn(action, game.get_legal_actions())
                    game.apply_structured_action(action)
                    self.assertEqual(game.turn_phase, TurnPhase.TRIBUTE_INCOME_RESPONSE)
                    self.assertEqual(actor.paid_actions_spent_this_turn, 1)
                    self.assertIs(city.offices[0].controller, actor)
                    self.assertTrue(city.offices[0].place_adjacent_office)
                    self.assertIs(city.get_controller(), opponent)
                    self.assertEqual(opponent.score, 1)
                    self.assertEqual(actor.personal_supply_squares, 0)
                    self.assertEqual(
                        sum(m.type == "PlaceAdjacent" for m in actor.used_bonus_markers), 1
                    )
                    validate_loaded_game(game)
                    game.apply_structured_action(IncomeInteraction(0))
                    self.assertEqual(game.green_city_bonus_active, bool(version))
                    self.assertEqual(actor.personal_supply_squares, 2)
                    if version:
                        game.apply_structured_action(CityInteraction(GREEN_CITY_SLOT_START))
                        self.assertEqual(actor.personal_supply_squares, 1)
                    self.assertEqual(actor.paid_actions_spent_this_turn, 1)
                    validate_loaded_game(game)

    def test_version_default_and_scope(self):
        for map_num in (1, 2, 3):
            game = Game(map_num, 3, seed=124, interactive_errors=False)
            self.assertEqual(game.green_city_tribute_rules_version, 2 * int(map_num == 2))
        for invalid in (True, -1, 3, "1"):
            with self.assertRaises(ValueError):
                Game(2, 3, green_city_tribute_rules_version=invalid)
