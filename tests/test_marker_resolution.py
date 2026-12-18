import unittest

from game.action_schema import (
    BONUS_MARKER_SLOT_BY_TYPE,
    GREEN_CITY_SLOT_START,
    green_city_catalogue,
)
from game.game_actions import InvalidActionError
from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    AbilityInteraction,
    BonusMarkerInteraction,
    IncomeInteraction,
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

    def test_green_office_scores_east_west_before_the_game_ends(self):
        game = create_headless_game(2, 3, seed=124)
        claimant = game.current_player
        cities = {city.name: city for city in game.selected_map.cities}
        for name in ("Lubeck", "Mismar", "Stettin", "Kulm", "Elbing", "Braunsberg", "Danzig"):
            office = cities[name].offices[0]
            spend_fixture_piece(claimant, office.shape)
            office.controller = claimant
            office.owner_piece_shape = office.shape
            office.color = claimant.color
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
        self.assertTrue(game.game_end)
        self.assertEqual(game.end_the_game(), [claimant])
        validate_loaded_game(game)
