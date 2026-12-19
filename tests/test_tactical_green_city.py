from copy import deepcopy
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import GREEN_CITY_SLOT_START, green_city_catalogue
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import IncomeInteraction, RouteInteraction
from game.tactical_finish import _outcomes, _prove, find_tactical_finish
from game.turn_state import TurnPhase


def fixture(full):
    game = create_headless_game(map_num=2, num_players=3, seed=124)
    actor = game.current_player
    actor.messages_enabled = False
    actor.perform_upgrade("Privilege")
    route = next(r for r in game.selected_map.routes if r.has_permanent_bm_type == "ClaimGreenCity")
    choices = green_city_catalogue(game.selected_map.cities)
    target = choices[0][0]
    candidates = sorted(
        (city for city in game.selected_map.cities if city not in (*route.cities, target)),
        key=lambda city: len(city.offices),
    )

    def spend(player, shape):
        suffix = "circles" if shape == "circle" else "squares"
        for pool in ("general_stock", "personal_supply"):
            attr = f"{pool}_{suffix}"
            if getattr(player, attr):
                setattr(player, attr, getattr(player, attr) - 1)
                return True
        return False

    for post in route.posts:
        post.owner = actor
        post.owner_piece_shape = post.required_shape or "square"
        assert spend(actor, post.owner_piece_shape)
    for n, city in enumerate(candidates[:full]):
        for office in city.offices:
            order = (game.players[1 + n % 2], game.players[2 - n % 2], actor)
            player = next(player for player in order if spend(player, office.shape))
            office.controller = player
            office.owner_piece_shape = office.shape
            office.color = player.color
    actor.score = 16
    game.check_for_game_end()
    validate_game(game)
    validate_loaded_game(game)
    return game, route, target


class GreenCityTacticalTests(unittest.TestCase):
    def test_visby_then_belgard_resolves_before_final_score(self):
        game, route, target = fixture(9)
        self.assertEqual(game.selected_map.max_full_cities, 10)
        self.assertEqual(game.projected_scores(), (16, 12, 10))
        result = find_tactical_finish(game, max_seconds=2)
        self.assertIsNotNone(result)
        self.assertEqual(result.winner_seat, 1)
        self.assertEqual(result.final_scores, (21, 12, 10))
        self.assertIn(result.action_indices, ((302, 702), (303, 702)))
        self.assertEqual(game.current_full_cities_count, 9)
        self.assertFalse(target.city_is_full())
        claim, choice = map(DEFAULT_ACTION_CODEC.decode, (303, 702))
        self.assertEqual(claim, RouteInteraction(game.selected_map.routes.index(route), 2))
        game.apply_structured_action(claim)
        self.assertEqual(game.current_full_cities_count, 10)
        self.assertFalse(game.game_end)
        self.assertTrue(game.game_end_pending_immediate_resolution)
        self.assertEqual(game.current_player_index, 0)
        self.assertIn(choice, game.get_legal_actions())
        game.apply_structured_action(choice)
        self.assertTrue(target.city_is_full())
        self.assertEqual(game.current_full_cities_count, 11)
        self.assertTrue(game.game_end)
        self.assertEqual(tuple(player.final_score for player in game.players), result.final_scores)

    def test_visby_then_belgard_fills_ninth_then_tenth_city(self):
        game, route, target = fixture(8)
        self.assertEqual(game.selected_map.max_full_cities, 10)
        actor = game.current_player
        finish = find_tactical_finish(game, max_seconds=2)
        self.assertIsNotNone(finish)
        self.assertEqual(finish.action_indices, (303, 702))
        self.assertEqual(finish.final_scores, (21, 10, 10))
        game.apply_structured_action(RouteInteraction(game.selected_map.routes.index(route), 2))
        self.assertEqual(game.current_full_cities_count, 9)
        self.assertFalse(game.game_end)
        self.assertFalse(game.game_end_pending_immediate_resolution)
        self.assertIs(game.current_player, actor)
        catalogue = green_city_catalogue(game.selected_map.cities)
        choice = next(
            action
            for action in game.get_legal_actions()
            if catalogue[action.city_interaction_slot - GREEN_CITY_SLOT_START] == (target, "square")
        )
        game.apply_structured_action(choice)
        self.assertTrue(target.city_is_full())
        self.assertEqual(sum(city.city_is_full() for city in game.selected_map.cities), 10)
        self.assertEqual(game.current_full_cities_count, 10)
        self.assertTrue(game.game_end)
        self.assertEqual(game.end_the_game(), [actor])
        self.assertEqual(tuple(player.final_score for player in game.players), (21, 10, 10))
        validate_game(game)
        validate_loaded_game(game)

    def test_tenth_city_waits_for_opponents_tribute_then_green_office(self):
        game, route, target = fixture(9)
        claimant, tribute_owner, _ = game.players
        # One trader establishes Tribute; keep two in stock for its response.
        tribute_owner.personal_supply_squares -= 3
        tribute_owner.general_stock_squares += 2
        route.establish_tribute_on_route(tribute_owner)
        validate_loaded_game(game)
        unscored = tuple(player.final_score for player in game.players)

        claim = RouteInteraction(game.selected_map.routes.index(route), 2)
        start = deepcopy(game)
        game.apply_structured_action(claim)
        self.assertEqual(game.current_full_cities_count, game.selected_map.max_full_cities)
        self.assertTrue(game.game_end_pending_immediate_resolution)
        self.assertFalse(game.game_end)
        self.assertIs(game.turn_phase, TurnPhase.TRIBUTE_INCOME_RESPONSE)
        self.assertIs(game.players[game.active_player], tribute_owner)
        self.assertEqual(game.get_legal_actions(), [IncomeInteraction(0)])
        self.assertEqual(tuple(player.final_score for player in game.players), unscored)
        validate_loaded_game(game)

        game.apply_structured_action(IncomeInteraction(0))
        self.assertEqual(tribute_owner.general_stock_squares, 0)
        self.assertEqual(tribute_owner.personal_supply_squares, 3)
        self.assertIs(game.players[game.active_player], claimant)
        self.assertIs(game.turn_phase, TurnPhase.BONUS_MARKER_CHOICE)
        self.assertTrue(game.game_end_pending_immediate_resolution)
        self.assertFalse(game.game_end)
        self.assertEqual(tuple(player.final_score for player in game.players), unscored)
        validate_loaded_game(game)

        choice = next(
            action
            for action in game.get_legal_actions()
            if green_city_catalogue(game.selected_map.cities)[
                action.city_interaction_slot - GREEN_CITY_SLOT_START
            ]
            == (target, "square")
        )
        game.apply_structured_action(choice)
        self.assertEqual(game.current_full_cities_count, game.selected_map.max_full_cities + 1)
        self.assertEqual(claimant.paid_actions_spent_this_turn, 1)
        self.assertTrue(game.game_end)
        self.assertEqual(game.end_the_game(), [claimant])
        self.assertEqual(tuple(player.final_score for player in game.players), (21, 12, 10))
        validate_loaded_game(game)

        expected = (claim, IncomeInteraction(0), choice)
        matching = [
            branch
            for branch, trace in _outcomes(start, (claim,), lambda: False, lambda: True)
            if trace == expected
        ]
        self.assertEqual(len(matching), 1)
        end = matching[0]
        self.assertTrue(end.game_end)
        self.assertEqual(end.end_the_game(), [end.players[0]])
        self.assertEqual(tuple(player.final_score for player in end.players), (21, 12, 10))
        self.assertEqual(end.players[0].paid_actions_spent_this_turn, 1)
        self.assertEqual(start.rng.getstate(), end.rng.getstate())
        self.assertIsNone(_prove(start, (claim,), lambda: False, iter((True, False)).__next__))

    def test_lookahead_does_not_choose_an_opponents_tribute_mix(self):
        game, route, _ = fixture(0)
        owner = game.players[1]
        owner.personal_supply_squares -= 3
        owner.general_stock_squares += 2
        owner.personal_supply_circles -= 1
        owner.general_stock_circles += 1
        route.establish_tribute_on_route(owner)
        validate_loaded_game(game)

        claim = RouteInteraction(game.selected_map.routes.index(route), 2)
        trial = deepcopy(game)
        trial.apply_structured_action(claim)
        self.assertIs(trial.turn_phase, TurnPhase.TRIBUTE_INCOME_RESPONSE)
        self.assertEqual(
            set(trial.get_legal_actions()), {IncomeInteraction(0), IncomeInteraction(1)}
        )
        self.assertEqual(list(_outcomes(game, (claim,), lambda: False, lambda: True)), [])
