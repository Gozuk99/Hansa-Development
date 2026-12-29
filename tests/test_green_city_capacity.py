"""Fresh-to-overflow reproduction: all actions and inventories remain legal."""

from unittest import TestCase

from ai.observation_encoder import ObservationEncoder
from game.action_codec import DEFAULT_ACTION_CODEC as C
from game.action_schema import (
    ADDITIONAL_TRADING_POST_SLOT,
    BONUS_MARKER_SLOT_BY_TYPE,
    GREEN_CITY_SLOT_START,
    city_pair_catalogue,
    green_city_catalogue,
)
from game.game_config import GameConfiguration, human_players
from game.game_info import Game
from game.game_runner import configure_simulation_rules
from game.green_city_rules import GreenCityCapacityError, historical_green_city_overflow
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase
from map_data.map_attributes import Office
from tests.test_green_city_tribute_rules import green_tribute_game


def play_capped_trace():
    g = GameConfiguration(
        map_num=2, player_count=5, player_controls=human_players(5), seed=39194
    ).create_game()
    g.set_interactive_errors(False)
    assert g.green_city_tribute_rules_version == 2
    for p in g.players:
        p.messages_enabled = False
    rs = g.selected_map.routes
    cs = g.selected_map.cities
    green_route = next(r for r in rs if r.has_permanent_bm_type == "ClaimGreenCity")
    green_slot = rs.index(green_route)
    green_cities = [next(c for c in cs if c.name == n) for n in ("Belgard", "Waren", "Dresden")]
    priv = next(c for c in cs if c.name == "Magdeburg")
    thorn = next(c for c in cs if c.name == "Thorn")
    priv_route = next(r for r in priv.routes if r is not green_route and not r.required_circles)
    thorn_route = next(
        r
        for r in thorn.routes
        if r is not green_route and not r.required_circles and r is not priv_route
    )
    swap_route = next(r for r in rs if r.bonus_marker and r.bonus_marker.type == "SwapOffice")
    reserved = {green_route, priv_route, thorn_route, swap_route}
    tasks = [
        (
            g.players[3],
            thorn_route,
            RouteInteraction(rs.index(thorn_route), thorn_route.cities.index(thorn) + 1),
        ),
        (
            g.players[4],
            priv_route,
            RouteInteraction(rs.index(priv_route), 3 + priv_route.cities.index(priv) * 2),
        ),
        (
            g.players[4],
            thorn_route,
            RouteInteraction(rs.index(thorn_route), thorn_route.cities.index(thorn) + 1),
        ),
        (g.players[4], swap_route, RouteInteraction(rs.index(swap_route), 0)),
    ]
    count = 0
    task = 0
    trace = []
    enc = ObservationEncoder()
    for i in range(3500):
        legal = g.get_legal_actions()
        actor = g.current_player
        obs = enc.build(g)
        assert obs.features.numel() == 4869 and obs.legal_action_mask.numel() == 768
        assert all(bool(obs.legal_action_mask[C.encode(a)]) for a in legal)
        assert all(len(c.offices) <= 10 for c in green_cities)
        if count < 30:
            target_player = g.players[count // 6]
            route = green_route
            claim = RouteInteraction(green_slot, 0)
        elif task < len(tasks):
            target_player, route, claim = tasks[task]
        else:
            target_player = g.players[4]
            route = swap_route
            claim = None
        if g.turn_phase is TurnPhase.BONUS_MARKER_CHOICE and g.waiting_for_bm_green_city:
            catalogue = green_city_catalogue(cs)
            for k, (c, shape) in enumerate(catalogue):
                if sum(o.controller is not None for o in c.offices) >= 10:
                    assert CityInteraction(GREEN_CITY_SLOT_START + k) not in legal
            target = green_cities[count // 10]
            action = CityInteraction(GREEN_CITY_SLOT_START + catalogue.index((target, "square")))
            count += 1
        elif actor is target_player and g.turn_phase is TurnPhase.ACTIONS:
            if task == len(tasks):
                action = BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"])
                assert action in legal
                g.apply_structured_action(action)
                trace.append(C.encode(action))
                validate_game(g)
                swaps = g.get_legal_actions()
                assert CityInteraction(53) in swaps, swaps
                assert g.ai_action_mask()[709]
                assert C.decode(709) == CityInteraction(53)
                assert [len(c.offices) for c in green_cities] == [10, 10, 10]
                assert len(city_pair_catalogue(cs)) == 57
                obs = enc.build(g)
                assert bool(obs.legal_action_mask[709])
                before = [o.controller for o in thorn.offices]
                g.apply_ai_action(709)
                trace.append(709)
                validate_game(g)
                assert [o.controller for o in thorn.offices][:2] == before[:2][::-1]
                return g, trace
            if claim in legal and (count >= 30 or actor.personal_supply_squares):
                action = claim
                if count >= 30:
                    task += 1
            else:
                places = [
                    a
                    for a in legal
                    if isinstance(a, PostInteraction)
                    and g.post_context(a.post_slot)[0] is route
                    and not g.post_context(a.post_slot)[1].is_owned()
                ]
                income = [a for a in legal if isinstance(a, IncomeInteraction)]
                if (actor.personal_supply_squares < 2 or not places) and income:
                    action = max(
                        income,
                        key=lambda a: min(actor.general_stock_circles, a.merchant_count)
                        if not actor.personal_supply_circles
                        else -a.merchant_count,
                    )
                elif places:
                    action = places[0]
                else:
                    raise RuntimeError(
                        (
                            "no target action",
                            i,
                            actor.order,
                            actor.privilege,
                            actor.personal_supply_squares,
                            actor.general_stock_squares,
                            route,
                            claim,
                        )
                    )
        elif g.turn_phase is TurnPhase.ACTIONS:
            own = [
                a
                for a in legal
                if isinstance(a, PostInteraction)
                and g.post_context(a.post_slot)[1].owner is actor
                and g.post_context(a.post_slot)[0] not in reserved
            ]
            empty = [
                a
                for a in legal
                if isinstance(a, PostInteraction)
                and g.post_context(a.post_slot)[0] not in reserved
                and not g.post_context(a.post_slot)[1].is_owned()
            ]
            action = (own or empty or legal)[0]
        elif g.turn_phase is TurnPhase.MOVE_PIECES:
            drops = [
                a
                for a in legal
                if isinstance(a, PostInteraction)
                and g.post_context(a.post_slot)[0] not in reserved
                and not g.post_context(a.post_slot)[1].is_owned()
            ]
            action = (drops or legal)[0]
        else:
            action = legal[0]
        assert action in legal
        g.apply_structured_action(action)
        validate_game(g)
        trace.append(C.encode(action))
        assert not g.game_end
    raise AssertionError("limit")


def fill_green_city(game, count):
    target = next(c for c in game.selected_map.cities if c.name == "Dresden")
    for i in range(count):
        donor = game.players[1 + (i >= 5)]
        field = (
            "general_stock_squares" if donor.general_stock_squares else "personal_supply_squares"
        )
        setattr(donor, field, getattr(donor, field) - 1)
        if i >= len(target.offices):
            target.add_office(Office("square", "WHITE", 0))
        office = target.offices[i]
        office.controller = donor
        office.owner_piece_shape = "square"
    target.update_city_size_based_on_offices()
    return target


class GreenCityCapacityTests(TestCase):
    def test_fresh_legal_game_reaches_and_executes_high_swap_output_under_cap(self):
        game, trace = play_capped_trace()
        self.assertEqual(len(trace), 1514)
        self.assertEqual(trace[-1], 709)
        validate_loaded_game(game)

    def test_permanent_marker_nine_ten_and_historical_eleven(self):
        for seats in (3, 4, 5):
            for version, count, expected in (
                (2, 9, True),
                (2, 10, False),
                (1, 10, True),
            ):
                with self.subTest(seats=seats, version=version, count=count):
                    game, route = green_tribute_game(seats, version=version, recipient="none")
                    target = fill_green_city(game, count)
                    game.current_player.general_stock_squares -= 1
                    game.current_player.personal_supply_squares += 1
                    game.check_for_game_end()
                    validate_loaded_game(game)
                    game.apply_structured_action(
                        RouteInteraction(game.selected_map.routes.index(route), 0)
                    )
                    choice = CityInteraction(
                        GREEN_CITY_SLOT_START
                        + green_city_catalogue(game.selected_map.cities).index((target, "square"))
                    )
                    self.assertEqual(choice in game.get_legal_actions(), expected)
                    if expected:
                        game.apply_structured_action(choice)
                        validate_loaded_game(game)
                        self.assertEqual(len(target.offices), count + 1)
                        if version == 1:
                            self.assertTrue(historical_green_city_overflow(game))
                            with self.assertRaises(GreenCityCapacityError):
                                configure_simulation_rules(
                                    game,
                                    explicit_bonus_end_turn=True,
                                    britannia_rules_version=0,
                                )

    def test_additional_trading_post_respects_cap_and_historical_rule(self):
        for seats in (3, 4, 5):
            for version, count, expected, placeholder in (
                (2, 9, True, False),
                (2, 9, True, True),
                (2, 10, False, False),
                (1, 10, True, False),
            ):
                with self.subTest(
                    seats=seats, version=version, count=count, placeholder=placeholder
                ):
                    game = Game(
                        2,
                        seats,
                        seed=124,
                        interactive_errors=False,
                        green_city_tribute_rules_version=version,
                    )
                    actor = game.current_player
                    target = fill_green_city(game, count)
                    if placeholder:
                        target.add_office(Office("square", "WHITE", 0))
                        target.update_city_size_based_on_offices()
                    source = next(
                        r
                        for r in game.selected_map.routes
                        if r.bonus_marker and r.bonus_marker.type == "PlaceAdjacent"
                    )
                    marker = source.bonus_marker
                    marker.owner = actor
                    actor.bonus_markers.append(marker)
                    source.bonus_marker = None
                    source.has_bonus_marker = False
                    route = next(r for r in target.routes if not r.required_circles)
                    for post in route.posts:
                        actor.personal_supply_squares -= 1
                        post.owner = actor
                        post.owner_piece_shape = "square"
                    game.check_for_game_end()
                    validate_loaded_game(game)
                    marker_action = BonusMarkerInteraction(ADDITIONAL_TRADING_POST_SLOT)
                    self.assertEqual(marker_action in game.get_legal_actions(), expected)
                    if expected:
                        game.apply_structured_action(marker_action)
                        game.apply_structured_action(
                            RouteInteraction(
                                game.selected_map.routes.index(route),
                                3 + route.cities.index(target) * 2,
                            )
                        )
                        validate_loaded_game(game)
                        self.assertEqual(len(target.offices), count + 1)
