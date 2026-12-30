import tempfile
import json
import hashlib
import base64
import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import hansa_game

from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE, city_pair_catalogue
from game.action_validation import state_fingerprint
from game.action_legality import (
    mask_income_actions,
    mask_post_action,
    mask_replace_bm,
)
from game.game_actions import InvalidActionError, assign_new_bonus_marker_on_route
from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.persistence import SaveGameError, _metadata, _serialize_snapshot, load_game, save_game
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    ControlInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from map_data.constants import PRIVILEGE_COLORS
from map_data.map_attributes import BonusMarker
from training.targeted_state_generator import _region_cities


def city(game, name):
    return next(city for city in game.selected_map.cities if city.name == name)


class BritanniaTests(unittest.TestCase):
    def game(self, players=4):
        return create_headless_game(3, players, seed=124)

    def test_regional_permissions_are_recomputed_from_current_control(self):
        game = self.game()
        first, second = game.players[:2]
        cardiff = city(game, "Cardiff")
        cardiff.offices[0].controller = first

        first.refresh_map3_priv_actions(game)
        self.assertEqual(first.brown_priv_count, 1)

        cardiff.offices[1].controller = second
        cardiff.offices[2].controller = second
        first.refresh_map3_priv_actions(game)
        second.refresh_map3_priv_actions(game)
        self.assertEqual(first.brown_priv_count, 0)
        self.assertEqual(second.brown_priv_count, 1)
        self.assertIs(game.cardiff_priv, second)

    def test_rightmost_office_not_city_majority_grants_regional_permission(self):
        for seats in (3, 4, 5):
            permissions = [("Cardiff", "Wales"), ("London", "Wales")]
            if seats > 3:
                permissions.extend((("Carlisle", "Scotland"), ("London", "Scotland")))
            for name, region in permissions:
                for displace in (False, True):
                    for rightmost_is_actor in (False, True):
                        with self.subTest(
                            seats=seats,
                            city=name,
                            region=region,
                            displace=displace,
                            rightmost=rightmost_is_actor,
                        ):
                            game = self.game(seats)
                            actor, opponent = game.players[:2]
                            target_city = city(game, name)
                            majority, minority = (
                                (opponent, actor) if rightmost_is_actor else (actor, opponent)
                            )
                            for office, owner in zip(
                                target_city.offices, (majority, majority, minority)
                            ):
                                while PRIVILEGE_COLORS.index(
                                    owner.privilege
                                ) < PRIVILEGE_COLORS.index(office.printed_privilege):
                                    owner.perform_upgrade("Privilege")
                                owner.general_stock_squares -= 1
                                office.controller = owner
                                office.owner_piece_shape = "square"
                                office.color = owner.color

                            actor.refresh_map3_priv_actions(game)
                            self.assertIs(target_city.determine_controller(), majority)
                            self.assertIs(getattr(game, f"{name.lower()}_priv"), minority)
                            posts = [
                                post for route in game.selected_map.routes for post in route.posts
                            ]
                            target = next(
                                post
                                for post in posts
                                if post.region == region and post.required_shape is None
                            )
                            index = posts.index(target)
                            if displace:
                                opponent.general_stock_squares -= 1
                                target.claim(opponent, "square")
                            validate_loaded_game(game)
                            self.assertEqual(bool(game.ai_action_mask()[index]), rightmost_is_actor)
                            if not rightmost_is_actor:
                                before = state_fingerprint(game)
                                with self.assertRaises(InvalidActionError):
                                    game.apply_ai_action(index)
                                self.assertEqual(state_fingerprint(game), before)
                                continue
                            game.apply_ai_action(index)
                            validate_loaded_game(game)
                            if displace:
                                self.assertEqual(actor.paid_actions_spent_this_turn, 0)
                                destination = next(
                                    i for i in range(len(posts)) if game.ai_action_mask()[i]
                                )
                                game.apply_ai_action(destination)
                                if game.waiting_for_displaced_player:
                                    game.apply_structured_action(ControlInteraction(0))
                            validate_loaded_game(game)
                            self.assertEqual(actor.paid_actions_spent_this_turn, 1)
                            self.assertIs(target.owner, actor)
                            self.assertEqual(
                                (
                                    actor.brown_priv_count,
                                    actor.blue_priv_count,
                                    actor.london_priv_count,
                                ),
                                (0, 0, 0),
                            )

    def test_three_player_carlisle_does_not_grant_scotland_permission(self):
        game = self.game(3)
        player = game.current_player
        office = city(game, "Carlisle").offices[0]
        player.general_stock_squares -= 1
        office.controller = player
        office.owner_piece_shape = "square"
        office.color = player.color
        player.refresh_map3_priv_actions(game)
        validate_loaded_game(game)
        self.assertEqual(player.blue_priv_count, 0)
        self.assertIsNone(game.carlisle_priv)

    def test_office_claim_grants_permission_immediately(self):
        for seats in (3, 4, 5):
            permissions = [("Cardiff", "Wales"), ("London", "Wales")]
            if seats > 3:
                permissions.extend((("Carlisle", "Scotland"), ("London", "Scotland")))
            for name, region in permissions:
                with self.subTest(seats=seats, city=name, region=region):
                    game = self.game(seats)
                    actor, opponent = game.players[:2]
                    capital = city(game, name)
                    office = capital.offices[0]
                    office.controller = opponent
                    office.owner_piece_shape = "square"
                    office.color = opponent.color
                    opponent.general_stock_squares -= 1
                    actor.perform_upgrade("Privilege")
                    route = next(
                        route
                        for route in capital.routes
                        if route.bonus_marker is None
                        and route.permanent_bonus_marker is None
                        and all(post.required_shape is None for post in route.posts)
                    )
                    for post in route.posts:
                        post.claim(actor, "square")
                        actor.general_stock_squares -= 1
                    posts = [post for route in game.selected_map.routes for post in route.posts]
                    target = next(
                        post
                        for post in posts
                        if post.region == region
                        and post.required_shape is None
                        and not post.is_owned()
                    )
                    target_index = posts.index(target)
                    actor.refresh_map3_priv_actions(game)
                    validate_loaded_game(game)
                    self.assertFalse(game.ai_action_mask()[target_index])
                    game.apply_structured_action(
                        RouteInteraction(
                            game.selected_map.routes.index(route), route.cities.index(capital) + 1
                        )
                    )
                    validate_loaded_game(game)
                    self.assertEqual(actor.paid_actions_spent_this_turn, 1)
                    self.assertIs(capital.offices[1].controller, actor)
                    self.assertTrue(game.ai_action_mask()[target_index])
                    game.apply_ai_action(target_index)
                    validate_loaded_game(game)
                    self.assertEqual(actor.paid_actions_spent_this_turn, 2)
                    self.assertIs(target.owner, actor)

    def test_swap_reacquisition_cannot_restore_a_spent_regional_permission(self):
        for seats in (3, 4, 5):
            permissions = [("Cardiff", "Wales"), ("London", "Wales")]
            if seats > 3:
                permissions.extend((("Carlisle", "Scotland"), ("London", "Scotland")))
            for name, region in permissions:
                with self.subTest(seats=seats, city=name, region=region):
                    game = self.game(seats)
                    actor, opponent = game.players[:2]
                    capital = city(game, name)
                    opponent.perform_upgrade("Privilege")
                    for office, owner in zip(capital.offices, (actor, opponent)):
                        owner.general_stock_squares -= 1
                        office.controller = owner
                        office.owner_piece_shape = "square"
                        office.color = owner.color
                    source = next(
                        route
                        for route in game.selected_map.routes
                        if route.bonus_marker and route.bonus_marker.type == "SwapOffice"
                    )
                    marker = source.bonus_marker
                    marker.owner = actor
                    actor.bonus_markers.append(marker)
                    source.bonus_marker = None
                    source.has_bonus_marker = False
                    for _ in range(2):
                        game.selected_map.bonus_marker_pool.remove("SwapOffice")
                        actor.bonus_markers.append(BonusMarker("SwapOffice", owner=actor))
                    actor.refresh_map3_priv_actions(game)
                    validate_loaded_game(game)

                    def swap(game):
                        target_city = city(game, name)
                        pair_index = city_pair_catalogue(game.selected_map.cities).index(
                            (target_city, (0, 1))
                        )
                        game.apply_structured_action(
                            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"])
                        )
                        game.apply_structured_action(CityInteraction(pair_index))
                        validate_loaded_game(game)

                    posts = [post for route in game.selected_map.routes for post in route.posts]
                    first, second = [
                        i
                        for i, post in enumerate(posts)
                        if post.region == region and post.required_shape is None
                    ][:2]
                    self.assertFalse(game.ai_action_mask()[first])
                    swap(game)
                    self.assertTrue(game.ai_action_mask()[first])
                    self.assertEqual(actor.paid_actions_spent_this_turn, 0)
                    game.apply_ai_action(first)
                    validate_loaded_game(game)
                    self.assertIn(name, game.regional_permissions_spent)
                    self.assertFalse(game.ai_action_mask()[second])

                    # A save/reload must retain the used grant even when the
                    # rightmost office is subsequently lost and regained.
                    with TemporaryDirectory() as directory:
                        game = load_game(
                            save_game(game, Path(directory) / "spent.hansa"), restore_ai_model=False
                        )
                    actor = game.current_player
                    self.assertIn(name, game.regional_permissions_spent)
                    swap(game)
                    self.assertIsNot(getattr(game, f"{name.lower()}_priv"), actor)
                    swap(game)
                    self.assertIs(getattr(game, f"{name.lower()}_priv"), actor)
                    self.assertIn(name, game.regional_permissions_spent)
                    self.assertFalse(game.ai_action_mask()[second])
                    before = state_fingerprint(game)
                    with self.assertRaises(InvalidActionError):
                        game.apply_ai_action(second)
                    self.assertEqual(state_fingerprint(game), before)
                    self.assertEqual(actor.paid_actions_spent_this_turn, 1)

                    while game.turn_number <= seats:
                        posts = [post for route in game.selected_map.routes for post in route.posts]
                        index = next(
                            i
                            for i, post in enumerate(posts)
                            if post.region is None
                            and not post.is_owned()
                            and post.required_shape is None
                            and game.ai_action_mask()[i]
                        )
                        game.apply_ai_action(index)
                        validate_loaded_game(game)
                    self.assertIs(game.current_player, actor)
                    self.assertEqual(game.regional_permissions_spent, frozenset())
                    self.assertTrue(game.ai_action_mask()[second])

    def test_historical_permissions_keep_majority_and_turn_start_timing(self):
        for explicit_version in (False, True):
            with self.subTest(explicit_version=explicit_version):
                game = self.game(4)
                actor, opponent = game.players[:2]
                if explicit_version:
                    game.britannia_rules_version = 0
                else:
                    del game.britannia_rules_version
                del game.regional_permissions_spent
                capital = city(game, "Cardiff")
                # The actor has the majority, not the rightmost office.
                actor.perform_upgrade("Privilege")
                opponent.perform_upgrade("Privilege")
                opponent.perform_upgrade("Privilege")
                for office, owner in zip(capital.offices, (actor, actor, opponent)):
                    owner.general_stock_squares -= 1
                    office.controller = owner
                    office.owner_piece_shape = "square"
                    office.color = owner.color
                actor.refresh_map3_priv_actions(game)
                self.assertEqual(actor.brown_priv_count, 1)
                self.assertIs(game.cardiff_priv, actor)
                posts = [post for route in game.selected_map.routes for post in route.posts]
                first, second = [
                    i
                    for i, post in enumerate(posts)
                    if post.region == "Wales" and post.required_shape is None
                ][:2]
                game.apply_ai_action(first)
                self.assertEqual(actor.brown_priv_count, 0)
                self.assertFalse(game.ai_action_mask()[second])
                # In historical mode the swap does not refresh grants.
                source = next(
                    route
                    for route in game.selected_map.routes
                    if route.bonus_marker and route.bonus_marker.type == "SwapOffice"
                )
                marker = source.bonus_marker
                marker.owner = actor
                actor.bonus_markers.append(marker)
                source.bonus_marker = None
                source.has_bonus_marker = False
                pair_index = city_pair_catalogue(game.selected_map.cities).index((capital, (1, 2)))
                game.apply_structured_action(
                    BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"])
                )
                game.apply_structured_action(CityInteraction(pair_index))
                self.assertIs(capital.offices[2].controller, actor)
                self.assertEqual(actor.brown_priv_count, 0)
                self.assertFalse(game.ai_action_mask()[second])
                validate_loaded_game(game)
                with TemporaryDirectory() as directory:
                    restored = load_game(
                        save_game(game, Path(directory) / "historical.hansa"),
                        restore_ai_model=False,
                    )
                self.assertEqual(getattr(restored, "britannia_rules_version", 0), 0)
                self.assertFalse(restored.ai_action_mask()[second])
                self.assertFalse(hasattr(restored, "regional_permissions_spent"))
                validate_loaded_game(restored)

    def test_london_grants_one_shared_permission(self):
        game = self.game()
        player = game.current_player
        city(game, "London").offices[0].controller = player
        player.refresh_map3_priv_actions(game)
        self.assertEqual(player.london_priv_count, 1)

        wales = next(route for route in game.selected_map.routes if route.region == "Wales")
        scotland = next(route for route in game.selected_map.routes if route.region == "Scotland")
        game.consume_region_privilege(wales)
        self.assertFalse(game.check_brown_blue_priv(scotland))

    def test_replacement_bonus_markers_are_limited_to_england(self):
        game = self.game()
        game.current_player.actions_remaining = 0
        game.current_player.ending_turn = True
        game.replace_bonus_marker = 1
        mask = mask_replace_bm(game)
        for index, route in enumerate(game.selected_map.routes):
            if route.region in ("Wales", "Scotland"):
                self.assertFalse(mask[index])

        wales = next(
            route
            for route in game.selected_map.routes
            if route.region == "Wales" and not route.bonus_marker
        )
        game.pending_bonus_markers = ["Move3"]
        assign_new_bonus_marker_on_route(game, wales)
        self.assertIsNone(wales.bonus_marker)

    def test_place_two_uses_general_stock_and_allows_both_regions(self):
        game = self.game()
        player = game.current_player
        player.perform_upgrade("Book")
        route = next(
            route
            for route in game.selected_map.routes
            if route.has_permanent_bm_type == "Place2ScotlandOrWales"
        )
        for post in route.posts:
            shape = post.required_shape or "square"
            suffix = "circles" if shape == "circle" else "squares"
            stock = f"general_stock_{suffix}"
            source = stock if getattr(player, stock) else f"personal_supply_{suffix}"
            setattr(player, source, getattr(player, source) - 1)
            post.claim(player, shape)
        validate_loaded_game(game)

        game.apply_structured_action(RouteInteraction(game.selected_map.routes.index(route), 0))
        validate_loaded_game(game)
        self.assertTrue(game.pending_britannia_place2)
        remaining = player.actions_remaining
        stock = player.general_stock_squares
        personal = player.personal_supply_squares
        self.assertGreaterEqual(stock, 2)
        self.assertTrue(mask_income_actions(game)[0])
        game.apply_structured_action(IncomeInteraction(0))
        self.assertEqual(player.general_stock_squares, stock - 2)
        self.assertEqual(player.personal_supply_squares, personal)
        self.assertEqual(len(player.holding_pieces), 2)
        self.assertTrue(game.waiting_for_place2_in_scotland_or_wales)
        validate_loaded_game(game)

        for region in ("Scotland", "Wales"):
            action = next(
                action
                for action in game.get_legal_actions()
                if isinstance(action, PostInteraction)
                and action.shape is PieceShape.TRADER
                and game.post_context(action.post_slot)[1].region == region
            )
            post = game.post_context(action.post_slot)[1]
            game.apply_structured_action(action)
            self.assertIs(post.owner, player)
            self.assertEqual(post.owner_piece_shape, "square")
            validate_loaded_game(game)
        self.assertFalse(game.waiting_for_place2_in_scotland_or_wales)
        self.assertEqual(player.holding_pieces, [])
        self.assertEqual(player.actions_remaining, remaining)

    def test_place_two_cannot_skip_a_higher_priority_source_for_shape(self):
        game = self.game()
        player = game.current_player
        player.general_stock_squares = 2
        player.general_stock_circles = 0
        player.personal_supply_circles = 2
        game.pending_britannia_place2 = True

        mask = mask_income_actions(game)
        self.assertTrue(mask[0])
        self.assertFalse(mask[1])
        self.assertFalse(mask[2])

    def test_normal_move_and_move_markers_use_their_distinct_country_rules(self):
        game = self.game()
        player = game.current_player
        self.assertTrue(player.is_valid_region_transition("Wales", None))
        self.assertFalse(player.is_valid_region_transition(None, "Wales"))
        self.assertFalse(player.is_valid_region_transition("Wales", "Scotland"))

        wales_post = next(
            post
            for route in game.selected_map.routes
            if route.region == "Wales"
            for post in route.posts
            if post.required_shape in (None, "square")
        )
        england_post = next(
            post
            for route in game.selected_map.routes
            if route.region is None
            for post in route.posts
            if post.required_shape in (None, "square")
        )
        all_posts = [post for route in game.selected_map.routes for post in route.posts]
        player.holding_pieces = [("square", game.players[1], "Wales")]
        player.pieces_to_pickup = 0

        game.waiting_for_bm_move3 = True
        move3_mask = mask_post_action(game)
        self.assertTrue(move3_mask[all_posts.index(wales_post)])
        self.assertFalse(move3_mask[all_posts.index(england_post)])

        game.waiting_for_bm_move3 = False
        game.waiting_for_bm_move_any_2 = True
        move2_mask = mask_post_action(game)
        self.assertTrue(move2_mask[all_posts.index(wales_post)])
        self.assertFalse(move2_mask[all_posts.index(england_post)])

    def test_regional_scoring_uses_printed_cities_not_route_endpoints(self):
        wales = {"Cardiff", "Chester", "Conway", "IsleOfMan", "Montgomery", "Pembroke"}
        scotland = {
            "Carlisle",
            "Dunbar",
            "Edinbaurgh",
            "Falkirk",
            "Glasgom",
            "IsleOfMan",
            "Newcastle",
        }
        for seats in (3, 4, 5):
            with self.subTest(seats=seats):
                game = self.game(seats)
                for region, expected in (
                    ("Wales", wales),
                    ("Scotland", scotland if seats > 3 else set()),
                ):
                    self.assertEqual(
                        {city.name for city in game.selected_map.regional_scoring_cities(region)},
                        expected,
                    )
                    self.assertEqual({city.name for city in _region_cities(game, region)}, expected)
                # Hereford is a grey city at the end of the brown Montgomery route.
                hereford = city(game, "Hereford")
                self.assertTrue(any(route.region == "Wales" for route in hereford.routes))
                actor, opponent, welsh_owner = game.players[:3]
                for player, target in (
                    (opponent, city(game, "Lancaster")),
                    (welsh_owner, city(game, "Cardiff")),
                ):
                    office = target.offices[0]
                    office.controller = player
                    office.owner_piece_shape = "square"
                    office.color = player.color
                    player.personal_supply_squares -= 1
                opponent.score = 19
                route = next(
                    route for route in hereford.routes if city(game, "Lancaster") in route.cities
                )
                for post in route.posts:
                    post.claim(actor, "square")
                    actor.personal_supply_squares -= 1
                game.current_full_cities_count = sum(
                    c.city_is_full() for c in game.selected_map.cities
                )
                validate_loaded_game(game)
                claim = RouteInteraction(
                    game.selected_map.routes.index(route), route.cities.index(hereford) + 1
                )
                self.assertIn(claim, game.get_legal_actions())
                game.apply_structured_action(claim)
                validate_loaded_game(game)
                self.assertTrue(game.game_end)
                self.assertEqual(opponent.score, 20)
                self.assertEqual(actor.final_score_breakdown["Britannia Region Points"], 0)
                self.assertEqual(welsh_owner.final_score_breakdown["Britannia Region Points"], 7)
                self.assertEqual(actor.final_score, 3)
                self.assertEqual(welsh_owner.final_score, 10)
                self.assertEqual(game.end_the_game(), [opponent])

    def test_legacy_britannia_result_preserves_old_scores_separately(self):
        for seats in (3, 4, 5):
            with self.subTest(seats=seats):
                game = self.game(seats)
                actor, opponent, welsh_owner = game.players[:3]
                for player, target in (
                    (actor, city(game, "Hereford")),
                    (opponent, city(game, "Lancaster")),
                    (welsh_owner, city(game, "Cardiff")),
                ):
                    office = target.offices[0]
                    office.controller = player
                    office.owner_piece_shape = "square"
                    office.color = player.color
                    player.personal_supply_squares -= 1
                opponent.score = 20
                game.britannia_rules_version = 0
                game.check_for_game_end()
                validate_loaded_game(game)
                self.assertTrue(game.legacy_britannia_result)
                self.assertEqual(actor.final_score, 8)
                self.assertEqual(welsh_owner.final_score, 8)
                current = game._britannia_region_points(include_legacy_hereford=False)
                self.assertEqual(sum(game.projected_score_breakdown(actor, current).values()), 3)
                self.assertEqual(
                    sum(game.projected_score_breakdown(welsh_owner, current).values()), 10
                )
                self.assertEqual(actor.final_score, 8)
                self.assertEqual(welsh_owner.final_score, 8)

    def test_native_legacy_terminal_review_is_explicit_and_read_only(self):
        for version_present in (False, True):
            with self.subTest(version_present=version_present):
                game = self.game(3)
                game.britannia_rules_version = 0
                vars(game).pop("regional_permissions_spent", None)
                actor, opponent, welsh_owner = game.players
                for player, target in (
                    (actor, city(game, "Hereford")),
                    (opponent, city(game, "Lancaster")),
                    (welsh_owner, city(game, "Cardiff")),
                ):
                    office = target.offices[0]
                    office.controller = player
                    office.owner_piece_shape = "square"
                    office.color = player.color
                    player.personal_supply_squares -= 1
                opponent.score = 20
                game.check_for_game_end()
                validate_loaded_game(game)
                if not version_present:
                    del game.britannia_rules_version
                    vars(game).pop("explicit_bonus_end_turn", None)

                def document():
                    payload = _serialize_snapshot(game, None)
                    metadata = _metadata(game, hashlib.sha256(payload).hexdigest())
                    if not version_present:
                        metadata.pop("britannia_rules_version", None)
                        metadata.pop("explicit_bonus_end_turn", None)
                    return {
                        "metadata": metadata,
                        "payload": base64.b64encode(payload).decode("ascii"),
                    }

                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "historical.hansa"
                    path.write_text(json.dumps(document()), encoding="utf-8")
                    original = path.read_bytes()
                    with self.assertRaises(SaveGameError):
                        load_game(path, restore_ai_model=False)
                    review = load_game(path, allow_legacy_terminal_review=True)
                    self.assertTrue(review.legacy_britannia_result)
                    self.assertTrue(review.game_end)
                    self.assertEqual(review.get_legal_actions(), [])
                    self.assertEqual([p.final_score for p in review.players], [8, 23, 8])
                    current = review._britannia_region_points(include_legacy_hereford=False)
                    self.assertEqual(
                        [
                            sum(review.projected_score_breakdown(p, current).values())
                            for p in review.players
                        ],
                        [3, 23, 10],
                    )
                    self.assertEqual(path.read_bytes(), original)
                    with (
                        patch("pygame.init"),
                        patch("pygame.quit"),
                        patch("drawing.saved_board.show_saved_board") as show,
                    ):
                        self.assertEqual(hansa_game.main(["--inspect-save", str(path)]), 0)
                    show.assert_called_once()
                    inspected = show.call_args.args[0]
                    self.assertTrue(inspected.legacy_britannia_result)
                    self.assertEqual([p.final_score for p in inspected.players], [8, 23, 8])
                    self.assertEqual(inspected.get_legal_actions(), [])
                    self.assertIsNone(inspected.ai_model)
                    self.assertEqual(path.read_bytes(), original)
                    with self.assertRaises(SaveGameError):
                        save_game(review, path)
                    self.assertEqual(path.read_bytes(), original)

                    # A changed summary must not be mistaken for a valid historical file.
                    changed = json.loads(original)
                    changed["metadata"]["turn_number"] += 1
                    path.write_text(json.dumps(changed), encoding="utf-8")
                    with self.assertRaisesRegex(SaveGameError, "summary does not match"):
                        load_game(path, allow_legacy_terminal_review=True)

                    # A wrong non-regional score must still fail all legacy checks.
                    actor.final_score_breakdown["City Control Points"] += 1
                    actor.final_score += 1
                    path.write_text(json.dumps(document()), encoding="utf-8")
                    with self.assertRaisesRegex(SaveGameError, "incorrect final score"):
                        load_game(path, allow_legacy_terminal_review=True)

    def test_regional_scoring_includes_isle_of_man_in_both_regions(self):
        game = self.game()
        first, second, third, _ = game.players
        city(game, "Cardiff").offices[0].controller = first
        city(game, "Carlisle").offices[0].controller = second
        isle = city(game, "IsleOfMan")
        isle.offices[0].controller = third

        points = game.calculate_britannia_region_points()
        self.assertEqual(points[first], 5)
        self.assertEqual(points[second], 5)
        self.assertEqual(points[third], 10)

    def test_regional_scoring_splits_tied_places_rounding_down(self):
        game = self.game(3)
        first, second, third = game.players
        cardiff = city(game, "Cardiff")
        cardiff.offices[0].controller = first
        cardiff.offices[1].controller = second
        city(game, "Pembroke").offices[0].controller = third

        points = game.calculate_britannia_region_points()
        self.assertEqual(sorted(points.values(), reverse=True), [5, 5, 2])

    def test_final_score_breakdown_contains_britannia_awards(self):
        game = self.game(3)
        player = game.current_player
        city(game, "Cardiff").offices[0].controller = player
        with contextlib.redirect_stdout(io.StringIO()):
            game.finalize_end_of_game_points()
        self.assertEqual(player.final_score_breakdown["Britannia Region Points"], 7)


if __name__ == "__main__":
    unittest.main()
