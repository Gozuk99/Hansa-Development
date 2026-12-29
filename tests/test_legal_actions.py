import unittest
import pickle
from copy import deepcopy
from unittest import mock

from game import action_legality
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import (
    ExactPickupAliases,
    SWAP_OFFICE_ACTIVATION_INDEX,
    ai_swap_office_indices,
    unmasked_action_groups,
)
from game.action_schema import city_pair_catalogue
from game.action_legality import _MovePlacementFeasibility, _can_finish_move_after_placement
from game.game_actions import InvalidActionError, get_adjacent_routes, refresh_displacement_targets
from game.game_runner import create_headless_game, legal_action_indices
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from map_data.constants import MAX_POSTS
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    ControlInteraction,
    PlayerInteraction,
    PieceShape,
    PostInteraction,
    SupplyInteraction,
)
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker


class LegalActionTests(unittest.TestCase):
    def assert_structured_matches_mask(self, game):
        actions = game.get_legal_actions()
        self.assertEqual(len(actions), len(set(actions)))
        self.assertEqual(actions, game.get_legal_actions())
        ai_mask = game.ai_action_mask()
        self.assertEqual(len(ai_mask), 768)
        self.assertEqual(sum(ai_mask), len(actions))
        self.assertEqual(
            {DEFAULT_ACTION_CODEC.encode(action) for action in actions},
            {index for index, enabled in enumerate(ai_mask) if enabled},
        )
        if game.turn_phase != TurnPhase.GAME_OVER:
            self.assertTrue(actions)

    def test_ai_swap_direction_keeps_human_choices_and_forced_saved_reply(self):
        for map_num in (1, 2, 3):
            for seats in (3, 4, 5):
                with self.subTest(map_num=map_num, seats=seats):
                    game = create_headless_game(map_num, seats, seed=124)
                    actor, rival = game.players[:2]
                    bad, good = [
                        city
                        for city in game.selected_map.cities
                        if len(city.offices) >= 2 and city.offices[1].shape == "square"
                    ][:2]

                    def occupy(office, owner, shape):
                        suffix = "circles" if shape == "circle" else "squares"
                        key = next(
                            f"{pool}_{suffix}"
                            for pool in ("general_stock", "personal_supply")
                            if getattr(owner, f"{pool}_{suffix}")
                        )
                        setattr(owner, key, getattr(owner, key) - 1)
                        office.controller = owner
                        office.owner_piece_shape = shape
                        office.color = owner.color
                        game.current_full_cities_count = sum(
                            city.city_is_full() for city in game.selected_map.cities
                        )

                    occupy(bad.offices[0], rival, bad.offices[0].shape)
                    occupy(bad.offices[1], actor, bad.offices[1].shape)
                    game.selected_map.bonus_marker_pool.remove("SwapOffice")
                    actor.bonus_markers.append(BonusMarker("SwapOffice", owner=actor))
                    options = legal_action_indices(game)
                    self.assertIn(SWAP_OFFICE_ACTIVATION_INDEX, options)
                    self.assertEqual(
                        ai_swap_office_indices(game, options),
                        tuple(a for a in options if a != SWAP_OFFICE_ACTIVATION_INDEX),
                    )
                    self.assertEqual(legal_action_indices(game), options)
                    validate_loaded_game(game)

                    saved = deepcopy(game)
                    saved.apply_ai_action(SWAP_OFFICE_ACTIVATION_INDEX)
                    committed = legal_action_indices(saved)
                    self.assertEqual(len(committed), 1)
                    self.assertEqual(ai_swap_office_indices(saved, committed), committed)

                    occupy(good.offices[0], actor, "circle")
                    occupy(good.offices[1], rival, "square")
                    options = legal_action_indices(game)
                    self.assertIn(
                        SWAP_OFFICE_ACTIVATION_INDEX, ai_swap_office_indices(game, options)
                    )
                    game.apply_ai_action(SWAP_OFFICE_ACTIVATION_INDEX)
                    chosen = DEFAULT_ACTION_CODEC.encode(
                        CityInteraction(
                            city_pair_catalogue(game.selected_map.cities).index((good, (0, 1)))
                        )
                    )
                    raw = legal_action_indices(game)
                    self.assertEqual(len(raw), 2)
                    self.assertEqual(ai_swap_office_indices(game, raw), (chosen,))
                    self.assertEqual(legal_action_indices(game), raw)
                    points = game.projected_scores()[actor.order - 1]
                    game.apply_ai_action(chosen)
                    self.assertIs(good.offices[1].controller, actor)
                    self.assertEqual(good.offices[1].owner_piece_shape, "circle")
                    self.assertGreaterEqual(game.projected_scores()[actor.order - 1], points)
                    validate_loaded_game(game)

    def test_fresh_game_has_legal_actions(self):
        game = create_headless_game(map_num=2, num_players=3, seed=124)
        actions = legal_action_indices(game)
        self.assertTrue(actions)
        self.assertTrue(all(0 <= action < 768 for action in actions))
        self.assertTrue(validate_game(game))
        self.assert_structured_matches_mask(game)

    def test_supported_fresh_states_are_deterministic_and_complete(self):
        for map_num in (1, 2, 3):
            for players in (3, 4, 5):
                with self.subTest(map_num=map_num, players=players):
                    game = create_headless_game(map_num, players, seed=124)
                    self.assert_structured_matches_mask(game)
                    encoded = [DEFAULT_ACTION_CODEC.encode(a) for a in game.get_legal_actions()]
                    post_actions = [index for index in encoded if index < MAX_POSTS * 2]
                    self.assertEqual(post_actions, sorted(post_actions))

    def test_post_mask_reuses_route_permission_only_for_this_call(self):
        game = create_headless_game(3, 3, seed=124)
        player = game.current_player
        player.brown_priv_count = player.blue_priv_count = player.london_priv_count = 0
        routes = game.selected_map.routes
        for route in routes:
            if route.region != "Wales" or len(route.posts) <= 1:
                continue
            if not route.posts[0].required_shape:
                break
        else:
            self.fail("Expected an unrestricted Wales post in the seeded game")

        route_index = routes.index(route)
        post_index = sum(len(other.posts) for other in routes[:route_index])
        check_privilege = game.check_brown_blue_priv
        with mock.patch.object(game, "check_brown_blue_priv", wraps=check_privilege) as check:
            self.assertFalse(action_legality.mask_post_action(game)[post_index])
            self.assertEqual(check.call_args_list.count(mock.call(route)), 1)

            player.brown_priv_count = 1
            self.assertTrue(action_legality.mask_post_action(game)[post_index])
            self.assertEqual(check.call_args_list.count(mock.call(route)), 2)

            # Pending Move uses its own placement rules, not route privilege.
            check.reset_mock()
            player.holding_pieces = [("square", player, route.posts[0].region)]
            action_legality.mask_post_action(game)
            check.assert_not_called()

    def test_terminal_state_has_no_legal_interactions(self):
        game = create_headless_game(2, 3, seed=124)
        game.game_end = True
        self.assertEqual(game.turn_phase, TurnPhase.GAME_OVER)
        self.assertEqual(game.get_legal_actions(), [])
        self.assertEqual(legal_action_indices(game), ())

    def test_ai_index_decodes_and_executes_through_engine(self):
        game = create_headless_game(2, 3, seed=124)
        index = legal_action_indices(game)[0]
        DEFAULT_ACTION_CODEC.decode(index)
        game.apply_ai_action(index)
        self.assertTrue(validate_game(game))

        with self.assertRaisesRegex(RuntimeError, "reserved"):
            game.apply_ai_action(767)

    def test_normal_ai_execution_rejects_decodable_but_illegal_action(self):
        game = create_headless_game(2, 3, seed=124)
        mask = game.ai_action_mask()
        illegal_index = next(index for index, enabled in enumerate(mask[:MAX_POSTS]) if not enabled)

        with self.assertRaises(InvalidActionError):
            game.apply_ai_action(illegal_index)

    def test_displacement_exposes_posts_optional_supply_and_finish(self):
        game = create_headless_game(2, 3, seed=124)
        opponent = game.players[1]
        route = next(
            route
            for route in game.selected_map.routes
            if {city.name for city in route.cities} == {"Malmo", "Visby"}
        )
        opponent.general_stock_squares = 1
        opponent.general_stock_circles = 1
        game.original_route_of_displacement = route
        game.waiting_for_displaced_player = True
        game.displaced_player.populate_displaced_player(game, opponent, "circle")
        refresh_displacement_targets(game)

        actions = game.get_legal_actions()
        self.assertTrue(any(isinstance(action, SupplyInteraction) for action in actions))
        self.assert_structured_matches_mask(game)

        game.displaced_player.played_displaced_shape = True
        opponent.holding_pieces.clear()
        actions = game.get_legal_actions()
        self.assertIn(ControlInteraction(0), actions)

    def test_board_fallback_can_pick_a_merchant_for_a_shape_only_vacancy(self):
        for farther in (False, True):
            with self.subTest(farther=farther):
                game = create_headless_game(2, 5, seed=2, use_emperors_favour=True)
                game.set_interactive_errors(False)
                actor, victim = game.players[:2]
                for player in game.players:
                    for ability in ("Actions", "Bank", "Book", "Privilege", "Keys"):
                        while player.perform_upgrade(ability):
                            pass
                    player.start_turn()
                    player.personal_supply_squares = player.personal_supply_circles = 0
                    player.general_stock_squares = 26 - player.locked_ability_traders
                    player.general_stock_circles = 4 - player.locked_ability_merchants

                tile = "+1DisplacedPiece"
                game.tile_pool.remove(tile)
                victim.tiles.append(tile)
                game.OneDisplacedPieceOwner = victim
                victim.used_bonus_markers = [
                    BonusMarker(game.selected_map.bonus_marker_pool.pop(), owner=victim)
                    for _ in range(2)
                ]
                routes = game.selected_map.routes
                origin = routes[0]
                displaced = origin.posts[0]
                adjacent = get_adjacent_routes(origin, None)
                trader_target = next(
                    post for route in adjacent for post in route.posts if not post.required_shape
                )
                merchant_target = next(
                    post
                    for route in routes
                    if route is not origin and ((route not in adjacent) == farther)
                    for post in route.posts
                    if post.required_shape == "circle"
                )
                posts = [post for route in routes for post in route.posts]

                def fill(player, post, shape):
                    field = f"general_stock_{shape}s"
                    setattr(player, field, getattr(player, field) - 1)
                    post.claim(player, shape)

                fill(victim, displaced, "square")
                for post in posts:
                    if post.required_shape == "circle" and post is not merchant_target:
                        owner = next(p for p in (victim, *game.players) if p.general_stock_circles)
                        fill(owner, post, "circle")
                for post in posts:
                    if post in (trader_target, merchant_target) or post.is_owned():
                        continue
                    if victim.general_stock_circles:
                        fill(victim, post, "circle")
                    else:
                        owner = next(
                            p
                            for p in (victim, *game.players)
                            if p.general_stock_squares > (2 if p is actor else 0)
                        )
                        fill(owner, post, "square")
                actor.general_stock_squares -= 2
                actor.personal_supply_squares = 2
                self.assertEqual(
                    (victim.general_stock_squares, victim.general_stock_circles), (0, 0)
                )
                validate_game(game)

                def interaction(post, shape):
                    return PostInteraction(posts.index(post), shape)

                game.apply_structured_action(interaction(displaced, PieceShape.TRADER))
                game.apply_structured_action(interaction(trader_target, PieceShape.TRADER))
                self.assertEqual(game.displaced_player.total_pieces_to_place, 2)
                actions = game.get_legal_actions()
                self.assertIn(ControlInteraction(0), actions)
                if farther:
                    nearer = [
                        interaction(post, PieceShape.MERCHANT)
                        for route in adjacent
                        for post in route.posts
                        if post.owner is victim and post.owner_piece_shape == "circle"
                    ]
                    self.assertTrue(nearer)
                    self.assertTrue(all(pickup not in actions for pickup in nearer))
                self.assert_structured_matches_mask(game)
                pickup = next(
                    action
                    for action in actions
                    if isinstance(action, PostInteraction) and action.shape is PieceShape.MERCHANT
                )
                labels = tuple(
                    DEFAULT_ACTION_CODEC.encode(PostInteraction(pickup.post_slot, shape))
                    for shape in (PieceShape.TRADER, PieceShape.MERCHANT)
                )
                legal = tuple(DEFAULT_ACTION_CODEC.encode(action) for action in actions)
                groups = unmasked_action_groups(game, legal)
                self.assertCountEqual([index for group in groups for index in group], legal)
                group = next(group for group in groups if labels[0] in group)
                self.assertEqual(group, labels)
                self.assertIsInstance(group, ExactPickupAliases)
                copies = [deepcopy(game) for _ in labels]
                for copy, label in zip(copies, labels, strict=True):
                    copy.apply_ai_action(label)
                self.assertEqual(pickle.dumps(copies[0]), pickle.dumps(copies[1]))
                game.apply_structured_action(pickup)
                self.assertEqual(victim.holding_pieces[0][0], "circle")
                game.apply_structured_action(interaction(merchant_target, PieceShape.MERCHANT))
                self.assertIs(merchant_target.owner, victim)
                self.assertEqual(game.displaced_player.total_pieces_to_place, 1)
                game.apply_structured_action(ControlInteraction(0))
                self.assertEqual(actor.paid_actions_spent_this_turn, 1)
                validate_game(game)

    def test_displacement_with_no_valid_destination_is_blocked(self):
        game = create_headless_game(2, 3, seed=124)
        opponent = game.players[1]
        route = game.selected_map.routes[0]
        occupied = route.posts[0]
        occupied.claim(opponent, "circle")
        opponent.personal_supply_circles = 0
        opponent.general_stock_circles = 0
        opponent.general_stock_squares = 2

        for candidate_route in game.selected_map.routes:
            for post in candidate_route.posts:
                if not post.is_owned():
                    post.required_shape = "square"

        post_slot = next(
            idx
            for idx, post in enumerate(
                post for route in game.selected_map.routes for post in route.posts
            )
            if post is occupied
        )

        ai_mask = game.ai_action_mask()
        self.assertEqual(ai_mask[post_slot], 0)
        self.assertEqual(ai_mask[MAX_POSTS + post_slot], 0)
        self.assert_structured_matches_mask(game)

    def test_move_cannot_strand_a_later_held_piece(self):
        game = create_headless_game(2, 3, seed=124)
        player = game.current_player
        posts = [post for route in game.selected_map.routes for post in route.posts]
        circle_post = next(post for post in posts if post.required_shape == "circle")
        flexible_post = next(post for post in posts if post.required_shape is None)

        for post in posts:
            if post not in (circle_post, flexible_post):
                post.claim(player, post.required_shape or "square")
        player.holding_pieces = [
            ("circle", player, None),
            ("square", player, None),
        ]
        player.pieces_to_pickup = 0

        circle_action = DEFAULT_ACTION_CODEC.decode(MAX_POSTS + posts.index(circle_post))
        flexible_action = DEFAULT_ACTION_CODEC.decode(MAX_POSTS + posts.index(flexible_post))

        with mock.patch.object(
            action_legality, "_MovePlacementFeasibility", wraps=_MovePlacementFeasibility
        ) as feasibility:
            actions = game.get_legal_actions()
        feasibility.assert_called_once_with(game)
        self.assertIn(circle_action, actions)
        self.assertNotIn(flexible_action, actions)
        self.assert_structured_matches_mask(game)

        player.holding_pieces.pop()
        with mock.patch.object(
            action_legality, "_MovePlacementFeasibility", wraps=_MovePlacementFeasibility
        ) as feasibility:
            actions = game.get_legal_actions()
        feasibility.assert_not_called()
        self.assertEqual(
            actions, sorted((circle_action, flexible_action), key=DEFAULT_ACTION_CODEC.encode)
        )
        self.assert_structured_matches_mask(game)

    def test_move_feasibility_matches_uncached_search_across_maps_and_regions(self):
        def uncached_can_finish(game, selected_post):
            player = game.current_player
            remaining_pieces = player.holding_pieces[1:]
            available_posts = [
                post
                for route in game.selected_map.routes
                for post in route.posts
                if post is not selected_post and not post.is_owned()
            ]

            def can_assign(piece_index, posts):
                if piece_index == len(remaining_pieces):
                    return True
                shape, _owner, origin_region = remaining_pieces[piece_index]
                return any(
                    player.is_valid_region_transition(origin_region, post.region)
                    and post.required_shape in (None, shape)
                    and can_assign(piece_index + 1, posts[:index] + posts[index + 1 :])
                    for index, post in enumerate(posts)
                )

            return can_assign(0, available_posts)

        holdings_by_map = {
            1: (("square", None), ("circle", None), ("square", None)),
            2: (("circle", None), ("square", None), ("circle", None)),
            3: (("square", "Wales"), ("circle", "Wales"), ("square", None)),
        }
        for map_num, holdings in holdings_by_map.items():
            with self.subTest(map_num=map_num):
                game = create_headless_game(map_num, 4, seed=8_700 + map_num)
                player = game.current_player
                posts = [post for route in game.selected_map.routes for post in route.posts]
                for post in posts[::7]:
                    post.claim(game.players[1], post.required_shape or "square")
                player.holding_pieces = [
                    (shape, player, origin_region) for shape, origin_region in holdings
                ]
                player.pieces_to_pickup = 0
                solver = _MovePlacementFeasibility(game)

                for post in posts:
                    if post.is_owned():
                        continue
                    self.assertEqual(
                        _can_finish_move_after_placement(game, post, solver),
                        uncached_can_finish(game, post),
                    )

        for map_num in (2, 3):
            with self.subTest(map_num=map_num, dense=True):
                game = create_headless_game(map_num, 5, seed=8_700 + map_num)
                game.set_interactive_errors(False)
                player = game.current_player
                for owner in game.players:
                    for ability in ("Actions", "Bank", "Book", "Privilege", "Keys"):
                        while owner.perform_upgrade(ability):
                            pass
                    if owner is player:
                        owner.book = 3
                    owner.general_stock_squares = 26 - owner.locked_ability_traders
                    owner.general_stock_circles = 4 - owner.locked_ability_merchants
                    owner.personal_supply_squares = owner.personal_supply_circles = 0
                    owner.start_turn()
                posts = [post for route in game.selected_map.routes for post in route.posts]
                generic = next(
                    post for post in posts if post.required_shape is None and post.region is None
                )
                if map_num == 2:
                    first, last = [post for post in posts if post.required_shape == "circle"][:2]
                    pickups = ((first, "circle"), (generic, "square"), (last, "circle"))
                else:
                    first, second = [
                        post for post in posts if post.region == "Wales" and not post.required_shape
                    ][:2]
                    pickups = ((first, "square"), (second, "circle"), (generic, "square"))

                def occupy(owner, post, shape):
                    field = f"general_stock_{shape}s"
                    setattr(owner, field, getattr(owner, field) - 1)
                    post.claim(owner, shape)

                for post, shape in pickups:
                    occupy(player, post, shape)
                for post in posts:
                    if not post.is_owned():
                        shape = post.required_shape or "square"
                        owner = next(
                            p for p in game.players if getattr(p, f"general_stock_{shape}s")
                        )
                        occupy(owner, post, shape)
                validate_game(game)
                for post, shape in pickups:
                    piece = PieceShape.MERCHANT if shape == "circle" else PieceShape.TRADER
                    game.apply_structured_action(PostInteraction(posts.index(post), piece))
                validate_game(game)

                solver = _MovePlacementFeasibility(game)
                expected = {post: uncached_can_finish(game, post) for post, _ in pickups}
                self.assertEqual(set(expected.values()), {False, True})
                self.assertFalse(expected[generic])
                for post, can_finish in expected.items():
                    self.assertEqual(
                        _can_finish_move_after_placement(game, post, solver), can_finish
                    )

    def test_displacement_feasibility_is_reused_for_equivalent_route_pieces(self):
        game = create_headless_game(2, 3, seed=8_704)
        actor, opponent = game.players[:2]
        route = next(
            route
            for route in game.selected_map.routes
            if len(route.posts) >= 2 and game.check_brown_blue_priv(route)
        )
        for post in route.posts[:2]:
            post.claim(opponent, "square")
        actor.personal_supply_squares = max(actor.personal_supply_squares, 3)

        original = action_legality.displacement_can_be_completed
        with mock.patch.object(
            action_legality,
            "displacement_can_be_completed",
            wraps=original,
        ) as feasibility:
            action_legality.mask_post_action(game)

        matching_calls = [
            call
            for call in feasibility.call_args_list
            if call.args[1:] == (route, opponent, "square")
        ]
        self.assertEqual(len(matching_calls), 1)

    def test_exchange_bonus_marker_has_both_structured_stages(self):
        game = create_headless_game(1, 3, seed=124)
        player, opponent = game.players[:2]
        player.bonus_markers = [BonusMarker("ExchangeBonusMarker", owner=player)]
        opponent.used_bonus_markers = [BonusMarker("Move3", owner=opponent)]

        activation = [
            action for action in game.get_legal_actions() if action == BonusMarkerInteraction(5)
        ]
        self.assertEqual(len(activation), 1)
        game.apply_structured_action(activation[0])

        targets = game.get_legal_actions()
        self.assertEqual(targets, [PlayerInteraction(1)])
        game.apply_structured_action(targets[0])

        used_markers = [
            action
            for action in game.get_legal_actions()
            if isinstance(action, BonusMarkerInteraction)
        ]
        self.assertEqual(game.get_legal_actions(), [BonusMarkerInteraction(10)])
        self.assertEqual(used_markers[0], BonusMarkerInteraction(10))
        game.apply_structured_action(used_markers[0])
        self.assert_structured_matches_mask(game)

    def test_exchange_can_take_used_place_adjacent_marker(self):
        game = create_headless_game(1, 3, seed=124)
        player, opponent = game.players[:2]
        player.bonus_markers = [BonusMarker("ExchangeBonusMarker", owner=player)]
        opponent.used_bonus_markers = [BonusMarker("PlaceAdjacent", owner=opponent)]

        game.apply_structured_action(BonusMarkerInteraction(5))
        self.assertEqual(game.get_legal_actions(), [PlayerInteraction(1)])
        game.apply_structured_action(PlayerInteraction(1))
        self.assertEqual(game.get_legal_actions(), [BonusMarkerInteraction(8)])
        game.apply_structured_action(BonusMarkerInteraction(8))

        self.assertEqual([marker.type for marker in player.bonus_markers], ["PlaceAdjacent"])
        self.assertEqual(
            [marker.type for marker in opponent.used_bonus_markers],
            ["ExchangeBonusMarker"],
        )
        self.assertFalse(game.waiting_for_bm_exchange_bm)

    def test_exchange_last_opponent_and_marker_type_fit_reserved_family(self):
        game = create_headless_game(1, 5, seed=124)
        target = game.players[-1]
        target.used_bonus_markers = [BonusMarker("BlockTradeRoute", owner=target)]
        game.waiting_for_bm_exchange_bm = True
        game.exchange_target_player = target

        actions = [
            action
            for action in game.get_legal_actions()
            if isinstance(action, BonusMarkerInteraction)
        ]
        self.assertEqual(actions, [BonusMarkerInteraction(40)])
        self.assertEqual(DEFAULT_ACTION_CODEC.encode(actions[0]), 632)


if __name__ == "__main__":
    unittest.main()
