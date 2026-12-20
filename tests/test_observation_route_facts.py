import unittest
from unittest import mock

import torch

from ai.observation_encoder import ObservationEncoder
from game.game_actions import move_action
from game.game_runner import create_headless_game
from game.structured_actions import PostInteraction
from game.turn_state import TurnPhase


class ObservationRouteFactsTests(unittest.TestCase):
    @staticmethod
    def _facts(encoder, game, route):
        slot = game.selected_map.routes.index(route)
        start = encoder.ROUTE_FACTS_START + slot * 3
        return tuple(encoder.get_game_state(game)[start : start + 3].tolist())

    def test_all_maps_and_player_counts_share_legality_and_zero_padding(self):
        for map_num in (1, 2, 3):
            for players in (3, 4, 5):
                with self.subTest(map=map_num, players=players):
                    game = create_headless_game(map_num, players, seed=124)
                    encoder = ObservationEncoder()
                    route = next(
                        route for route in game.selected_map.routes if route.region is None
                    )
                    route.posts[0].claim(
                        game.current_player, route.posts[0].required_shape or "square"
                    )
                    route.posts[1].claim(game.players[1], route.posts[1].required_shape or "square")
                    expected_mask = game.ai_action_mask()
                    with mock.patch.object(
                        game, "get_legal_actions", wraps=game.get_legal_actions
                    ) as legal:
                        observation = encoder.build(game)
                        legal.assert_called_once_with()
                    self.assertTrue(
                        torch.equal(
                            observation.legal_action_mask,
                            torch.tensor(expected_mask, dtype=torch.uint8),
                        )
                    )

                    actions = game.get_legal_actions()
                    post_choices = {a.post_slot for a in actions if isinstance(a, PostInteraction)}
                    first = 0
                    for slot, entry in enumerate(game.selected_map.routes):
                        posts = entry.posts
                        expected = [
                            sum(post.owner is game.current_player for post in posts),
                            sum(not post.is_owned() for post in posts),
                            sum(
                                not post.is_owned() and first + n in post_choices
                                for n, post in enumerate(posts)
                            ),
                        ]
                        start = encoder.ROUTE_FACTS_START + slot * 3
                        self.assertEqual(observation.features[start : start + 3].tolist(), expected)
                        first += len(posts)
                    route_tail = encoder.ROUTE_FACTS_START + len(game.selected_map.routes) * 3
                    self.assertFalse(
                        observation.features[route_tail : encoder.SEAT_FACTS_START].any()
                    )

    def test_britannia_permission_and_block_cost_change_placeable_not_vacant(self):
        game = create_headless_game(3, 3, seed=124)
        encoder = ObservationEncoder()
        player = game.current_player
        route = next(
            route
            for route in game.selected_map.routes
            if route.region == "Wales" and any(p.required_shape is None for p in route.posts)
        )
        player.brown_priv_count = player.london_priv_count = 0
        player.personal_supply_squares = 1
        player.personal_supply_circles = 0
        self.assertEqual(self._facts(encoder, game, route), (0, len(route.posts), 0))
        player.brown_priv_count = 1
        self.assertGreater(self._facts(encoder, game, route)[2], 0)
        route.block_marker_owners.append(game.players[1])
        self.assertEqual(self._facts(encoder, game, route), (0, len(route.posts), 0))
        player.personal_supply_squares += 1
        self.assertGreater(self._facts(encoder, game, route)[2], 0)

    def test_dual_shape_counts_one_post_and_move_destinations_are_not_placement(self):
        game = create_headless_game(1, 3, seed=124)
        encoder = ObservationEncoder()
        player = game.current_player
        route = next(
            r for r in game.selected_map.routes if all(p.required_shape is None for p in r.posts)
        )
        player.personal_supply_circles = 1
        self.assertEqual(self._facts(encoder, game, route), (0, len(route.posts), len(route.posts)))
        route.posts[0].claim(player, "square")
        route_slot = game.selected_map.routes.index(route)
        start = encoder.ROUTE_FACTS_START + route_slot * 3
        nonacting = encoder.get_game_state(game, observer_index=1)
        self.assertEqual(nonacting[start : start + 3].tolist(), [0, len(route.posts) - 1, 0])
        move_action(game, route.posts[0])
        self.assertIs(game.turn_phase, TurnPhase.MOVE_PIECES)
        self.assertTrue(any(isinstance(a, PostInteraction) for a in game.get_legal_actions()))
        self.assertEqual(self._facts(encoder, game, route), (0, len(route.posts), 0))
