"""East–West plans require legal connections and public information."""

from copy import deepcopy
import pickle
from unittest import TestCase, mock

from game.east_west_planning import (
    one_gap_cities,
    ready_east_west_plan,
    city_weights,
    token_costs,
    path,
)
from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.structured_actions import RouteInteraction
from game.invariants import validate_game
from map_data.map_attributes import BonusMarker
from tests.test_marker_resolution import spend_fixture_piece
from game.route_planning import step_matches
from game.game_runner import create_headless_game
from tests.test_strategic_coach import apply, legal
from training.targeted_state_generator import EndGameScenario, GenerationRequest, generate_state


def set_actor(game, seat):
    for player in game.players:
        player.actions_remaining = 0
        player.ending_turn = False
    game.current_player_index = game.active_player = seat
    game.current_player = game.players[seat]
    game.current_player.start_turn(extra_actions=int(game.OneActionOwner is game.current_player))
    game.turn_number = (game.round_number - 1) * len(game.players) + seat + 1
    if game.map_num == 3:
        game.current_player.refresh_map3_priv_actions(game)


class EastWestPlanningTests(TestCase):
    def test_short_and_long_existing_networks(self):
        for map_num in (1, 2, 3):
            for count in (3, 4, 5):
                for length in ("short", "long"):
                    with self.subTest(map=map_num, players=count, path=length):
                        with mock.patch("training.targeted_state_generator.pause_training"):
                            fixture = generate_state(
                                GenerationRequest(
                                    59110 + 10 * map_num + count,
                                    EndGameScenario.EAST_WEST,
                                    map_num,
                                    count,
                                    use_mission_cards=False,
                                    use_emperors_favour=False,
                                    use_promo_markers=False,
                                    score_range=(5, 9),
                                    east_west_path_length=length,
                                    prepared_route_full=True,
                                )
                            )
                        board = fixture.game
                        for player in board.players:
                            player.actions_remaining = 0
                            player.ending_turn = False
                        seat = fixture.prepared_player_index
                        board.current_player_index = board.active_player = seat
                        board.current_player = board.players[seat]
                        board.current_player.start_turn(
                            extra_actions=int(board.OneActionOwner is board.current_player)
                        )
                        board.turn_number = (board.round_number - 1) * len(board.players) + seat + 1
                        if map_num == 3:
                            board.current_player.refresh_map3_priv_actions(board)
                        # The generator deliberately prepares a known goal for
                        # the current seat, regardless of the seat number.
                        self.assertTrue(one_gap_cities(board, board.current_player))
                        before = pickle.dumps(board)
                        plan = ready_east_west_plan(board, legal(board), legal)
                        self.assertIsNotNone(plan)
                        self.assertEqual(before, pickle.dumps(board))
                        hidden = deepcopy(board)
                        hidden.selected_map.bonus_marker_pool.reverse()
                        self.assertEqual(plan, ready_east_west_plan(hidden, legal(hidden), legal))
                        terminal_preview = ready_east_west_plan(
                            board, legal(board), legal, only_terminal_win=True
                        )
                        actor = board.current_player
                        for step in plan:
                            self.assertTrue(step_matches(board, step, legal(board)))
                            apply(board, step.action_index)
                        if not board.game_end:
                            self.assertIsNone(terminal_preview)
                        self.assertIn(actor, board.players_who_completed_east_west)
                        self.assertEqual(actor.score >= 7, True)

    def test_defended_connection_can_use_held_or_visible_place_adjacent(self):
        cases = (
            (1, 59410, "Brunswick", ("Minden", "Brunswick"), ("Osnabruck", "Bremen")),
            (2, 59512, "Mismar", ("Waren", "Mismar"), ("Stettin", "Kulm")),
            (3, 59626, "Nottingham", ("Norwich", "Nottingham"), ("Lancaster", "Richmond")),
        )
        for m, seed, gap_name, defender_route, marker_route in cases:
            with self.subTest(map=m):
                with mock.patch("training.targeted_state_generator.pause_training"):
                    generated = generate_state(
                        GenerationRequest(
                            seed,
                            EndGameScenario.EAST_WEST,
                            m,
                            3,
                            use_mission_cards=False,
                            use_emperors_favour=False,
                            use_promo_markers=False,
                            score_range=(5, 9),
                            east_west_path_length="short",
                            prepared_route_full=True,
                        ),
                        max_attempts=300,
                    )
                board = generated.game
                actor = generated.prepared_player_index
                set_actor(board, actor)
                self.assertIsNotNone(ready_east_west_plan(board, legal(board), legal))
                set_actor(board, (actor + 1) % 3)
                route = next(
                    r
                    for r in board.selected_map.routes
                    if tuple(c.name for c in r.cities) == defender_route
                )
                gap = next(c for c in route.cities if c.name == gap_name)
                shape = gap.get_next_open_office_shape()
                shapes = [p.required_shape or "square" for p in route.posts]
                if shape not in shapes:
                    j = next(j for j, p in enumerate(route.posts) if p.required_shape is None)
                    shapes[j] = shape
                for post, sh in zip(route.posts, shapes, strict=True):
                    spend_fixture_piece(board.current_player, sh)
                    post.claim(board.current_player, sh)
                claim = CODEC.encode(
                    RouteInteraction(
                        board.selected_map.routes.index(route), route.cities.index(gap) + 1
                    )
                )
                apply(board, claim)
                set_actor(board, actor)
                self.assertTrue(one_gap_cities(board, board.current_player))
                self.assertIsNone(ready_east_west_plan(board, legal(board), legal))
                blocked_cost = path(
                    board,
                    city_weights(board, board.current_player),
                    token_costs(board, board.current_player),
                )[0]
                held = deepcopy(board)
                self.assertIn("PlaceAdjacent", held.selected_map.bonus_marker_pool)
                held.selected_map.bonus_marker_pool.remove("PlaceAdjacent")
                held.current_player.bonus_markers.append(
                    BonusMarker("PlaceAdjacent", owner=held.current_player)
                )
                held_cost = path(
                    held,
                    city_weights(held, held.current_player),
                    token_costs(held, held.current_player),
                )[0]
                self.assertLess(held_cost, blocked_cost)
                plan = ready_east_west_plan(held, legal(held), legal)
                self.assertIsNotNone(plan)
                self.assertEqual(len(plan), 2)
                before = held.east_west_completed_count
                for step in plan:
                    self.assertTrue(step_matches(held, step, legal(held)))
                    apply(held, step.action_index)
                self.assertEqual(held.east_west_completed_count, before + 1)
                # A visible claimable marker provides the same bypass without
                # assuming anything about the next marker draw.
                fetch = deepcopy(board)
                visible = next(
                    r
                    for r in fetch.selected_map.routes
                    if tuple(c.name for c in r.cities) == marker_route
                )
                if visible.bonus_marker.type != "PlaceAdjacent":
                    fetch.selected_map.bonus_marker_pool.remove("PlaceAdjacent")
                    fetch.selected_map.bonus_marker_pool.append(visible.bonus_marker.type)
                    visible.bonus_marker = BonusMarker("PlaceAdjacent")
                for post in visible.posts:
                    if post.owner is None:
                        shape = post.required_shape or "square"
                        spend_fixture_piece(fetch.current_player, shape)
                        post.claim(fetch.current_player, shape)
                validate_game(fetch)
                plan = ready_east_west_plan(fetch, legal(fetch), legal)
                self.assertIsNotNone(plan)
                self.assertEqual(len(plan), 3)
                before = fetch.east_west_completed_count
                for step in plan:
                    self.assertTrue(step_matches(fetch, step, legal(fetch)))
                    apply(fetch, step.action_index)
                self.assertEqual(fetch.east_west_completed_count, before + 1)

    def test_no_existing_connection_goal_on_fresh_board(self):
        for map_num in (1, 2, 3):
            board = create_headless_game(map_num, 3, seed=712)
            before = pickle.dumps(board)
            self.assertIsNone(ready_east_west_plan(board, legal(board), legal))
            self.assertEqual(before, pickle.dumps(board))
