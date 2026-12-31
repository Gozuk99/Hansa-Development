"""A partial claim needs one piece, but the rest of Book can still be useful."""

from copy import deepcopy
import pickle
from unittest import TestCase

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.adaptive_route_candidates import CandidateBudget, generate_route_candidates
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.route_planning import step_matches
from game.strategic_coach import recovery_plan
from tests.test_strategic_coach import apply, legal


class SplitMoveTests(TestCase):
    def test_full_book_can_complete_one_post_and_prepare_other_routes(self):
        for map_num in (1, 2, 3):
            for player_count in (3, 4, 5):
                with self.subTest(map=map_num, players=player_count):
                    game = create_headless_game(map_num, player_count, seed=712)
                    player = game.current_player
                    player.book = 5
                    player.general_stock_circles += 3  # Released Book-track merchants.
                    player.general_stock_squares += player.personal_supply_squares
                    player.personal_supply_squares = 0
                    player.general_stock_circles += player.personal_supply_circles
                    player.personal_supply_circles = 0
                    routes = game.selected_map.routes
                    target_slot, target = next(
                        (i, r)
                        for i, r in enumerate(routes)
                        if r.region is None
                        and not r.permanent_bonus_marker
                        and all(p.required_shape in (None, "square") for p in r.posts)
                        and any(
                            c.has_empty_office()
                            and player.player_can_claim_office(c.get_next_open_office_color())
                            and c.get_next_open_office_shape() == "square"
                            for c in r.cities
                        )
                    )
                    for post in target.posts[:-1]:
                        post.claim(player, "square")
                        player.general_stock_squares -= 1
                    donors = [
                        r.posts[0]
                        for r in sorted(routes, key=lambda r: -len(r.posts))
                        if r is not target
                        and r.region is None
                        and len(r.posts) >= 3
                        and not r.bonus_marker
                        and not r.permanent_bonus_marker
                        and not any(c.upgrade_city_type for c in r.cities)
                        and r.posts[0].required_shape in (None, "square")
                    ][:5]
                    self.assertEqual(len(donors), 5)
                    for post in donors:
                        post.claim(player, "square")
                        player.general_stock_squares -= 1
                    self.assertGreaterEqual(player.general_stock_squares, 0)
                    game.turn_number = player_count + 1
                    game.round_number = 2
                    validate_game(game)
                    original = pickle.dumps(game)
                    options = dict(
                        requested_routes=(target_slot,),
                        legal_for_board=legal,
                        max_routes=1,
                    )
                    old = generate_route_candidates(game, **options)
                    self.assertFalse(any(p.method == "move" for p in old))
                    new = generate_route_candidates(
                        game, split_move=True, budget=CandidateBudget(), **options
                    )
                    proof = next(
                        p
                        for p in new
                        if p.method == "move" and p.status == "certified" and not p.pending_claim
                    )
                    self.assertEqual(len(proof.steps), 11)
                    self.assertEqual(proof.paid, 2)
                    self.assertEqual(pickle.dumps(game), original)
                    moved_to = [CODEC.decode(i).post_slot for i in proof.steps[5:10]]
                    self.assertEqual(sum(game.post_context(i)[0] is target for i in moved_to), 1)
                    hidden = deepcopy(game)
                    hidden.selected_map.bonus_marker_pool.reverse()
                    self.assertEqual(
                        new, generate_route_candidates(hidden, split_move=True, **options)
                    )
                    for step in proof.bindings:
                        self.assertTrue(step_matches(game, step, legal(game)))
                        apply(game, step.action_index)
                    self.assertTrue(all(post.owner is None for post in target.posts))
                    self.assertEqual(player.paid_actions_spent_this_turn, 2)

                    # Reserve pieces do not invalidate a certified Move–Claim.
                    if player.general_stock_squares + player.general_stock_circles > 0:
                        restored = pickle.loads(original)
                        selected = recovery_plan(restored, legal)
                        self.assertIsNotNone(selected)
                        self.assertEqual(len(selected.steps), 11)
