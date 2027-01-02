"""Engine-backed same-turn marker exhaustion proofs and negative controls."""

from copy import deepcopy
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    BonusMarkerInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from game.tactical_finish import find_tactical_finish
from map_data.map_attributes import BonusMarker
from tests.test_marker_resolution import spend_fixture_piece


def fixture(map_num, players, kinds, *, remaining=2, held=None, losing=False):
    game = create_headless_game(map_num, players, seed=126)
    actor = game.current_player
    actor.messages_enabled = False
    routes = [(i, r) for i, r in enumerate(game.selected_map.routes) if r.bonus_marker]
    pool = game.selected_map.bonus_marker_pool
    for _, route in routes:
        pool.append(route.bonus_marker.type)
        route.bonus_marker = None
        route.has_bonus_marker = False
    for (_, route), kind in zip(routes, kinds, strict=True):
        pool.remove(kind)
        route.bonus_marker = BonusMarker(kind)
        route.has_bonus_marker = True
        for post in route.posts[:-1]:
            spend_fixture_piece(actor, "square")
            post.claim(actor, "square")
    if held:
        pool.remove(held)
        actor.bonus_markers.append(BonusMarker(held, actor))
    i = 0
    while len(pool) > remaining:
        kind = pool.pop(0)
        owner = game.players[1] if losing else game.players[0 if i < 6 else 1 + (i % (players - 1))]
        owner.used_bonus_markers.append(BonusMarker(kind, owner))
        i += 1
    actor.score = 3
    if losing:
        game.players[1].score = 19
    validate_game(game)
    validate_loaded_game(game)
    return game, [i for i, _ in routes]


def apply(game, action):
    assert action in game.get_legal_actions()
    game.apply_structured_action(action)
    validate_game(game)


def witness(game, routes, kinds, *, held=None):
    """An independent ordinary placement/claim line, without calling the search."""
    replay = deepcopy(game)
    if held:
        apply(replay, BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[held]))
    needed = len(replay.selected_map.bonus_marker_pool) + 1
    for j, (slot, kind) in enumerate(zip(routes[:needed], kinds[:needed], strict=True)):
        route = replay.selected_map.routes[slot]
        post_slot = next(
            i for i, (r, p) in enumerate(replay._post_catalogue) if r is route and p.owner is None
        )
        apply(replay, PostInteraction(post_slot, PieceShape.TRADER))
        apply(replay, RouteInteraction(slot, 0))
        if j + 1 < needed and kind in ("3Actions", "4Actions"):
            apply(replay, BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[kind]))
    assert replay.game_end and replay.bonus_pool_exhausted_during_claim
    assert max(p.score for p in replay.players) < 20
    validate_loaded_game(replay)
    return replay


class TacticalMarkerExhaustionTests(unittest.TestCase):
    def check_proof(self, game, routes, kinds, *, held=None):
        needed = len(game.selected_map.bonus_marker_pool) + 1
        manual = witness(game, routes, kinds, held=held)
        self.assertEqual(manual.end_the_game(), [manual.current_player])
        before = game.projected_scores()
        legal = game.get_legal_actions()
        rng = game.rng.getstate()
        pool = tuple(game.selected_map.bonus_marker_pool)
        proof = find_tactical_finish(game, max_seconds=2)
        self.assertIsNotNone(proof)
        replay = deepcopy(game)
        claims = 0
        for index in proof.action_indices:
            action = CODEC.decode(index)
            claims += isinstance(action, RouteInteraction)
            apply(replay, action)
        self.assertEqual(claims, needed)
        self.assertTrue(replay.game_end and replay.bonus_pool_exhausted_during_claim)
        self.assertEqual(replay.end_the_game(), [replay.current_player])
        self.assertEqual(proof.final_scores, tuple(p.final_score for p in replay.players))
        self.assertLess(max(p.score for p in replay.players), 20)
        validate_loaded_game(replay)
        self.assertEqual(game.projected_scores(), before)
        self.assertEqual(game.get_legal_actions(), legal)
        self.assertEqual(game.rng.getstate(), rng)
        self.assertEqual(tuple(game.selected_map.bonus_marker_pool), pool)
        self.assertFalse(game.game_end)
        shuffled = deepcopy(game)
        shuffled.selected_map.bonus_marker_pool.reverse()
        self.assertEqual(proof, find_tactical_finish(shuffled, max_seconds=2))

    def test_three_claims_with_acquired_action_grants_all_maps_and_player_counts(self):
        for map_num in (1, 2, 3):
            for players in (3, 4, 5):
                for kinds in (
                    ("4Actions", "SwapOffice", "PlaceAdjacent"),
                    ("3Actions", "3Actions", "PlaceAdjacent"),
                ):
                    with self.subTest(map_num=map_num, players=players, kinds=kinds):
                        game, routes = fixture(map_num, players, kinds)
                        self.check_proof(game, routes, kinds)

    def test_two_or_three_claims_with_held_grant(self):
        kinds = ("Move3", "SwapOffice", "PlaceAdjacent")
        for remaining, held in ((1, "3Actions"), (2, "4Actions")):
            for map_num in (1, 2, 3):
                for players in (3, 4, 5):
                    with self.subTest(map_num=map_num, players=players, remaining=remaining):
                        game, routes = fixture(
                            map_num, players, kinds, remaining=remaining, held=held
                        )
                        self.check_proof(game, routes, kinds, held=held)

    def test_losing_exhaustion_and_expired_budget_are_not_returned(self):
        kinds = ("3Actions", "3Actions", "PlaceAdjacent")
        for map_num in (1, 2, 3):
            for players in (3, 4, 5):
                with self.subTest(map_num=map_num, players=players):
                    game, routes = fixture(map_num, players, kinds, losing=True)
                    manual = witness(game, routes, kinds)
                    self.assertNotIn(manual.current_player, manual.end_the_game())
                    self.assertIsNone(find_tactical_finish(game, max_seconds=0.4))
                    self.assertIsNone(find_tactical_finish(game, max_lines=0))
                    self.assertIsNone(find_tactical_finish(game, should_stop=lambda: True))

    def test_ready_ordinary_endings_keep_the_small_budget(self):
        from tests.near_term_fixtures import shared_near_term_win
        from training.balanced_state_generator import EndingCondition

        for seed, ending in (
            (8, EndingCondition.NEAR_COMPLETED_CITIES),
            (14_000_042, EndingCondition.NEAR_SCORE),
        ):
            with self.subTest(ending=ending):
                game = shared_near_term_win(seed, ending_condition=ending, max_attempts=2).game
                game.set_interactive_errors(False)
                proof = find_tactical_finish(game, max_seconds=3)
                self.assertIsNotNone(proof)
                for index in proof.action_indices[:-1]:
                    apply(game, CODEC.decode(index))
                # Preserve all marker types while making exhaustion a competing route.
                pool = game.selected_map.bonus_marker_pool
                while len(pool) > 2:
                    game.current_player.used_bonus_markers.append(
                        BonusMarker(pool.pop(), game.current_player)
                    )
                validate_loaded_game(game)
                self.assertGreater(len(pool), 0)
                result = find_tactical_finish(game, max_lines=4, max_seconds=2)
                self.assertIsNotNone(result)
                self.assertEqual(len(result.action_indices), 1)
                apply(game, CODEC.decode(result.action_indices[0]))
                self.assertTrue(game.game_end)
                self.assertFalse(game.bonus_pool_exhausted_during_claim)
                self.assertEqual(game.end_the_game(), [game.current_player])
