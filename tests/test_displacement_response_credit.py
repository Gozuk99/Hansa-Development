"""Actual manually chosen response destinations share only the existing claim pool."""

from copy import deepcopy
import unittest

from game.game_runner import create_headless_game
from game.invariants import validate_game
from tests import test_self_play_training as sp_tests
from tests.test_map3_equal_place_exceptions import occupy_office
from training.linked_setup_credit import linked_credits
from training.self_play import assign_training_targets

FREE = (38, 57, 87, 88, 98, 99, 38, 45, 46, 100, 328)
PAID = (45, 46, 87, 88, 98, 99, 100, 101, 328)
ABANDONED = (38, 57, 87, 88, 98, 99, 38, 41, 42, 100, 45, 46, 90, 91, 102, 103, 101, 104, 328)


def start(*, losing=False, score=19, mandatory_one_route=False):
    game = create_headless_game(3, 4, seed=124)
    player, rival = game.players[:2]
    occupy_office(game.selected_map.routes[14].cities[1], player)
    player.perform_upgrade("Privilege")
    player.perform_upgrade("Privilege")
    player.score = score
    player.refresh_map3_priv_actions(game)
    if losing:
        occupy_office(game.selected_map.routes[14].cities[0], rival)
        rival.score = 19
        rival.refresh_map3_priv_actions(game)
    if mandatory_one_route:
        # Remove every alternative ordinary trader destination adjacent to
        # Carlisle–Richmond except the two interchangeable Lancaster posts.
        for route, slot, actor in ((13, 2, 1), *((15, k, 2) for k in range(4))):
            owner = game.players[actor]
            game.selected_map.routes[route].posts[slot].claim(owner, "square")
            owner.general_stock_squares -= 1
    validate_game(game)
    return game


class DisplacementResponseCreditTests(unittest.TestCase):
    def collect(self, game, trace, *, completed=True, automatic=()):
        trial = deepcopy(game)
        for index in trace:
            self.assertTrue(trial.ai_action_mask()[index], (index, trial.turn_phase))
            trial.apply_ai_action(index)
            validate_game(trial)
        trajectory = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, trace, completed=completed, automatic_trace_positions=automatic
        )
        return trial, trajectory, linked_credits(trajectory.decisions)

    def test_free_paid_claim_same_credit_winning_and_losing(self):
        for losing in (False, True):
            for trace, expected, forced, kind in (
                (FREE, {7: 12.5, 8: 12.5}, 2, "response"),
                (PAID, {0: 12.5, 1: 12.5}, 0, "place"),
            ):
                with self.subTest(losing=losing, kind=kind):
                    game, result, credit = self.collect(start(losing=losing), trace)
                    self.assertEqual(game.projected_scores(), (27, 29 if losing else 0, 0, 0))
                    self.assertEqual(credit, expected)
                    claim = result.decisions[-1]
                    self.assertEqual(claim.immediate_reward, 550)
                    self.assertEqual(claim.setup_claim_forced_posts, forced)
                    self.assertEqual({kind for _, kind, _ in claim.setup_claim_receipts}, {kind})
                    targets = assign_training_targets(
                        result.decisions, result.terminal_rewards, 0.99
                    )
                    for row in expected:
                        self.assertEqual(targets[row].immediate_reward, 0)
                        self.assertEqual(targets[row].reward_to_go, 12.5 if losing else 2834)
                    if kind == "response":
                        self.assertNotIn(0, credit)  # Being kicked did not earn anything.
                        self.assertNotIn(6, credit)  # Attacker never earns defender's credit.

    def test_unclaimed_destinations_have_no_credit(self):
        _, result, credit = self.collect(start(losing=True), ABANDONED)
        self.assertEqual(credit, {10: 12.5, 11: 12.5})
        self.assertEqual(result.decisions[-1].setup_claim_forced_posts, 0)
        self.assertNotIn(7, credit)
        self.assertNotIn(8, credit)

    def test_same_land_route_mandatory_is_forced_but_optional_decline_is_real(self):
        game = start(losing=True, mandatory_one_route=True)
        probe = deepcopy(game)
        for i in FREE[:7]:
            probe.apply_ai_action(i)
        self.assertEqual(
            {i for i, legal in enumerate(probe.ai_action_mask()) if legal}, {45, 46, 728}
        )
        probe.apply_ai_action(45)
        self.assertEqual({i for i, legal in enumerate(probe.ai_action_mask()) if legal}, {46, 736})
        _, result, credit = self.collect(game, FREE)
        self.assertEqual(credit, {8: 25})
        self.assertEqual(result.decisions[-1].setup_claim_forced_posts, 2)
        self.assertNotIn(7, credit)

    def test_mixed_claim_pool_never_crosses_players(self):
        game = create_headless_game(1, 3, seed=124)
        trace = (0, 1, 2, 3, 4, 5, 2, 6, 7, 296, 8, 301)
        _, result, credit = self.collect(game, trace, completed=False)
        self.assertAlmostEqual(sum(credit.values()), 50)
        self.assertEqual(
            result.decisions[9].setup_claim_receipts,
            ((0, "place", (0,)), (1, "place", (1,)), (6, "displace", (6,))),
        )
        self.assertEqual(
            result.decisions[11].setup_claim_receipts, ((7, "response", (8,)), (10, "place", (10,)))
        )
        self.assertNotIn(7, credit)
        self.assertEqual(credit[8], 12.5)
        self.assertEqual(credit[10], 12.5)

    def test_later_claim_cannot_reuse_response_pool(self):
        trace = FREE + (58, 737, 269, 90, 91, 102, 103, 101, 104, 337)
        _, result, credit = self.collect(start(score=0), trace, completed=False)
        self.assertEqual(
            result.decisions[10].setup_claim_receipts,
            ((7, "response", (7, 8)),),
        )
        self.assertEqual(
            result.decisions[-1].setup_claim_receipts, ((1, "place", (1,)), (11, "place", (11,)))
        )
        self.assertEqual(credit, {7: 12.5, 8: 12.5, 1: 12.5, 11: 12.5})


class ResponseProvenanceTests(unittest.TestCase):
    def test_removed_returned_or_scripted_destinations_cannot_create_claim_credit(self):
        from game.structured_actions import PieceShape, PostInteraction, RouteInteraction
        from game.turn_state import TurnPhase
        from training.linked_setup_credit import SetupTracker
        from types import SimpleNamespace

        class Post:
            owner = None
            owner_piece_shape = None

        actor = SimpleNamespace(order=1)
        enemy = SimpleNamespace(order=2)
        for case in (
            "returned",
            "unknown_origin",
            "removed",
            "filler",
            "useless",
            "moved",
            "retained",
        ):
            with self.subTest(case=case):
                posts = [Post() for _ in range(4)]
                contexts = [(i // 2, None, p) for i, p in enumerate(posts)]
                tracker = SetupTracker(contexts)

                def change(i, who, row, *, phase=TurnPhase.DISPLACEMENT, **kwargs):
                    p = posts[i]
                    starts = kwargs.pop("starts", False)
                    progress = kwargs.pop("progress", False)
                    filler = kwargs.pop("filler", False)
                    finish = kwargs.pop("finish", False)
                    spent = kwargs.pop("spent", False)
                    response = kwargs.pop("response", False)
                    observing = kwargs.pop("observing", 0)
                    saved = tracker.before(
                        PostInteraction(i, PieceShape.TRADER),
                        phase,
                        observing,
                        row,
                        contexts[i],
                        starts,
                        progress,
                        filler,
                        **kwargs,
                    )
                    p.owner = who
                    p.owner_piece_shape = "square" if who else None
                    tracker.after(
                        saved,
                        spent=spent,
                        normal_complete=finish,
                        equivalent=False,
                        beneficial=False,
                        response_complete=response,
                    )

                if case == "returned":
                    posts[0].owner, posts[0].owner_piece_shape = actor, "square"
                    change(0, None, 0)  # fallback pickup: no destination lesson
                change(
                    1,
                    actor,
                    1,
                    response_choice=True,
                    response_from_board=case in ("returned", "unknown_origin"),
                    filler=case == "filler",
                    response=True,
                )
                if case == "removed":
                    change(1, enemy, 2, phase=TurnPhase.ACTIONS, observing=1)
                if case == "moved":
                    change(1, None, 2, phase=TurnPhase.ACTIONS, starts=True)
                    change(
                        2,
                        actor,
                        3,
                        phase=TurnPhase.MOVE_PIECES,
                        progress=True,
                        finish=True,
                        spent=True,
                    )
                saved = tracker.before(
                    RouteInteraction(0, 0), TurnPhase.ACTIONS, 0, 4, None, False, False, False
                )
                for p in posts[:2]:
                    p.owner = p.owner_piece_shape = None
                receipts = tracker.after(
                    saved,
                    spent=True,
                    normal_complete=False,
                    equivalent=False,
                    beneficial=case != "useless",
                    response_complete=False,
                )
                if case == "retained":
                    self.assertEqual(receipts, ((1, "response", (1,)),))
                else:
                    self.assertFalse(receipts)
                self.assertNotIn(posts[1], tracker.tags)

    def test_semantic_choice_uses_exact_maritime_location_and_shape(self):
        from game.action_codec import DEFAULT_ACTION_CODEC as codec
        from game.structured_actions import PieceShape, PostInteraction, SupplyInteraction
        from training.linked_setup_credit import voluntary_displacement_destination
        from types import SimpleNamespace

        game = create_headless_game(3, 4, seed=124)
        contexts = tuple(
            (route_slot, route, post)
            for route_slot, route in enumerate(game.selected_map.routes)
            for post in route.posts
        )
        circle_1 = PostInteraction(35, PieceShape.MERCHANT)
        circle_2 = PostInteraction(36, PieceShape.MERCHANT)
        land_1 = PostInteraction(45, PieceShape.TRADER)
        land_2 = PostInteraction(46, PieceShape.TRADER)
        other_shape = PostInteraction(45, PieceShape.MERCHANT)
        source = SupplyInteraction(0)
        check = lambda action, *alternatives: voluntary_displacement_destination(
            action, tuple(map(codec.encode, (action, *alternatives))), contexts
        )
        self.assertTrue(check(circle_1, circle_2))
        self.assertFalse(check(land_1, land_2, source))
        self.assertTrue(check(land_1, other_shape))
        self.assertTrue(check(land_1, circle_1))
        contexts[land_1.post_slot][2].owner = SimpleNamespace(order=1)
        self.assertFalse(check(land_1, land_2))  # occupied fallback pickup
