import random
import unittest
from copy import deepcopy
from functools import cache

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_runner import ReplayRecord, create_headless_game, select_progress_action
from game.invariants import validate_game
from game.structured_actions import (
    ControlInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from notation.export_base import _move_item, export_base_game
from notation.htn import HTNError, parse
from notation.replay import replay
from notation.setup import board_addresses
from tests.test_htn_export_base import board_ownership

from tests.htn_fixtures import LEGACY_RULES, rules_of


def completed_rotation_game():
    record, finished = _completed_rotation_game()
    # Preserve the original played board; each caller gets an independent copy.
    return record, deepcopy(finished)


@cache
def _completed_rotation_game():
    game = create_headless_game(2, 3, 125, **LEGACY_RULES)
    # Reach turn 10 through ordinary legal actions. Seat 1 has upgraded Book
    # and filled Malmö–Visby with a merchant, trader, and merchant.
    trace = [
        69,
        70,
        78,
        77,
        178,
        59,
        71,
        464,
        281,
        167,
        737,
        264,
        58,
        333,
        737,
        283,
        130,
        10,
        45,
        47,
        84,
        82,
        132,
    ]
    for index in trace:
        game.apply_ai_action(index)
        validate_game(game)
    _, posts = board_addresses(game)
    a, b, c = (posts[address] for address in ("MAL-VIS.2", "MAL-VIS.1", "MAL-VIS.3"))
    merchant, trader = PieceShape.MERCHANT, PieceShape.TRADER
    actions = (
        PostInteraction(a, merchant),
        PostInteraction(b, trader),
        PostInteraction(c, merchant),
        PostInteraction(b, merchant),
        PostInteraction(c, trader),
        PostInteraction(a, merchant),
    )
    for action in actions:
        game.apply_structured_action(action)
        validate_game(game)
        trace.append(DEFAULT_ACTION_CODEC.encode(action))
    assert game.players[0].paid_move_actions_spent_this_turn == 1

    rng = random.Random(125)
    for _ in range(500):
        if game.game_end:
            return ReplayRecord(2, 3, 125, tuple(trace), **rules_of(game)), game
        standard = [
            action
            for action in game.get_legal_actions()
            if isinstance(action, (IncomeInteraction, ControlInteraction))
            or (
                isinstance(action, PostInteraction)
                and not game.post_context(action.post_slot)[1].owner
                and not game.post_context(action.post_slot)[0].has_permanent_bm_type
            )
            or (
                isinstance(action, RouteInteraction)
                and not game.selected_map.routes[action.route_slot].has_permanent_bm_type
            )
        ]
        index = select_progress_action(
            game, [DEFAULT_ACTION_CODEC.encode(action) for action in standard], rng
        )
        game.apply_ai_action(index)
        validate_game(game)
        trace.append(index)
    raise AssertionError("Rotation fixture did not finish")


class HTNRotationExportTests(unittest.TestCase):
    def test_completed_rotation_uses_a_pivot_the_merchant_post_allows(self):
        record, played = completed_rotation_game()
        text = export_base_game(record)
        move = "M MAL-VIS.1<>MAL-VIS.3 MAL-VIS.1<>MAL-VIS.2"
        self.assertIn(move, text)
        after_rotation = []
        arrivals = []
        item_arrivals = []

        def arrival(*event):
            item_arrivals.append(event)

        def check_move(game, item):
            if item.text == move:
                arrivals.extend(item_arrivals)
            item_arrivals.clear()
            if item.text != move:
                return
            _, posts = board_addresses(game)
            rotated = [
                game.post_context(posts[address])[1]
                for address in ("MAL-VIS.2", "MAL-VIS.1", "MAL-VIS.3")
            ]
            after_rotation.append(
                (
                    [(post.owner.order, post.owner_piece_shape) for post in rotated],
                    game.players[0].paid_move_actions_spent_this_turn,
                )
            )

        imported = replay(parse(text), after_item=check_move, on_post_entry=arrival).game
        self.assertEqual(
            arrivals,
            [(10, 1, "MAL-VIS.3", 1), (10, 1, "MAL-VIS.2", 1), (10, 1, "MAL-VIS.1", 1)],
        )
        self.assertEqual(
            after_rotation,
            [([(1, "circle"), (1, "circle"), (1, "square")], 1)],
        )
        self.assertTrue(imported.game_end)
        self.assertEqual(board_ownership(imported), board_ownership(played))
        self.assertEqual(tuple(p.final_score for p in imported.players), (3, 12, 12))
        self.assertEqual([p.order for p in imported.end_the_game()], [2, 3])

    def test_rotation_without_a_legal_pivot_is_refused(self):
        def can_relocate(origin, _source, destination):
            # A is merchant-only, and A held the only merchant before the Move.
            return destination != "A" or origin == "A"

        with self.assertRaisesRegex(HTNError, "no legal HTN swaps"):
            _move_item(("A", "B", "C"), ("B", "C", "A"), can_relocate=can_relocate)
