import json
import random
import unittest
from copy import deepcopy
from functools import cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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
def _completed_rotation_game(kind="rotation"):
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
    if kind == "mixed":
        # Same final board as the original rotation, but the first merchant
        # returns to its own post while the trader and other merchant swap.
        placements = (
            PostInteraction(a, merchant),
            PostInteraction(c, trader),
            PostInteraction(b, merchant),
        )
    elif kind == "stationary":
        placements = (
            PostInteraction(a, merchant),
            PostInteraction(b, trader),
            PostInteraction(c, merchant),
        )
    else:
        placements = (
            PostInteraction(b, merchant),
            PostInteraction(c, trader),
            PostInteraction(a, merchant),
        )
    actions = (
        PostInteraction(a, merchant),
        PostInteraction(b, trader),
        PostInteraction(c, merchant),
        *placements,
    )
    for action in actions:
        assert action in game.get_legal_actions()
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

    def test_mixed_paid_move_only_exports_relocation_and_keeps_paid_action(self):
        from notation.export_base import _public_outcome

        record, played = _completed_rotation_game("mixed")
        text = export_base_game(record)
        self.assertNotIn("MAL-VIS.2>MAL-VIS.2", text)
        self.assertIn("M MAL-VIS.1<>MAL-VIS.3", text)
        moves = []
        counts = []

        def check_move(game, item):
            if item.text == "M MAL-VIS.1<>MAL-VIS.3":
                counts.append(game.players[0].paid_move_actions_spent_this_turn)

        imported = replay(
            parse(text),
            **rules_of(record),
            after_item=check_move,
            on_route_move=lambda *event: moves.append(event),
        ).game
        self.assertEqual(counts, [1])
        self.assertEqual(moves, [(1, 2, "M")])
        self.assertEqual(_public_outcome(imported), _public_outcome(played))
        self.assertEqual(
            tuple(p.final_score for p in imported.players),
            tuple(p.final_score for p in played.players),
        )

    def test_paid_move_replay_budget_mismatch_is_refused(self):
        record, _ = _completed_rotation_game("mixed")

        def wrong_budget(*args, after_item, **kwargs):
            def change(game, item):
                if item.text == "M MAL-VIS.1<>MAL-VIS.3":
                    game.players[0].paid_move_actions_spent_this_turn += 1
                after_item(game, item)

            return replay(*args, after_item=change, **kwargs)

        with (
            patch("notation.export_base.replay", side_effect=wrong_budget),
            self.assertRaisesRegex(HTNError, "Exported replay differs in paid actions"),
        ):
            export_base_game(record)

    def test_complete_stationary_paid_move_is_not_silently_omitted(self):
        record, played = _completed_rotation_game("stationary")
        self.assertTrue(played.game_end)
        with self.assertRaisesRegex(HTNError, "every piece returned to its original post"):
            export_base_game(record)

    def test_save_for_learning_retains_exact_mixed_move_interactions(self):
        import pygame

        from drawing.game_window import GameWindow
        from game.game_config import GameConfiguration, PlayerControl
        from notation.played_archive import save_played_game
        from tests.htn_fixtures import set_fixture_rules
        from tools.audit_played_archive import audit, verified_archive_examples

        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        record, played = _completed_rotation_game("mixed")
        game = GameConfiguration(map_num=2, seed=125).create_game()
        set_fixture_rules(game, rules_of(record))
        winner = played.end_the_game()[0].order
        for p in game.players:
            p.control = PlayerControl.HUMAN if p.order == winner else PlayerControl.HARD
        window = GameWindow(game, record_htn=True)
        self.addCleanup(window.live_rollouts.close)
        for index in record.action_trace:
            window._apply_action(index)
        self.assertEqual(tuple(window._htn_actions), record.action_trace)
        self.assertTrue(game.game_end)
        window.draw_turn_panel(window.legal_actions())
        self.assertGreater(window.learning_rect.width, 0)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch(
                "notation.played_archive.save_played_game",
                side_effect=partial(save_played_game, root=root),
            ):
                window.save_completed_for_learning()
            self.assertEqual(window.htn_status, "Saved in played_games (not yet trained)")
            (htn,) = root.rglob("*.htn")
            metadata = json.loads(htn.with_suffix(".json").read_text())
            self.assertEqual(metadata["action_trace"], list(record.action_trace))
            report = audit([htn], root=root)
            self.assertGreater(report["eligible_decisions"], 0)
            self.assertEqual(
                len(verified_archive_examples([htn], root=root)[htn.stem]),
                report["eligible_decisions"],
            )

    def test_rotation_without_a_legal_pivot_is_refused(self):
        def can_relocate(origin, _source, destination):
            # A is merchant-only, and A held the only merchant before the Move.
            return destination != "A" or origin == "A"

        with self.assertRaisesRegex(HTNError, "no legal HTN swaps"):
            _move_item(("A", "B", "C"), ("B", "C", "A"), can_relocate=can_relocate)
