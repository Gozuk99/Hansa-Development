import unittest
from copy import deepcopy
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_runner import ReplayRecord

from game.invariants import validate_game
from game.structured_actions import PieceShape, PostInteraction, RouteInteraction
from notation.export_base import _move_item, _public_outcome, export_base_game
from notation.htn import HTNError, parse
from notation.replay import _Translator, replay
from tests.test_htn_export_base import play_supported_match

from tests.htn_fixtures import rules_of


class InterleavedHTNMoveTests(unittest.TestCase):
    def test_disjoint_move_can_be_written_as_three_relocations(self):
        actual = self.prepared_board()
        game = actual.game
        player = game.current_player
        a, b, c, x, y, z = self.addresses(actual)
        used = {actual.post(address) for address in (a, b, c, x, y, z)}
        slot, route = next(
            (slot, route)
            for slot, route in enumerate(game.selected_map.routes)
            if len(route.posts) <= 3
            and not route.bonus_marker
            and all(post not in used and post.required_shape is None for post in route.posts)
            and route.cities[0].offices[0].shape == "square"
        )
        # Leave one ordinary route claim that wins after the move.
        for post in route.posts:
            post.claim(player, "square")
            player.general_stock_squares -= 1
        office = route.cities[0].offices[0]
        office.controller = player
        office.owner_piece_shape = "square"
        office.color = player.color
        player.general_stock_squares -= 1
        player.score = 19
        validate_game(game)
        initial = deepcopy(game)

        trace = self.play(actual, (a, b, x, c, y, z))
        claim = RouteInteraction(slot, 0)
        self.assertIn(claim, game.get_legal_actions())
        actual.apply(claim)
        self.assertTrue(game.game_end)
        record = ReplayRecord(
            1, 3, 124, (*trace, DEFAULT_ACTION_CODEC.encode(claim)), **rules_of(game)
        )
        observed = []
        with (
            patch("notation.export_base.create_headless_game", return_value=deepcopy(initial)),
            patch(
                "notation.setup.create_headless_game",
                side_effect=lambda *a, **kw: deepcopy(initial),
            ),
        ):
            text = export_base_game(record)
            imported = replay(parse(text), on_route_move=lambda *event: observed.append(event)).game
        self.assertEqual(observed, [(1, 3, "M")])
        self.assertIn(f"M {a}>{x} {b}>{y} {c}>{z}", text)
        self.assertEqual(_public_outcome(actual.game), _public_outcome(imported))

    def test_interleaved_pickup_of_previously_placed_piece_is_refused(self):
        actual = self.prepared_board()
        a, b, _, x, y, z = self.addresses(actual)
        self.play(actual, (a, b, x, x, y, z))
        with self.assertRaisesRegex(HTNError, "pickup and destination posts overlap"):
            _move_item((a, b, x), (x, y, z), interleaved=True)

    def test_relocation_counts_original_pieces_and_rotates_actor_seat(self):
        record, _ = play_supported_match()
        headers = {**parse(export_base_game(record)).headers, "StartSeat": "3"}
        observed = []
        translator = _Translator(headers, None, on_route_move=lambda *event: observed.append(event))
        player = translator.game.current_player
        player.perform_upgrade("Book")
        a, b, _, x, y, _ = self.addresses(translator)
        for address in (a, b):
            translator.post(address).claim(player, "square")
            player.general_stock_squares -= 1

        translator.move((f"{a}<>{b}",))
        self.assertEqual(observed, [(3, 2, "M")])
        with self.assertRaisesRegex(HTNError, "Invalid Move source or destination"):
            translator.move((f"{a}>{b}",))
        self.assertEqual(len(observed), 1)
        translator.move((f"{a}>{x}", f"{x}>{a}"))
        self.assertEqual(observed[-1], (3, 0, "M"))
        self.assertEqual(len(observed), 2)
        validate_game(translator.game)

        # Following the same piece across two steps still moves only one.
        alternate = _Translator(headers, None, on_route_move=lambda *event: observed.append(event))
        actor = alternate.game.current_player
        alternate.post(a).claim(actor, "square")
        actor.general_stock_squares -= 1
        alternate.move((f"{a}>{x}", f"{x}>{y}"))
        self.assertEqual(observed[-1], (3, 1, "M"))
        self.assertIs(alternate.post(y).owner, actor)
        validate_game(alternate.game)

    @staticmethod
    def addresses(translator):
        return tuple(
            address
            for address in translator.posts
            if translator.post(address).required_shape is None
        )[:6]

    @classmethod
    def prepared_board(cls):
        record, _ = play_supported_match()
        headers = parse(export_base_game(record)).headers
        translator = _Translator(headers, None)
        player = translator.game.current_player
        player.perform_upgrade("Book")
        for address in cls.addresses(translator)[:3]:
            translator.post(address).claim(player, "square")
            player.general_stock_squares -= 1
        validate_game(translator.game)
        return translator

    def play(self, translator, addresses):
        player = translator.game.current_player
        prior = player.actions_remaining
        trace = []
        for address in addresses:
            action = PostInteraction(translator.posts[address], PieceShape.TRADER)
            self.assertIn(action, translator.game.get_legal_actions())
            translator.apply(action)
            trace.append(DEFAULT_ACTION_CODEC.encode(action))
            validate_game(translator.game)
        self.assertEqual(player.actions_remaining, prior - 1)
        return trace
