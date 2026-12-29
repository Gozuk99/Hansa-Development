"""The observer may not peek at a replacement draw before committing End Turn."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import unittest

import torch

from ai.ai_model import HansaNN
from ai.observation_encoder import ObservationEncoder
from ai.observation_schema import OBSERVATION_SIZE, observation_schema_metadata
from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_groups import post_contexts_by_slot
from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    ControlInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase


class PendingMarkerVisibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.encoder = ObservationEncoder()
        cls.model = HansaNN()
        cls.pending_start = (
            cls.encoder.GAME_SIZE
            + cls.encoder.MAX_PLAYERS * cls.encoder.PLAYER_SIZE
            + cls.encoder.MAX_CITIES * cls.encoder.CITY_SIZE
            + cls.encoder.MAX_ROUTES * cls.encoder.ROUTE_SIZE
            + 18
        )

    def apply(self, game, action):
        index = CODEC.encode(action)
        self.assertTrue(game.ai_action_mask()[index])
        with redirect_stdout(StringIO()):
            game.apply_ai_action(index)

    def paired_game(self, map_num, players, *, explicit):
        """Play a real Move3-marked route, spending the last action on its claim."""
        game = create_headless_game(map_num, players, seed=124, explicit_bonus_end_turn=explicit)
        contexts = post_contexts_by_slot(game)
        route_slot = next(
            i
            for i, route in enumerate(game.selected_map.routes)
            if route.bonus_marker and route.bonus_marker.type == "Move3"
        )
        slots = [i for i, (r, _, _) in enumerate(contexts) if r == route_slot]
        while True:
            if game.current_player_index == 0:
                vacant = [i for i in slots if contexts[i][2].owner is None]
                if vacant:
                    self.apply(game, PostInteraction(vacant[0], PieceShape.TRADER))
                    continue
                if game.current_player.actions_remaining == 1:
                    break
            action = next(
                a
                for a in game.get_legal_actions()
                if isinstance(a, PostInteraction)
                and contexts[a.post_slot][0] != route_slot
                and contexts[a.post_slot][2].owner is None
                and a.shape is PieceShape.TRADER
            )
            self.apply(game, action)
        other = deepcopy(game)
        # Change only the order of hidden face-down draws, preserving the full
        # inventory and every public field before the real engine claim.
        pool = other.selected_map.bonus_marker_pool
        index = next(i for i, marker in enumerate(pool) if marker != pool[-1])
        pool[index], pool[-1] = pool[-1], pool[index]
        self.assertTrue(
            torch.equal(self.encoder.build(game).features, self.encoder.build(other).features)
        )
        for branch in (game, other):
            self.apply(branch, RouteInteraction(route_slot, 0))
            validate_loaded_game(branch)
            self.assertEqual(branch.turn_phase, TurnPhase.REPLACE_BONUS_MARKERS)
            self.assertFalse(branch.current_player.ending_turn)
            self.assertEqual(branch.current_player.actions_remaining, 0)
        self.assertNotEqual(game.pending_bonus_markers, other.pending_bonus_markers)
        return game, other

    def verify_boundary(self, game, other):
        before, before_other = (self.encoder.build(g) for g in (game, other))
        self.assertEqual(before.features.numel(), OBSERVATION_SIZE)
        self.assertTrue(torch.equal(before.features, before_other.features))
        self.assertTrue(torch.equal(before.legal_action_mask, before_other.legal_action_mask))
        pending_slice = slice(self.pending_start, self.pending_start + 15)
        self.assertEqual(before.features[pending_slice].tolist(), [0] * 15)
        for branch in (game, other):
            control = next(
                a for a in branch.get_legal_actions() if isinstance(a, ControlInteraction)
            )
            self.apply(branch, control)
            self.assertTrue(branch.current_player.ending_turn)
            self.assertEqual(branch.turn_phase, TurnPhase.REPLACE_BONUS_MARKERS)
            validate_loaded_game(branch)
        after, after_other = (self.encoder.build(g) for g in (game, other))
        self.assertFalse(torch.equal(before.legal_action_mask, after.legal_action_mask))
        self.assertTrue(torch.equal(after.legal_action_mask, after_other.legal_action_mask))
        for observation, branch in ((after, game), (after_other, other)):
            expected = [self.encoder.BONUS_MARKER_TYPE_TO_ID[branch.pending_bonus_markers[0]]]
            self.assertEqual(observation.features[pending_slice].tolist(), expected + [0] * 14)
        self.assertEqual(
            torch.nonzero(after.features != after_other.features).flatten().tolist(),
            [self.pending_start],
        )
        # The same public replacement action space has always received these
        # visible marker IDs. No unrelated column or schema dimension changes.
        for initial, final in ((before, after), (before_other, after_other)):
            self.assertEqual(
                torch.nonzero(initial.features != final.features).flatten().tolist(),
                [self.pending_start],
            )
        return before, before_other

    def test_all_nine_map_player_cells_and_legacy_end_turn(self):
        for explicit in (True, False):
            for map_num in (1, 2, 3):
                for players in (3, 4, 5):
                    with self.subTest(explicit=explicit, map_num=map_num, players=players):
                        self.verify_boundary(*self.paired_game(map_num, players, explicit=explicit))

    def test_legacy_scalar_and_expanded_canonical_cannot_distinguish_hidden_draws(self):
        pairs = [
            self.verify_boundary(*self.paired_game(map_num, 4, explicit=True))
            for map_num in (1, 2, 3)
        ]
        model = self.model
        for expanded in (False, True):
            if expanded:
                model.expand_owner_input()
                model.enable_post_symmetry()
            for before, before_other in pairs:
                with torch.inference_mode():
                    left = model.forward_q(before.features.float().unsqueeze(0))
                    right = model.forward_q(before_other.features.float().unsqueeze(0))
                self.assertTrue(torch.equal(left, right))
        self.assertEqual(observation_schema_metadata()["observation_size"], 4869)
        self.assertEqual(model.layer1.in_features, 9831)


if __name__ == "__main__":
    unittest.main()
