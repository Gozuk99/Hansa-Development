"""Public Move provenance is identical in live, replay, SAVE, and training."""

import base64
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import torch

from ai.observation_encoder import ObservationEncoder
from drawing.ai_observation import public_game_state
from experiments.save_search import _HansaBatchAdapter
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import ACTION_SPACE_SIZE
from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.persistence import _metadata, _serialize_snapshot, load_game, save_game
from game.structured_actions import PieceShape, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from notation.desktop_recording import capture_recording, restore_recording
from training.archive_examples import archive_example
from training.practice_positions import message_neutral_position_key
from training.self_play import SelfPlayTrainer, TrainingConfig
from training.upgrade_demonstrations import generate_upgrade_demonstration


class FrozenModel(torch.nn.Module):
    """Constant outputs, recording only observations; never trained."""

    def __init__(self):
        super().__init__()
        self.q = torch.nn.Parameter(torch.zeros(ACTION_SPACE_SIZE))
        self.observations = []

    def forward(self, observation):
        self.observations.append(observation.detach().cpu().clone())
        return self.q.expand(observation.shape[0], -1)

    forward_q = forward


class PublicMoveHistoryTests(unittest.TestCase):
    def demo(self):
        return generate_upgrade_demonstration(1, 3, 35830000, "fresh", "Actions", "move")

    def test_paid_move_history_and_all_runtime_encoders_agree(self):
        """An actual scripted Move-to-upgrade yields the same 4869 inputs."""
        demo = self.demo()
        model = FrozenModel()
        trainer = SelfPlayTrainer(
            model,
            TrainingConfig(
                max_actions=len(demo.collector_actions), full_income_square_green_city=True
            ),
        )
        with mock.patch("training.self_play.load_game", return_value=deepcopy(demo.start_game)):
            trajectory = trainer.collect_game(
                "in-memory",
                capture_action_limit=True,
                upgrade_demonstration_actions=demo.collector_actions,
                upgrade_demonstration_goal=(
                    demo.actor_index,
                    demo.ability,
                    demo.track_before,
                    demo.track_after,
                ),
            )
        self.assertEqual(trajectory.move_claim_reward_awarded, 1)
        game = deepcopy(demo.start_game)
        encoder = ObservationEncoder()
        self.assertEqual(len(model.observations), len(demo.collector_actions))
        for (_, action, _), observed in zip(
            demo.collector_actions, tuple(model.observations), strict=True
        ):
            desktop = public_game_state(encoder, game, game.players[game.active_player])
            self.assertTrue(torch.equal(observed[0], desktop.float()))
            if action == demo.collector_actions[-1][1]:
                self.assertIn(demo.route_slot, game.current_player.visible_move_claim_route_slots)
                self.assertEqual(game.current_player.pending_move_claim_route_slots, frozenset())
                human = archive_example(game, action, encoder=encoder)
                self.assertIsNotNone(human)
                self.assertTrue(torch.equal(human.observation.features, desktop))
                adapter = _HansaBatchAdapter(
                    torch, model, encoder, DEFAULT_ACTION_CODEC, TurnPhase.ACTIONS, 2
                )
                adapter.evaluate([(game, adapter.decision(game))])
                self.assertTrue(torch.equal(model.observations[-1][0], desktop.float()))
            game.apply_structured_action(DEFAULT_ACTION_CODEC.decode(action))
        validate_loaded_game(game)

    def test_two_genuine_destinations_and_intervening_exact_income(self):
        game = create_headless_game(1, 3, seed=124)
        actor = game.current_player
        actor.perform_upgrade("Actions")
        actor.start_turn()
        source = game.selected_map.routes[0]
        destination = game.selected_map.routes[2]
        for post in source.posts[:2]:
            post.claim(actor, "square")
            actor.general_stock_squares -= 1
        posts = [post for route in game.selected_map.routes for post in route.posts]
        for post in (*source.posts[:2], *destination.posts):
            game.apply_structured_action(PostInteraction(posts.index(post), PieceShape.TRADER))
        self.assertEqual(actor.visible_move_claim_route_slots, frozenset({2}))
        self.assertEqual(actor.visible_move_focus_route_slots, frozenset({2}))
        validate_loaded_game(game)
        # Exact (including human-only partial) paid Income consumes the opportunity.
        game.apply_exact_income(*game.ordinary_income_choices()[0])
        self.assertEqual(actor.visible_move_claim_route_slots, frozenset())
        self.assertEqual(actor.visible_move_focus_route_slots, frozenset({2}))
        self.assertTrue(destination.is_controlled_by(actor))
        game.apply_structured_action(RouteInteraction(2, 0))
        self.assertEqual(actor.visible_move_focus_route_slots, frozenset())
        validate_loaded_game(game)

    def test_save_legacy_hash_and_desktop_recording(self):
        demo = self.demo()
        game = deepcopy(demo.start_game)
        trace = tuple(action for _, action, _ in demo.collector_actions[:-1])
        for action in trace:
            game.apply_ai_action(action)
        self.assertIsNotNone(restore_recording(game, capture_recording(game, trace, None)))
        encoder = ObservationEncoder()
        before = encoder.build(game)
        with TemporaryDirectory() as directory:
            path = save_game(game, Path(directory) / "current.hansa")
            restored = load_game(path, restore_ai_model=False)
            self.assertTrue(torch.equal(before.features, encoder.build(restored).features))
            self.assertEqual(
                restored.current_player.visible_move_claim_route_slots,
                game.current_player.visible_move_claim_route_slots,
            )
            current_key = message_neutral_position_key(restored)
            legacy = deepcopy(restored)
            for player in legacy.players:
                del player.visible_move_claim_route_slots
                del player.visible_move_focus_route_slots
            # Construct a genuine pre-field serialization without using the new save validator.
            payload = _serialize_snapshot(legacy, None)
            document = {
                "metadata": _metadata(legacy, sha256(payload).hexdigest()),
                "payload": base64.b64encode(payload).decode("ascii"),
            }
            old_path = Path(directory) / "legacy.hansa"
            old_path.write_text(json.dumps(document))
            old_key = message_neutral_position_key(legacy)
            migrated = load_game(old_path, restore_ai_model=False)
            self.assertEqual(migrated.current_player.visible_move_claim_route_slots, frozenset())
            self.assertEqual(migrated.current_player.visible_move_focus_route_slots, frozenset())
            self.assertEqual(message_neutral_position_key(migrated), old_key)
            self.assertTrue(
                torch.equal(before.legal_action_mask, encoder.build(migrated).legal_action_mask)
            )
            self.assertNotEqual(current_key, old_key)


if __name__ == "__main__":
    unittest.main()
