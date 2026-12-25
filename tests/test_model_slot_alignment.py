"""Verify alignment does not change engine legality or old checkpoint semantics."""

from pathlib import Path
import tempfile
import unittest

import torch

from ai.ai_model import HansaNN, device
from ai.observation_encoder import ObservationEncoder as Encoder
from ai.slot_alignment import (
    CITY_SLOTS,
    LEGACY_MODEL_LAYOUT_VERSION,
    MODEL_LAYOUT_VERSION,
    POST_SLOTS,
    ROUTE_SLOTS,
    model_layout_version,
)
from game.action_schema import ACTION_SPACE_SIZE, CITY, POST, ROUTE
from game.game_info import Game
from training.curriculum import _validate_backup_artifacts
from training.self_play import SelfPlayTrainer
from training.upgrade_demonstrations import generate_upgrade_demonstration


def _route_key(route):
    return tuple(city.name for city in route.cities)


def _posts(game):
    return [
        (_route_key(route), index, post.required_shape)
        for route in game.selected_map.routes
        for index, post in enumerate(route.posts)
    ]


def _game(map_num, players):
    return Game(map_num, players, seed=3141, interactive_errors=False)


class ModelSlotAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = HansaNN()
        cls.small = _game(3, 3)
        cls.large = _game(3, 5)
        cls.encoder = Encoder()

    def test_invalid_observation_shape_fails_before_alignment(self):
        with self.assertRaisesRegex(ValueError, "HansaNN expected 4869 observation values"):
            self.model.forward_q(torch.zeros(4868))

    def test_slots_match_actual_board_catalogues_and_holes(self):
        native, canonical = self.small.selected_map, self.large.selected_map
        for index, city in enumerate(native.cities):
            self.assertEqual(canonical.cities[CITY_SLOTS[index]].name, city.name)
        common_routes = common_posts = 0
        for index, route in enumerate(native.routes):
            mapped = canonical.routes[ROUTE_SLOTS[index]]
            if _route_key(route) == ("Carlisle", "Newcastle"):
                self.assertEqual(ROUTE_SLOTS[index], 2)
                continue
            self.assertEqual(_route_key(mapped), _route_key(route))
            common_routes += 1
        for index, post in enumerate(_posts(self.small)):
            if post[0] == ("Carlisle", "Newcastle"):
                self.assertIn(POST_SLOTS[index], range(4))
                continue
            self.assertEqual(_posts(self.large)[POST_SLOTS[index]], post)
            common_posts += 1
        self.assertEqual((common_routes, common_posts), (34, 107))
        self.assertEqual(len(set(POST_SLOTS)), 121)
        self.assertEqual(len(set(ROUTE_SLOTS)), 40)

    def test_observation_rows_references_and_histories_are_aligned(self):
        v = self.encoder.build(self.small).features.float().to(device)
        city_start = Encoder.GAME_SIZE + Encoder.MAX_PLAYERS * Encoder.PLAYER_SIZE
        route_start = city_start + Encoder.MAX_CITIES * Encoder.CITY_SIZE
        workflow_start = Encoder.MOVE_SNAPSHOT_START - Encoder.WORKFLOW_SIZE
        original_route_column = workflow_start + 21
        v[original_route_column] = 2  # Carlisle–Newcastle, the 3-player exclusive route.
        for slot in range(len(self.small.selected_map.routes)):
            v[Encoder.MOVE_SNAPSHOT_START + 10 * slot] = slot + 1
            v[Encoder.ROUTE_REWARD_HISTORY_START + 2 * slot] = slot + 1
        aligned, affected = self.model.slot_alignment.encode(v)
        self.assertTrue(bool(affected))
        self.assertEqual(aligned[original_route_column].item(), 3)
        for native, canonical in enumerate(CITY_SLOTS):
            src = city_start + native * Encoder.CITY_SIZE
            dst = city_start + canonical * Encoder.CITY_SIZE
            self.assertTrue(torch.equal(aligned[dst : dst + 78], v[src : src + 78]))
        for native, canonical in enumerate(ROUTE_SLOTS):
            src = route_start + native * Encoder.ROUTE_SIZE
            dst = route_start + canonical * Encoder.ROUTE_SIZE
            expected = v[src : src + 38].clone()
            expected[1:3] = torch.where(expected[1:3] != 0, expected[1:3] + 4, expected[1:3])
            self.assertTrue(torch.equal(aligned[dst : dst + 38], expected))
            for start, width in (
                (Encoder.MOVE_SNAPSHOT_START, 10),
                (Encoder.ROUTE_REWARD_HISTORY_START, 2),
                (Encoder.ROUTE_FACTS_START, 3),
            ):
                src = start + native * width
                dst = start + canonical * width
                self.assertTrue(torch.equal(aligned[dst : dst + width], v[src : src + width]))
        self.assertEqual(torch.count_nonzero(aligned[city_start : city_start + 4 * 78]).item(), 0)

    def test_all_action_indices_round_trip_and_dynamic_city_actions_stay_native(self):
        indices = self.model.slot_alignment.action_indices.cpu()
        self.assertEqual(sorted(indices.tolist()), list(range(ACTION_SPACE_SIZE)))
        self.assertTrue(
            torch.equal(indices[CITY.start : CITY.stop], torch.arange(CITY.start, CITY.stop))
        )
        for offset in (POST.start, POST.start + 121):
            self.assertEqual(
                indices[offset : offset + 121].tolist(), [offset + x for x in POST_SLOTS]
            )
        for offset, width in ((ROUTE.start, 1), (ROUTE.start + 40, 2), (ROUTE.start + 120, 4)):
            for native, canonical in enumerate(ROUTE_SLOTS):
                start = offset + native * width
                self.assertEqual(
                    indices[start : start + width].tolist(),
                    list(range(offset + canonical * width, offset + (canonical + 1) * width)),
                )
        inverse = torch.argsort(indices)
        self.assertTrue(torch.equal(indices[inverse], torch.arange(ACTION_SPACE_SIZE)))

    def test_fresh_and_demo_legal_masks_never_enable_padding(self):
        indices = self.model.slot_alignment.action_indices.cpu()
        first_post_holes = sorted(set(range(121)) - set(POST_SLOTS[:111]))
        route_holes = sorted(set(range(40)) - set(ROUTE_SLOTS[:35]))
        holes = first_post_holes + [121 + slot for slot in first_post_holes]
        for offset, width in ((256, 1), (296, 2), (376, 4)):
            holes.extend(offset + slot * width + n for slot in route_holes for n in range(width))

        def check(game):
            observation = self.encoder.build(game)
            native = observation.legal_action_mask
            canonical = torch.zeros_like(native)
            canonical[indices] = native
            self.assertTrue(torch.equal(canonical[indices], native))
            self.assertEqual(torch.count_nonzero(canonical[holes]).item(), 0)
            with torch.no_grad():
                scores = self.model.forward_q(observation.features.float().to(device)).cpu()
            chosen = int(scores.masked_fill(native == 0, -torch.inf).argmax())
            self.assertTrue(bool(native[chosen]))

        check(_game(3, 3))
        for approach in ("place", "move", "displace"):
            demo = generate_upgrade_demonstration(3, 3, 3141, "early", "Actions", approach)
            game = demo.start_game
            for _, action, _ in demo.collector_actions:
                check(game)
                game.apply_ai_action(action)

    def test_mixed_batch_preserves_every_unaffected_model_prediction(self):
        games = [_game(m, n) for m in (1, 2, 3) for n in (3, 4, 5)]
        observations = torch.stack([self.encoder.build(g).features for g in games])
        observations = observations.float().to(device)
        aligned, affected = self.model.slot_alignment.encode(observations)
        self.assertEqual(affected.tolist(), [False] * 6 + [True, False, False])
        zero_time = observations.clone()
        zero_time[..., 2:4] = 0
        self.assertTrue(torch.equal(aligned[~affected], zero_time[~affected]))
        self.model.model_layout_version = LEGACY_MODEL_LAYOUT_VERSION
        try:
            with torch.no_grad():
                old = self.model(zero_time)
        finally:
            self.model.model_layout_version = MODEL_LAYOUT_VERSION
        with torch.no_grad():
            new = self.model(observations)
            q_only = self.model.forward_q(observations)
        self.assertTrue(torch.equal(old.q_values[~affected], new.q_values[~affected]))
        self.assertTrue(torch.equal(old.policy_logits[~affected], new.policy_logits[~affected]))
        self.assertTrue(torch.equal(q_only, new.q_values))

    def test_absolute_turn_round_inputs_are_ignored_only_in_layout_two(self):
        initial = torch.stack(
            [
                self.encoder.build(_game(m, n)).features
                for m in (1, 2, 3)
                for n in (3, 4, 5)
            ]
        )
        initial = initial.float().to(device)
        changed = initial.clone()
        changed[..., 2] += 1_000
        changed[..., 3] += 250
        with torch.no_grad():
            before = self.model(initial)
            after = self.model(changed)
            self.assertTrue(torch.equal(before.q_values, after.q_values))
            self.assertTrue(torch.equal(before.policy_logits, after.policy_logits))
            self.assertTrue(
                torch.equal(self.model.forward_q(initial), self.model.forward_q(changed))
            )
            self.model.model_layout_version = LEGACY_MODEL_LAYOUT_VERSION
            try:
                raw, affected = self.model._aligned_observation(changed)
                self.assertIsNone(affected)
                self.assertTrue(torch.equal(raw, changed))
            finally:
                self.model.model_layout_version = MODEL_LAYOUT_VERSION
        self.assertTrue(torch.all(initial[..., 2:4] == 1))
        self.assertTrue(torch.all(changed[..., 2:4] > 1))

    def test_score_aliases_preserve_gradients_for_both_batch_variants(self):
        canonical = torch.zeros(2, ACTION_SPACE_SIZE, device=device, requires_grad=True)
        affected = torch.tensor([False, True], device=device)
        native = self.model.slot_alignment.native_scores(canonical, affected)
        (native[0, 0] + native[1, 0]).backward()
        self.assertEqual(canonical.grad[0, 0].item(), 1)
        self.assertEqual(canonical.grad[1, POST_SLOTS[0]].item(), 1)
        self.assertEqual(canonical.grad.sum().item(), 2)
        # Nonpersistent mapping constants must not change the checkpoint tensor set.
        self.assertFalse(any("slot_alignment" in name for name in self.model.state_dict()))

    def test_checkpoint_resume_retains_weights_and_optimizer_with_explicit_version(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "training.pth"
            playable = Path(directory) / "playable.pth"
            trainer = SelfPlayTrainer()
            trainer.model.model_layout_version = LEGACY_MODEL_LAYOUT_VERSION
            # Simulate an existing Adam moment without a learning update.
            parameter = trainer.model.layer3.bias
            trainer.optimizer.state[parameter] = {
                "step": torch.tensor(7.0),
                "exp_avg": torch.full_like(parameter, 0.125),
                "exp_avg_sq": torch.full_like(parameter, 0.25),
            }
            trainer.progress.completed_games = 123
            trainer.save_checkpoint(checkpoint, ())
            trainer.model.save_model(playable)
            legacy = torch.load(checkpoint, map_location="cpu", weights_only=True)
            # Historical files lacked this new field.
            del legacy["model_layout_version"]
            torch.save(legacy, checkpoint)
            legacy_model = torch.load(playable, map_location="cpu", weights_only=True)
            del legacy_model["model_layout_version"]
            torch.save(legacy_model, playable)
            del legacy, legacy_model
            _validate_backup_artifacts(checkpoint, playable, compare_playable=True)
            old = HansaNN(playable)
            self.assertEqual(old.model_layout_version, LEGACY_MODEL_LAYOUT_VERSION)
            restored = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertEqual(restored.model.model_layout_version, MODEL_LAYOUT_VERSION)
            self.assertEqual(restored.progress.completed_games, 123)
            self.assertTrue(
                all(
                    torch.equal(a, b)
                    for a, b in zip(
                        trainer.model.parameters(), restored.model.parameters(), strict=True
                    )
                )
            )
            moments = restored.optimizer.state[restored.model.layer3.bias]
            self.assertEqual(moments["step"].item(), 7)
            self.assertTrue(torch.equal(moments["exp_avg"], torch.full_like(parameter, 0.125)))
            self.assertTrue(torch.equal(moments["exp_avg_sq"], torch.full_like(parameter, 0.25)))
            restored.save_checkpoint(checkpoint, ())
            with self.assertRaisesRegex(ValueError, "mismatched model layouts"):
                _validate_backup_artifacts(checkpoint, playable, compare_playable=True)
            restored.model.save_model(playable)
            _validate_backup_artifacts(checkpoint, playable, compare_playable=True)
            self.assertEqual(HansaNN(playable).model_layout_version, MODEL_LAYOUT_VERSION)
            self.assertEqual(model_layout_version({}), LEGACY_MODEL_LAYOUT_VERSION)
            with self.assertRaises(ValueError):
                model_layout_version({"model_layout_version": 999})
