"""Interchangeable posts are normalized only inside an explicitly opted-in model."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ai.ai_model import HansaNN
from ai.observation_encoder import ObservationEncoder
from ai.observation_schema import observation_schema_metadata
from ai.post_symmetry import CANONICAL_POSTS, NATIVE_POSTS, PostSymmetry, validate
from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    BonusMarkerInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from map_data.map_attributes import BonusMarker
from tests.test_promo_bonus_markers import promo_supply
from tools import run_curriculum_training as cli
from tools.check_schema_compat import check_model
from training.curriculum import _validate_backup_artifacts
from training.owner_input_trial import POST_SYMMETRY_TRIAL_NAME
from training.self_play import SelfPlayTrainer


def reverse_route(game, route_index):
    """Permute actual native physical occupants and the matching Move history."""
    other = deepcopy(game)
    route = other.selected_map.routes[route_index]
    contents = [(post.owner, post.owner_piece_shape) for post in route.posts]
    for post, (owner, shape) in zip(route.posts, reversed(contents), strict=True):
        post.reset_post()
        if owner is not None:
            post.claim(owner, shape)
    snapshot = other.normal_move_pre_board_snapshot
    if snapshot is not None:
        rows = list(snapshot)
        rows[route_index] = tuple(reversed(rows[route_index]))
        other.normal_move_pre_board_snapshot = tuple(rows)
    start = sum(len(r.posts) for r in game.selected_map.routes[:route_index])
    stop = start + len(route.posts)
    mapping = []
    for index in range(768):
        if not CODEC.is_reserved(index):
            action = CODEC.decode(index)
            if isinstance(action, PostInteraction) and start <= action.post_slot < stop:
                index = CODEC.encode(
                    PostInteraction(start + stop - 1 - action.post_slot, action.shape)
                )
        mapping.append(index)
    validate_loaded_game(other)
    return other, torch.tensor(mapping)


def put(post, player, shape):
    post.claim(player, shape)
    suffix = "squares" if shape == "square" else "circles"
    field = f"general_stock_{suffix}"
    if not getattr(player, field):
        field = f"personal_supply_{suffix}"
    setattr(player, field, getattr(player, field) - 1)


class PostSymmetryTests(unittest.TestCase):
    def pair(self, game, route):
        other, mapping = reverse_route(game, route)
        encoder = ObservationEncoder()
        one, two = encoder.build(game), encoder.build(other)
        self.assertTrue(torch.equal(one.legal_action_mask, two.legal_action_mask[mapping]))
        return one, two, mapping

    def assert_equivariant(self, one, two, mapping):
        adapter = PostSymmetry()
        obs = torch.stack((one.features, two.features)).float()
        canonical, score_map = adapter.encode(obs)
        self.assertTrue(torch.equal(canonical[0], canonical[1]))
        raw = torch.arange(768, dtype=torch.float32).expand(2, -1)
        mapped = adapter.native_scores(raw, score_map)
        self.assertTrue(torch.equal(mapped[0], mapped[1, mapping]))

    def test_all_nine_layouts_and_both_model_heads(self):
        examples = []
        for map_num in (1, 2, 3):
            for players in (3, 4, 5):
                game = create_headless_game(map_num, players, seed=124)
                route_index = next(
                    i
                    for i, route in enumerate(game.selected_map.routes)
                    if not route.required_circles and len(route.posts) >= 3
                )
                route = game.selected_map.routes[route_index]
                put(route.posts[0], game.players[0], "square")
                put(route.posts[-1], game.players[1], "circle")
                one, two, mapping = self.pair(game, route_index)
                self.assert_equivariant(one, two, mapping)
                examples.append((one, two, mapping))

        model = HansaNN()
        model.enable_post_symmetry()
        for expanded in (False, True):
            if expanded:
                model.expand_owner_input()
            for one, two, mapping in examples:
                raw = torch.stack((one.features, two.features)).float()
                with torch.no_grad():
                    result = model(raw)
                    q_only = model.forward_q(raw)
                torch.testing.assert_close(result.q_values[0], result.q_values[1, mapping])
                torch.testing.assert_close(
                    result.policy_logits[0], result.policy_logits[1, mapping]
                )
                torch.testing.assert_close(result.q_values, q_only)

    def test_active_move_joint_snapshot_and_still_distinct_origins(self):
        game = create_headless_game(1, 3, seed=124)
        actor = game.current_player
        route = next(r for r in game.selected_map.routes if len(r.posts) == 3)
        route_index = game.selected_map.routes.index(route)
        put(route.posts[0], actor, "square")
        put(route.posts[1], actor, "circle")
        start = sum(len(r.posts) for r in game.selected_map.routes[:route_index])
        game.apply_structured_action(PostInteraction(start, PieceShape.TRADER))
        one, two, mapping = self.pair(game, route_index)
        self.assert_equivariant(one, two, mapping)
        canonical, score_map = PostSymmetry().encode(one.features.float())
        self.assertEqual(score_map.count[start].item(), 1)
        self.assertEqual(score_map.count[start + 2].item(), 1)
        # Holding-list ordering and route-level references are never permuted.
        workflow = ObservationEncoder.MOVE_SNAPSHOT_START - ObservationEncoder.WORKFLOW_SIZE
        self.assertTrue(
            torch.equal(canonical[workflow : workflow + 27], one.features[workflow : workflow + 27])
        )

    def test_maritime_and_padding_actions_are_not_remapped(self):
        game = create_headless_game(2, 4, seed=124)
        route_index = next(i for i, r in enumerate(game.selected_map.routes) if r.required_circles)
        route = game.selected_map.routes[route_index]
        put(route.posts[0], game.current_player, "circle")
        raw = ObservationEncoder().get_game_state(game).float()
        adapter = PostSymmetry()
        canonical, mapping = adapter.encode(raw)
        start = sum(len(r.posts) for r in game.selected_map.routes[:route_index])
        stop = start + len(route.posts)
        self.assertTrue(torch.equal(mapping.first[start:stop], torch.arange(start, stop)))
        self.assertTrue(
            torch.equal(mapping.count[start:stop], torch.ones(stop - start, dtype=torch.long))
        )
        base = adapter.route_start + route_index * ObservationEncoder.ROUTE_SIZE
        self.assertTrue(torch.equal(raw[base : base + 38], canonical[base : base + 38]))
        count = sum(len(r.posts) for r in game.selected_map.routes)
        self.assertTrue(torch.equal(mapping.first[count:], torch.arange(count, 121)))

    def test_route_selector_anchors_and_pending_place_two_composition(self):
        for marker_type in ("Tribute4EstablishingTP", "BlockTradeRoute"):
            game = create_headless_game(1, 3, seed=124, bonus_marker_supply=promo_supply())
            actor = game.current_player
            game.selected_map.bonus_marker_pool.remove(marker_type)
            actor.bonus_markers.append(BonusMarker(marker_type, owner=actor))
            target = game.selected_map.routes[0]
            put(target.posts[-1], actor, "square")
            game.apply_structured_action(
                BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[marker_type])
            )
            other, _ = reverse_route(game, 0)
            enc = ObservationEncoder()
            one, two = enc.build(game), enc.build(other)
            # The route anchor is a semantic route choice, not a physical post.
            self.assertTrue(torch.equal(one.legal_action_mask, two.legal_action_mask))
            canonical, mapping = PostSymmetry().encode(torch.stack((one.features, two.features)))
            self.assertTrue(torch.equal(canonical[0], canonical[1]))
            self.assertTrue(torch.equal(mapping.first[0], torch.arange(121)))
            self.assertTrue(torch.equal(mapping.count[0], torch.ones(121, dtype=torch.long)))

        game = create_headless_game(2, 3, seed=124)
        route_index = next(
            i
            for i, route in enumerate(game.selected_map.routes)
            if route.has_permanent_bm_type == "Place2TradesmenFromRoute"
        )
        route = game.selected_map.routes[route_index]
        game.current_player.perform_upgrade("Book")
        for i, post in enumerate(route.posts):
            put(post, game.current_player, "circle" if i < 2 else "square")
        # This permanent-marker route is maritime: preserve its printed
        # required circle, but demonstrate the pending shape-count choice
        # with a different enumeration of its unrestricted pieces.
        other = deepcopy(game)
        first, last = (
            other.selected_map.routes[route_index].posts[1],
            other.selected_map.routes[route_index].posts[-1],
        )
        first_state, last_state = (
            (first.owner, first.owner_piece_shape),
            (last.owner, last.owner_piece_shape),
        )
        first.reset_post()
        last.reset_post()
        first.claim(*last_state)
        last.claim(*first_state)
        validate_loaded_game(other)
        for board in (game, other):
            board.apply_structured_action(RouteInteraction(route_index, 0))
            self.assertTrue(board.pending_route_piece_choices)
        enc = ObservationEncoder()
        adapter = PostSymmetry()
        raw = torch.stack((enc.get_game_state(game), enc.get_game_state(other)))
        canonical, _ = adapter.encode(raw)
        self.assertTrue(torch.equal(canonical[0], canonical[1]))
        for board in (game, other):
            board.apply_structured_action(IncomeInteraction(1))
        raw_after = torch.stack((enc.get_game_state(game), enc.get_game_state(other)))
        self.assertTrue(torch.equal(raw_after[0], raw_after[1]))

    def test_one_tied_native_choice_has_one_unit_of_gradient(self):
        game = create_headless_game(1, 3, seed=124)
        adapter = PostSymmetry()
        _, mapping = adapter.encode(ObservationEncoder().get_game_state(game))
        scores = torch.arange(768, dtype=torch.float32, requires_grad=True)
        result = adapter.native_scores(scores, mapping)
        count = len(game.selected_map.routes[0].posts)
        self.assertEqual(mapping.count[0].item(), count)
        self.assertEqual(result[0].item(), (count - 1) / 2)
        result[0].backward()
        torch.testing.assert_close(scores.grad[:count], torch.full((count,), 1 / count))
        self.assertEqual(scores.grad.sum().item(), 1.0)

    def test_opt_in_checkpoint_metadata_and_isolated_cli(self):
        self.assertEqual(validate({}), NATIVE_POSTS)
        with self.assertRaises(ValueError):
            validate({"post_symmetry_version": 999})
        with self.assertRaises(ValueError):
            validate({"post_symmetry_version": CANONICAL_POSTS, "model_layout_version": 2})
        trainer = SelfPlayTrainer()
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pth"
            playable = Path(directory) / "playable.pth"
            trainer.model.save_model(playable)
            old = torch.load(playable, weights_only=True)
            old.pop("post_symmetry_version")
            torch.save(old, playable)
            self.assertEqual(HansaNN(playable).post_symmetry_version, NATIVE_POSTS)
            trainer.model.enable_post_symmetry()
            trainer.save_checkpoint(checkpoint, ())
            # Same tensors but different representation must not constitute a valid backup.
            with self.assertRaisesRegex(ValueError, "mismatched post symmetry"):
                _validate_backup_artifacts(checkpoint, playable)
            trainer.model.save_model(playable)
            _validate_backup_artifacts(checkpoint, playable, compare_playable=True)
            self.assertEqual(check_model(playable), 0)
            restored = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertEqual(restored.model.post_symmetry_version, CANONICAL_POSTS)
            self.assertEqual(HansaNN(playable).post_symmetry_version, CANONICAL_POSTS)
            self.assertEqual(
                validate(
                    {
                        "post_symmetry_version": CANONICAL_POSTS,
                        "model_layout_version": 2,
                        **observation_schema_metadata(),
                    }
                ),
                CANONICAL_POSTS,
            )
        with (
            patch.object(cli, "training_schedule", return_value=None),
            patch.object(cli, "prepare_trial", side_effect=ValueError("test stop")) as prepare,
        ):
            with self.assertRaises(SystemExit):
                cli.main(["--canonical-posts", "--upgrade-demonstration"])
            prepare.assert_not_called()
            with self.assertRaisesRegex(SystemExit, "test stop"):
                cli.main(
                    [
                        "--canonical-posts",
                        "--expanded-owner-input",
                        "--upgrade-demonstration",
                        "--iterations",
                        "10",
                    ]
                )
            self.assertEqual(prepare.call_args.args[0].name, POST_SYMMETRY_TRIAL_NAME)
            self.assertTrue(prepare.call_args.kwargs["canonical_posts"])
            self.assertEqual(
                prepare.call_args.args[1].parts[-3:],
                ("expanded_owner_input", "training_checkpoint.pth.run", "backups"),
            )


if __name__ == "__main__":
    unittest.main()
