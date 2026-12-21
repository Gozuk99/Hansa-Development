"""Read archived decisions without a model or a game-state update."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from ai.observation_encoder import ObservationEncoder
from game.action_groups import unmasked_action_groups
from game.game_runner import create_headless_game, legal_action_indices
from game.persistence import _serialize_snapshot
from game.turn_state import TurnPhase
from tests.htn_fixtures import base_seed_124_record
from training.archive_examples import archive_example


class ArchiveExampleTests(unittest.TestCase):
    def test_real_trace_alias_and_displacement_response_keep_board_unchanged(self):
        record = base_seed_124_record()
        game = create_headless_game(
            record.map_num,
            record.num_players,
            record.seed,
            explicit_bonus_end_turn=record.explicit_bonus_end_turn,
            britannia_rules_version=record.britannia_rules_version,
        )
        encoder = ObservationEncoder()
        checked = set()
        for action in record.action_trace:
            groups = unmasked_action_groups(game, legal_action_indices(game))
            target = next(group for group in groups if action in group)
            kind = None
            if len(groups) > 1 and len(target) > 1 and "aliases" not in checked:
                kind = "aliases"
            elif (
                len(groups) > 1
                and game.turn_phase is TurnPhase.DISPLACEMENT
                and game.active_player != game.current_player_index
                and "responder" not in checked
            ):
                kind = "responder"
            elif len(groups) == 1 and "forced" not in checked:
                kind = "forced"
            if kind is not None:
                before = _serialize_snapshot(game, None)
                result = archive_example(game, action, encoder=encoder)
                if kind == "forced":
                    self.assertIsNone(result)
                else:
                    self.assertEqual(result.observation.observer_index, game.active_player)
                    self.assertEqual(result.legal_groups[result.selected_group], target)
                    if kind == "aliases":
                        alternate = next(index for index in target if index != action)
                        alias = archive_example(game, alternate, encoder=encoder)
                        self.assertEqual(alias.selected_group, result.selected_group)
                        self.assertTrue(
                            torch.equal(alias.observation.features, result.observation.features)
                        )
                self.assertEqual(before, _serialize_snapshot(game, None))
                checked.add(kind)
            game.apply_ai_action(action)
        self.assertTrue(game.game_end)
        self.assertEqual(checked, {"aliases", "responder", "forced"})

    def test_rejects_illegal_action_bad_partition_or_wrong_observer(self):
        game = create_headless_game(1, 3, 124)
        legal = legal_action_indices(game)
        target = legal[0]
        with self.assertRaisesRegex(ValueError, "not legal"):
            archive_example(game, -1)
        with patch("training.archive_examples.unmasked_action_groups", return_value=((target,),)):
            with self.assertRaisesRegex(ValueError, "exactly once"):
                archive_example(game, target)
        with patch(
            "training.archive_examples.unmasked_action_groups",
            return_value=(legal, (target,)),
        ):
            with self.assertRaisesRegex(ValueError, "exactly once"):
                archive_example(game, target)
        encoder = ObservationEncoder()
        observation = encoder.build(game)
        for invalid in (
            replace(observation, observer_index=(game.active_player + 1) % len(game.players)),
            replace(observation, legal_action_mask=torch.zeros_like(observation.legal_action_mask)),
        ):
            with patch.object(encoder, "build", return_value=invalid):
                with self.assertRaisesRegex(ValueError, "acting seat"):
                    archive_example(game, target, encoder=encoder)
