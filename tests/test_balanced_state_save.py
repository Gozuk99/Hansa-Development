import json
import tempfile
from dataclasses import replace
import unittest
from pathlib import Path
from unittest.mock import patch

from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.persistence import SaveGameError, load_game, save_game
from training import balanced_state_generator as generator


class BalancedStateSaveTests(unittest.TestCase):
    @staticmethod
    def sample():
        return generator.BalancedGeneratedState(
            game=create_headless_game(2, 3, seed=124),
            request=generator.BalancedGenerationRequest(
                124, 2, 3, generator.EndingCondition.NEAR_SCORE, prepare_ending_condition=False
            ),
            attempt_seed=124,
            development_range=(0, 0),
            prepared_player_index=0,
            focus_variants=(),
            starting_scores_by_seat=(0, 0, 0),
            starting_development_by_seat=(0, 0, 0),
        )

    def test_favour_payment_layout_uses_a_new_generated_state_id(self):
        sample = self.sample()
        with (
            patch.object(generator, "save_game", side_effect=lambda _game, path: path),
            patch.object(generator, "load_game"),
            patch.object(Path, "write_text") as write_metadata,
        ):
            for favour in (False, True):
                with self.subTest(favour=favour):
                    generated = replace(
                        sample,
                        request=replace(sample.request, use_emperors_favour=favour),
                    )
                    save, _ = generator.save_balanced_state(generated, "unused")
                    metadata = json.loads(write_metadata.call_args.args[0])
                    self.assertEqual(
                        metadata.get("favour_payment_layout_version"), 1 if favour else None
                    )
                    with patch.object(generator, "FAVOUR_PAYMENT_LAYOUT_VERSION", 2):
                        other, _ = generator.save_balanced_state(generated, "unused")
                    self.assertEqual(save != other, favour)

    def test_reads_and_validates_the_serialized_state_once(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(generator, "load_game", wraps=load_game) as reader,
            patch.object(
                generator, "validate_loaded_game", wraps=validate_loaded_game
            ) as redundant,
            patch("game.persistence.validate_loaded_game", wraps=validate_loaded_game) as verify,
        ):
            save, metadata = generator.save_balanced_state(self.sample(), directory)
            reader.assert_called_once_with(save)
            redundant.assert_not_called()
            self.assertEqual(verify.call_count, 2)  # Before writing, then inside load_game.
            self.assertTrue(metadata.is_file())

    def test_corrupt_readback_still_prevents_metadata_publication(self):
        def write_corrupt(game, path):
            result = save_game(game, path)
            result.write_bytes(b"not a save")
            return result

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(generator, "save_game", side_effect=write_corrupt),
        ):
            with self.assertRaisesRegex(SaveGameError, "Could not read saved game"):
                generator.save_balanced_state(self.sample(), directory)
            self.assertFalse(list(Path(directory).rglob("*.json")))

    def test_generated_acceptance_computes_projected_scores_once(self):
        for score, expected in ((0, True), (4, False)):
            with self.subTest(score=score):
                sample = self.sample()
                game = sample.game
                game.current_player.score = score
                with patch.object(
                    type(game),
                    "projected_scores",
                    autospec=True,
                    side_effect=type(game).projected_scores,
                ) as project:
                    self.assertIs(
                        generator._is_valid_generated_state(game, sample.request), expected
                    )
                    project.assert_called_once_with(game)

    def test_invalid_state_is_still_rejected_before_writing(self):
        invalid = self.sample()
        invalid.game.current_player.general_stock_squares = -1
        self.assertFalse(generator._is_valid_generated_state(invalid.game, invalid.request))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                SaveGameError, "Cannot save invalid game state:.*negative general_stock_squares"
            ):
                generator.save_balanced_state(invalid, directory)
            self.assertFalse(list(Path(directory).rglob("*.hansa")))
