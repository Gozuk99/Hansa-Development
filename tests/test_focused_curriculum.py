from contextlib import redirect_stdout
import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.balanced_curriculum import BalancedCurriculumRunner, _PROFILE_BY_NAME
from training.focused_curriculum import FocusedCurriculumRunner, verify_focused_policy
from training.focused_plan import FOCUSED_SEED_WINDOW, FocusedSlot, focused_seed
from training.focused_states import generate_focused_start
from training.self_play import TrainingConfig
from training.targeted_state_generator import StateGenerationError


class FocusedCurriculumTests(unittest.TestCase):
    def test_generated_families_are_visible_under_live_training_policy(self):
        cases = (
            (1, 3, "early_upgrade", 0),
            (2, 4, "move_to_claim", 0),
            (1, 4, "move_to_claim", 1),
            (3, 3, "regional_move_to_claim", 0),
            (3, 5, "regional_move_to_claim", 3),
        )
        for board, seats, family, occurrence in cases:
            with self.subTest(board=board, players=seats, family=family):
                slot = FocusedSlot(0, True, board, seats, family, occurrence)
                for seed in range(600_001, 600_007):
                    try:
                        with redirect_stdout(StringIO()):
                            start = generate_focused_start(
                                slot,
                                seed,
                                move_profile=_PROFILE_BY_NAME[
                                    ("mid", "late", "end")[occurrence % 3]
                                ],
                            )
                            verify_focused_policy(
                                start, TrainingConfig(full_income_square_green_city=True)
                            )
                    except StateGenerationError:
                        continue
                    break
                else:
                    self.fail("No policy-visible focused witness in the bounded test seeds")

    def test_normal_evaluation_and_complete_collection_remain_parent_paths(self):
        runner = object.__new__(FocusedCurriculumRunner)
        stage, seed, directory = object(), 104, Path("unused")
        with patch.object(
            BalancedCurriculumRunner, "_generate_state", return_value="evaluation"
        ) as generate:
            self.assertEqual(
                runner._generate_state(stage, seed, directory, map_num=2, player_count=4),
                "evaluation",
            )
            generate.assert_called_once_with(stage, seed, directory, map_num=2, player_count=4)
        self.assertIs(
            FocusedCurriculumRunner._collect_training, BalancedCurriculumRunner._collect_training
        )

    def test_completed_cursor_and_focus_profile_are_explicitly_pinned(self):
        runner = object.__new__(FocusedCurriculumRunner)
        runner.config = SimpleNamespace(seed=124, retry_limit=5)
        runner.training_generation_number = 1_500
        runner.focused_origin_generation = 1_000
        runner.game_number = 2_000
        runner.report_game_number = 2_010
        runner.focused_holdout_id = "held-out"
        runner.trainer = SimpleNamespace(config=TrainingConfig(full_income_square_green_city=True))
        runner._focused_board_keys = {"prior"}
        runner._pending_focused_key = "new"
        self.assertFalse(runner._current_focus_slot().focused)
        with patch.object(BalancedCurriculumRunner, "_curriculum_state", return_value={}):
            state = runner._curriculum_state()
        self.assertEqual(state["focused_origin_generation"], 1_000)
        self.assertEqual(state["focused_holdout_id"], "held-out")
        self.assertTrue(state["focused_policy"]["full_income_square_green_city"])
        runner._record_completed_training_game()
        self.assertTrue(runner._current_focus_slot().focused)
        self.assertEqual(runner.training_generation_number, 1_501)
        self.assertEqual(runner._focused_board_keys, {"prior", "new"})

    def test_actual_attempt_seed_is_rejected_if_held_out(self):
        runner = object.__new__(FocusedCurriculumRunner)
        runner.focused_holdout_origins = {(2, 4, 123)}
        runner._verify_origin(2, 4, 124)
        with self.assertRaises(StateGenerationError):
            runner._verify_origin(2, 4, 123)

    def test_normal_profile_uses_disjoint_attempt_window_and_actual_origin(self):
        runner = object.__new__(FocusedCurriculumRunner)
        runner.config = SimpleNamespace(seed=124, retry_limit=5)
        runner.training_generation_number = runner.focused_origin_generation = 1000
        runner.game_number = 1200
        runner._focused_board_keys = set()
        runner._pending_focused_key = None
        selected_seed = focused_seed(1000, 2, 5)
        request_seed = runner.config.seed + runner.game_number * 10_007 + 2
        with TemporaryDirectory() as d:
            metadata = Path(d) / "state.json"
            actual = selected_seed + FOCUSED_SEED_WINDOW - 1
            metadata.write_text(json.dumps({"attempt_seed": actual}))
            descriptor = SimpleNamespace(
                seed=selected_seed, metadata_path=metadata, map_num=2, player_count=4
            )
            runner.focused_holdout_origins = {(2, 4, actual)}
            with patch.object(
                BalancedCurriculumRunner, "_generate_state", return_value=descriptor
            ) as generate:
                with self.assertRaisesRegex(StateGenerationError, "held-out evaluation"):
                    runner._generate_state(None, request_seed, Path(d))
                generate.assert_called_once_with(None, selected_seed, Path(d))
                metadata.write_text(
                    json.dumps({"attempt_seed": selected_seed + FOCUSED_SEED_WINDOW})
                )
                with self.assertRaisesRegex(StateGenerationError, "reserved setup seed window"):
                    runner._generate_state(None, request_seed, Path(d))
