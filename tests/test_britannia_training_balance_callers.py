"""Wider Britannia score balance is an opt-in for qualifying training boards."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from training import balanced_curriculum as balanced
from training.balanced_state_generator import (
    DEFAULT_PROJECTED_SCORE_SPREAD,
    BRITANNIA_END_TRAINING_SCORE_SPREAD,
    EndingCondition,
)
from training import upgrade_demonstration_curriculum as curriculum
from training.upgrade_demonstrations import generate_upgrade_demonstration


class ObserveRequest(RuntimeError):
    """Stop before generating a board in caller-scoping tests."""


class BritanniaTrainingBalanceCallerTests(TestCase):
    def test_balanced_only_widens_qualifying_training_requests(self):
        for map_num in (1, 2, 3):
            for stage in ("mid", "late", "end"):
                for condition in EndingCondition:
                    for training in (False, True):
                        with self.subTest(
                            map_num=map_num, stage=stage, condition=condition, training=training
                        ):
                            runner = object.__new__(balanced.BalancedCurriculumRunner)
                            runner.training_generation_number = balanced.ENDING_CONDITIONS.index(
                                condition
                            )
                            runner._configuration_for_game = Mock(return_value=(map_num, 5))
                            profile = balanced._PROFILE_BY_NAME[stage]
                            runner._maturity_for_game = Mock(return_value=profile)
                            runner._evaluation_maturity_for_seed = Mock(return_value=profile)
                            runner._move_continuation_spec = Mock(return_value=None)
                            kwargs = {} if training else {"map_num": map_num, "player_count": 5}
                            with patch.object(
                                balanced, "generate_balanced_state", side_effect=ObserveRequest
                            ) as generate:
                                with self.assertRaises(ObserveRequest):
                                    runner._generate_state(None, 123, Path("unused"), **kwargs)
                            request = generate.call_args.args[0]
                            expected = (
                                BRITANNIA_END_TRAINING_SCORE_SPREAD
                                if training
                                and map_num == 3
                                and stage == "end"
                                and condition is EndingCondition.NEAR_SCORE
                                else DEFAULT_PROJECTED_SCORE_SPREAD
                            )
                            self.assertEqual(request.projected_score_spread, expected)
                            self.assertEqual(request.score_range, profile.score_range)
                            self.assertEqual(request.round_range, profile.round_range)
                            self.assertEqual(request.ending_condition, condition)

    def test_upgrade_schedule_only_opts_in_for_map3_end_balanced_lessons(self):
        for map_num in (1, 2, 3):
            for stage in ("fresh", "early", "mid", "late", "end"):
                for ability, network_size in (("Actions", None), ("Keys", 3)):
                    with self.subTest(map_num=map_num, stage=stage, ability=ability):
                        slot = curriculum.UpgradeDemonstrationSlot(
                            0, True, map_num, 5, stage, ability, "place", network_size=network_size
                        )
                        with patch.object(
                            curriculum, "generate_upgrade_demonstration", return_value=object()
                        ) as generate:
                            curriculum._generate_scheduled_demonstration(
                                slot, 1000, allow_fallback=False
                            )
                        expected = (
                            BRITANNIA_END_TRAINING_SCORE_SPREAD
                            if map_num == 3 and stage == "end" and network_size is None
                            else DEFAULT_PROJECTED_SCORE_SPREAD
                        )
                        self.assertEqual(
                            generate.call_args.kwargs["projected_score_spread"], expected
                        )

    def test_direct_upgrade_generator_preserves_default_and_forwards_opt_in(self):
        profile = balanced._PROFILE_BY_NAME["end"]
        for kwargs, expected in (
            ({}, DEFAULT_PROJECTED_SCORE_SPREAD),
            (
                {"projected_score_spread": BRITANNIA_END_TRAINING_SCORE_SPREAD},
                BRITANNIA_END_TRAINING_SCORE_SPREAD,
            ),
        ):
            with self.subTest(kwargs=kwargs):
                with patch(
                    "training.upgrade_demonstrations.generate_balanced_state",
                    side_effect=ObserveRequest,
                ) as generate:
                    with self.assertRaises(ObserveRequest):
                        generate_upgrade_demonstration(
                            3, 5, 124, "end", "Actions", maturity_profile=profile, **kwargs
                        )
                request = generate.call_args.args[0]
                self.assertEqual(request.projected_score_spread, expected)
                self.assertEqual(request.score_range, (16, 17))
                self.assertEqual(request.round_range, (16, 20))

    def test_direct_upgrade_generator_rejects_widening_nonqualifying_lessons(self):
        for map_num, stage, ability, network_size in (
            (1, "end", "Actions", None),
            (2, "end", "Actions", None),
            (3, "mid", "Actions", None),
            (3, "end", "Keys", 3),
        ):
            with self.subTest(map_num=map_num, stage=stage, ability=ability):
                with self.assertRaisesRegex(ValueError, "Britannia End generated lesson"):
                    generate_upgrade_demonstration(
                        map_num,
                        5,
                        124,
                        stage,
                        ability,
                        network_size=network_size,
                        projected_score_spread=BRITANNIA_END_TRAINING_SCORE_SPREAD,
                    )
