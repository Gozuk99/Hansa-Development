from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_curriculum_training as cli
from training.curriculum import CurriculumConfig, TrainingSetupIntegrityError, csv_fields
from training.focused_plan import focused_recovery_seed, focused_seed

from training.upgrade_demonstration_curriculum import (
    DEMONSTRATION_ABILITIES,
    DEMONSTRATION_PROFILE,
    DEMONSTRATION_STAGES,
    UpgradeDemonstrationCurriculumRunner,
    UpgradeDemonstrationSlot,
    _generate_scheduled_demonstration,
    demonstration_resume_origin,
    dual_upgrade_summary_lines,
    summarize_upgrade_rankings,
    upgrade_ranking_summary_lines,
    upgrade_demonstration_slot,
    prepared_opening_mode,
)


class UpgradeDemonstrationCurriculumTests(unittest.TestCase):
    def test_upgrade_demo_command_parses_and_rejects_focused_switch(self):
        argv = [
            "--upgrade-demonstration",
            "--iterations",
            "500",
            "--batch",
            "100",
            "--disable-evaluation-sleep",
        ]
        args = cli.parse_args(argv)
        self.assertTrue(args.upgrade_demonstration)
        self.assertFalse(args.focused_curriculum)
        self.assertEqual((args.iterations, args.batch), (500, 100))
        self.assertTrue(args.disable_evaluation_sleep)
        with self.assertRaisesRegex(SystemExit, "Keep upgrade demonstration separate"):
            cli.main([*argv, "--focused-curriculum"])

    def test_one_batch_is_exactly_ninety_percent_and_covers_every_stratum_twice(self):
        slots = [upgrade_demonstration_slot(124, index) for index in range(500)]
        self.assertEqual(slots, [upgrade_demonstration_slot(124, i) for i in range(500)])
        demo = [slot for slot in slots if slot.demonstration]
        ordinary = [slot for slot in slots if not slot.demonstration]
        self.assertEqual((len(demo), len(ordinary)), (450, 50))
        dual = [slot for slot in demo if slot.dual_upgrade]
        self.assertGreaterEqual(len(dual), 42)
        self.assertLessEqual(len(dual), 45)
        self.assertTrue(all(slot.stage in ("mid", "late", "end") for slot in dual))
        self.assertTrue(all(not slot.dual_upgrade for slot in ordinary))
        self.assertTrue(
            all(
                not (slot.stage == "mid" and slot.ability == "Keys" and slot.network_size == 7)
                for slot in dual
            )
        )
        expected = set(product((1, 2, 3), (3, 4, 5), DEMONSTRATION_STAGES, DEMONSTRATION_ABILITIES))
        actual = Counter((s.map_num, s.player_count, s.stage, s.ability) for s in demo)
        self.assertEqual(actual, dict.fromkeys(expected, 2))
        self.assertEqual(set(s.approach for s in demo), {"place", "move", "displace"})
        self.assertEqual(
            {(s.map_num, s.player_count) for s in ordinary},
            set(product((1, 2, 3), (3, 4, 5))),
        )
        for start in range(0, len(slots), 10):
            self.assertEqual(sum(s.demonstration for s in slots[start : start + 10]), 9)

    def test_all_approaches_and_four_displacement_pairs_rotate_in_every_stratum(self):
        approaches, shapes = defaultdict(set), defaultdict(set)
        dual = Counter()
        for index in range(3000):  # 2700 demonstrations = twelve 225-cell cycles
            slot = upgrade_demonstration_slot(124, index)
            if not slot.demonstration:
                continue
            key = (slot.map_num, slot.player_count, slot.stage, slot.ability)
            approaches[key].add(slot.approach)
            if slot.dual_upgrade:
                dual[key] += 1
            if slot.approach == "displace":
                shapes[key].add((slot.attacker_shape, slot.defender_shape))
            else:
                self.assertIsNone(slot.attacker_shape)
                self.assertIsNone(slot.defender_shape)
        self.assertEqual(len(approaches), 225)
        self.assertEqual(len(shapes), 225)
        expected_dual = set(
            product((1, 2, 3), (3, 4, 5), ("mid", "late", "end"), DEMONSTRATION_ABILITIES)
        )
        self.assertTrue(set(dual) <= expected_dual)
        for key in expected_dual:
            if key[-2:] == ("mid", "Keys"):
                self.assertLessEqual(dual[key], 2)
            else:
                self.assertEqual(dual[key], 2)
        self.assertTrue(all(v == {"place", "move", "displace"} for v in approaches.values()))
        expected = set(product(("square", "circle"), repeat=2))
        self.assertTrue(all(value == expected for value in shapes.values()))

    def test_keys_schedule_uses_exact_bell_distribution_and_no_other_ability_network_size(
        self,
    ):
        slots = [upgrade_demonstration_slot(124, i) for i in range(5000)]
        keys = [s for s in slots if s.demonstration and s.ability == "Keys"]
        young = [s.network_size for s in keys if s.stage in ("fresh", "early")]
        mature = [s.network_size for s in keys if s.stage in ("mid", "late", "end")]
        self.assertEqual(Counter(young), {2: 180, 3: 180})
        self.assertEqual(Counter(mature), {2: 27, 3: 81, 4: 162, 5: 162, 6: 81, 7: 27})
        self.assertTrue(
            all(
                s.network_size is None
                for s in slots
                if not (s.demonstration and s.ability == "Keys")
            )
        )

    def test_resume_uses_same_completed_schedule_and_rejects_incompatible_metadata(
        self,
    ):
        policy = {"curriculum_seed": 124}
        self.assertEqual(demonstration_resume_origin({}, 987, "heldout", policy), 987)
        saved = {
            "upgrade_demonstration_profile": DEMONSTRATION_PROFILE,
            "upgrade_demonstration_origin_generation": 987,
            "upgrade_demonstration_holdout_id": "heldout",
            "upgrade_demonstration_policy": policy,
        }
        self.assertEqual(demonstration_resume_origin(saved, 1487, "heldout", policy), 987)
        for generation, holdout, current_policy in (
            (1488, "heldout", policy),
            (1487, "changed", policy),
            (1487, "heldout", {"curriculum_seed": 125}),
        ):
            with self.subTest(generation=generation, holdout=holdout, policy=current_policy):
                with self.assertRaises(ValueError):
                    demonstration_resume_origin(saved, generation, holdout, current_policy)
        incomplete = dict(saved)
        del incomplete["upgrade_demonstration_policy"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            demonstration_resume_origin(incomplete, 1487, "heldout", policy)


class UpgradeRankingSummaryTests(unittest.TestCase):
    @staticmethod
    def ranking(rank, groups, category="place", *, goal=False):
        return {
            "model_rank": rank,
            "legal_group_count": groups,
            "action_category": category,
            "top_k_eligible": rank <= 2,
            "is_goal_claim": goal,
        }

    @staticmethod
    def row(*rankings, map_num=1, stage="mid", ability="actions"):
        return {
            "map": map_num,
            "player_count": 3,
            "run": f"training_{stage}",
            "scenario": f"{stage}+upgrade_demo_{ability}_place",
            "upgrade_demonstration_rankings": json.dumps(rankings) if rankings else "",
        }

    def test_improve_and_worse_are_measured_from_matched_real_choices(self):
        before = summarize_upgrade_rankings(
            (
                self.row(
                    self.ranking(3, 4),
                    self.ranking(1, 1),
                    self.ranking(0, 4),
                    dict(self.ranking(1, 4), route_planned=True),
                    dict(self.ranking(1, 4), adaptive_goal_source="teacher"),
                    dict(self.ranking(1, 4), adaptive_goal_source="learned"),
                ),
                self.row(),  # Normal games and filler never contribute a ranking.
            )
        )
        after = summarize_upgrade_rankings((self.row(self.ranking(1, 4)),))
        key = "actions|place|1|3|mid"
        self.assertAlmostEqual(before[key][0], 100 / 3)
        self.assertEqual(before[key][1:], [0.0, 0.0])
        self.assertEqual(after[key], [100.0, 100.0, 100.0])
        self.assertIn("Place: baseline", "\n".join(upgrade_ranking_summary_lines({}, before)))
        self.assertIn("Place: improved", "\n".join(upgrade_ranking_summary_lines(before, after)))
        self.assertIn("Place: worse", "\n".join(upgrade_ranking_summary_lines(after, before)))
        self.assertEqual(
            list(
                upgrade_ranking_summary_lines(
                    before,
                    summarize_upgrade_rankings((self.row(self.ranking(1, 4), map_num=2),)),
                )
            ),
            [],
        )

    def test_each_game_has_equal_weight_and_conflicting_changes_are_not_improvements(
        self,
    ):
        long_game = self.row(*(self.ranking(1, 4) for _ in range(20)))
        short_game = self.row(self.ranking(4, 4))
        weighted = summarize_upgrade_rankings((long_game, short_game))
        key = "actions|place|1|3|mid"
        self.assertEqual(weighted[key], [50.0, 50.0, 50.0])
        # Average rank improves, but taking first choice disappears.
        before = summarize_upgrade_rankings(
            (
                self.row(
                    self.ranking(1, 4),
                    self.ranking(1, 4),
                    self.ranking(4, 4),
                    self.ranking(4, 4),
                    self.ranking(4, 4),
                ),
            )
        )
        after = summarize_upgrade_rankings((self.row(*(self.ranking(2, 4) for _ in range(5))),))
        self.assertIn(
            "Place: unchanged or mixed",
            "\n".join(upgrade_ranking_summary_lines(before, after)),
        )

    def test_claim_report_distinguishes_each_actual_upgrade(self):
        before = summarize_upgrade_rankings(
            (
                self.row(
                    self.ranking(1, 4, "claim"),
                    self.ranking(3, 4, "claim", goal=True),
                    ability="keys",
                ),
            )
        )
        after = summarize_upgrade_rankings(
            (
                self.row(
                    self.ranking(1, 4, "claim"),
                    self.ranking(1, 4, "claim", goal=True),
                    ability="keys",
                ),
            )
        )
        lines = "\n".join(upgrade_ranking_summary_lines(before, after))
        self.assertIn("Claim: improved", lines)
        self.assertIn("Keys upgrade Claim: improved", lines)
        self.assertNotIn("Actions upgrade Claim", lines)
        self.assertIn(
            "ranks above 33.3% → 100.0%",
            next(line for line in lines.splitlines() if line.startswith("Keys upgrade Claim:")),
        )
        only_prerequisite = summarize_upgrade_rankings(
            (self.row(self.ranking(1, 4, "claim"), ability="keys"),)
        )
        lines = "\n".join(upgrade_ranking_summary_lines({}, only_prerequisite))
        self.assertIn("Claim: baseline", lines)
        self.assertNotIn("Keys upgrade Claim", lines)


class DualUpgradeSummaryTests(unittest.TestCase):
    def test_pair_preference_and_actual_next_choice_have_separate_denominators(self):
        def row(primary, secondary, gap, next_choice):
            return {
                "scenario": f"mid+upgrade_demo_{primary}_place_dual_{secondary}",
                "upgrade_demonstration_rankings": json.dumps(
                    [
                        {"is_goal_claim": False, "other_upgrade_claims": []},
                        {
                            "is_goal_claim": True,
                            "other_upgrade_claims": [
                                {
                                    "ability": "Privilege",
                                    "q_gap_from_goal": 100.0,
                                    "is_planned_secondary": False,
                                },
                                {
                                    "ability": secondary.capitalize(),
                                    "q_gap_from_goal": gap,
                                    "is_planned_secondary": True,
                                },
                            ],
                            "planned_secondary_chosen_next": next_choice,
                        },
                    ]
                ),
            }

        rows = (
            row("actions", "bank", 1.0, True),
            row("bank", "actions", -2.0, False),
            row("actions", "bank", 0.0, None),
            row("bank", "actions", 2.0, None),
            {"scenario": "mid", "upgrade_demonstration_rankings": None},
        )
        self.assertEqual(
            list(dual_upgrade_summary_lines(rows)),
            [
                "Actions vs Bank: AI preferred Actions 1 times, Bank 2 times, tied 1; "
                "took the other upgrade next on its own 1/2 eligible decisions"
            ],
        )


class UpgradeDemonstrationRetryTests(unittest.TestCase):
    def setUp(self):
        self.slot = UpgradeDemonstrationSlot(
            0, True, 2, 5, "fresh", "Keys", "displace", "circle", "circle", 3
        )
        self.seed = 1_000_000_000_000

    def test_scheduled_developed_lesson_uses_real_longer_setup(self):
        from game.action_codec import DEFAULT_ACTION_CODEC
        from game.structured_actions import IncomeInteraction

        slot = UpgradeDemonstrationSlot(
            0, True, 1, 3, "end", "Actions", "displace", "circle", "square"
        )
        seed = 50124 + 20 * 100003
        actual, demo, used_seed = _generate_scheduled_demonstration(
            slot, seed, allow_fallback=False
        )
        self.assertEqual(actual, slot)
        self.assertEqual(used_seed, seed)
        first = DEFAULT_ACTION_CODEC.decode(demo.collector_actions[0][1])
        self.assertIsInstance(first, IncomeInteraction)
        self.assertTrue(demo.collector_actions[0][2])
        self.assertTrue(demo.collector_actions[1][2])
        self.assertEqual(demo.track_after, demo.track_before + 1)

    def test_exhausted_last_retry_can_replace_displacement_shape(self):
        from training.upgrade_demonstrations import UpgradeDemonstrationUnavailable

        result = object()
        with patch(
            "training.upgrade_demonstration_curriculum.generate_upgrade_demonstration",
            side_effect=[UpgradeDemonstrationUnavailable("exhausted")] * 2 + [result],
        ) as generate:
            actual, demo, used_seed = _generate_scheduled_demonstration(
                self.slot, self.seed, allow_fallback=True
            )
        self.assertIs(demo, result)
        self.assertEqual(
            (actual.map_num, actual.player_count, actual.stage, actual.ability),
            (2, 5, "fresh", "Keys"),
        )
        self.assertEqual(actual.network_size, 3)
        self.assertEqual(actual.approach, "displace")
        self.assertNotEqual((actual.attacker_shape, actual.defender_shape), ("circle", "circle"))
        self.assertEqual(used_seed, self.seed + 2_000_000_000)
        self.assertEqual(
            [c.args[2] for c in generate.call_args_list],
            [self.seed + i * 1_000_000_000 for i in range(3)],
        )

    def test_exhaustion_can_use_other_approach_but_not_other_lesson(self):
        from training.upgrade_demonstrations import UpgradeDemonstrationUnavailable

        result = object()

        def generate(*args, **kwargs):
            self.assertEqual(args[:2], (2, 5))
            self.assertEqual(args[3:5], ("fresh", "Keys"))
            self.assertEqual(kwargs["network_size"], 3)
            if args[-1] == "place":
                return result
            raise UpgradeDemonstrationUnavailable("exhausted")

        with patch(
            "training.upgrade_demonstration_curriculum.generate_upgrade_demonstration",
            side_effect=generate,
        ):
            actual, demo, _ = _generate_scheduled_demonstration(
                self.slot, self.seed, allow_fallback=True
            )
        self.assertEqual(
            (actual.approach, actual.attacker_shape, actual.defender_shape),
            ("place", None, None),
        )
        self.assertIs(demo, result)

    def test_fallback_is_bounded_and_requires_final_retry(self):
        from training.upgrade_demonstrations import UpgradeDemonstrationUnavailable

        for allow, count in ((False, 1), (True, 7)):
            with (
                self.subTest(allow=allow),
                patch(
                    "training.upgrade_demonstration_curriculum.generate_upgrade_demonstration",
                    side_effect=UpgradeDemonstrationUnavailable("exhausted"),
                ) as generate,
            ):
                with self.assertRaises(UpgradeDemonstrationUnavailable):
                    _generate_scheduled_demonstration(self.slot, self.seed, allow_fallback=allow)
                self.assertEqual(generate.call_count, count)

    def test_invariant_errors_are_not_recoverable(self):
        from training.targeted_state_generator import StateGenerationError

        for error in (
            StateGenerationError("broken invariant"),
            ValueError("invalid input"),
        ):
            with (
                self.subTest(error=error),
                patch(
                    "training.upgrade_demonstration_curriculum.generate_upgrade_demonstration",
                    side_effect=error,
                ) as generate,
            ):
                with self.assertRaises(type(error)):
                    _generate_scheduled_demonstration(self.slot, self.seed, allow_fallback=True)
                self.assertEqual(generate.call_count, 1)

    def test_final_emergency_is_truthful_fresh_game_in_same_cell(self):
        runner = object.__new__(UpgradeDemonstrationCurriculumRunner)
        runner.demonstration_holdout_origins = set()
        messages = []
        runner._report = messages.append
        seed = self.seed + 9_000_030_000
        descriptor = SimpleNamespace(
            map_num=2,
            player_count=5,
            seed=seed,
            scenario="fresh",
            upgrade_demonstration_actions=(),
        )
        with patch(
            "training.upgrade_demonstration_curriculum.BalancedCurriculumRunner._generate_state",
            return_value=descriptor,
        ) as generate:
            self.assertIs(
                runner._ordinary_emergency_state("stage", "dir", self.slot, self.seed),
                descriptor,
            )
            generate.assert_called_once_with("stage", seed, "dir", fresh_only=True)
            self.assertIn("ordinary Fresh game instead (no demonstration)", messages[0])
            descriptor.map_num = 1
            with self.assertRaisesRegex(TrainingSetupIntegrityError, "Emergency Fresh"):
                runner._ordinary_emergency_state("stage", "dir", self.slot, self.seed)

    def test_scheduled_generation_uses_emergency_only_on_final_exhaustion(self):
        from training.targeted_state_generator import StateGenerationError
        from training.upgrade_demonstrations import UpgradeDemonstrationUnavailable

        runner = object.__new__(UpgradeDemonstrationCurriculumRunner)
        runner.config = SimpleNamespace(seed=124, retry_limit=5)
        runner.game_number = 10
        runner.training_generation_number = 461597
        runner._current_slot = lambda: self.slot
        emergency = object()
        first_seed = 124 + 10 * 10_007
        with (
            patch(
                "training.upgrade_demonstration_curriculum._generate_scheduled_demonstration",
                side_effect=UpgradeDemonstrationUnavailable("exhausted"),
            ) as generate,
            patch.object(runner, "_ordinary_emergency_state", return_value=emergency) as fallback,
        ):
            with self.assertRaises(UpgradeDemonstrationUnavailable):
                runner._generate_state("stage", first_seed, "dir")
            fallback.assert_not_called()
            self.assertFalse(generate.call_args.kwargs["allow_fallback"])
            self.assertIs(runner._generate_state("stage", first_seed + 5, "dir"), emergency)
            self.assertTrue(generate.call_args.kwargs["allow_fallback"])
            fallback.assert_called_once()
        with (
            patch(
                "training.upgrade_demonstration_curriculum._generate_scheduled_demonstration",
                side_effect=StateGenerationError("integrity error"),
            ),
            patch.object(runner, "_ordinary_emergency_state") as fallback,
        ):
            with self.assertRaisesRegex(StateGenerationError, "integrity error"):
                runner._generate_state("stage", first_seed + 5, "dir")
            fallback.assert_not_called()

    def test_recovery_resamples_same_slot_then_uses_truthful_fresh_last_group(self):
        runner = object.__new__(UpgradeDemonstrationCurriculumRunner)
        runner.config = SimpleNamespace(seed=124, retry_limit=5)
        runner.training_generation_number = 461957
        runner.game_number = 10
        for slot in (self.slot, UpgradeDemonstrationSlot(99, False, 2, 5)):
            runner._current_slot = lambda: slot
            lesson = object()
            fallback = object()
            seed = 124 + 10 * 10_007
            with (
                patch.object(runner, "_generate_slot_state", return_value=lesson) as generate,
                patch.object(runner, "_ordinary_emergency_state", return_value=fallback) as fresh,
            ):
                for retry in range(6, 12):
                    expected = focused_recovery_seed(461957, retry, 5)
                    self.assertEqual(
                        runner._training_attempt_setup_seed(seed + retry, retry), expected
                    )
                    self.assertIs(
                        runner._generate_recovery_state("stage", seed + retry, "dir", retry),
                        lesson,
                    )
                    generate.assert_called_with(
                        "stage", "dir", slot, expected, allow_fallback=retry == 11
                    )
                fresh.assert_not_called()
                for retry in range(12, 18):
                    expected = focused_recovery_seed(461957, retry, 5)
                    self.assertIs(
                        runner._generate_recovery_state("stage", seed + retry, "dir", retry),
                        fallback,
                    )
                    fresh.assert_called_with(
                        "stage",
                        "dir",
                        slot,
                        expected,
                        reason="scheduled board or gameplay attempts exhausted",
                    )
                self.assertEqual(generate.call_count, 6)
                self.assertEqual(
                    runner._training_attempt_setup_seed(seed, 0),
                    focused_seed(461957, 0, 5),
                )
        with self.assertRaisesRegex(ValueError, "Recovery attempts"):
            runner._generate_recovery_state("stage", seed, "dir", 0)

    def test_ordinary_recovery_preserves_map_and_validates_seed(self):
        runner = object.__new__(UpgradeDemonstrationCurriculumRunner)
        runner.demonstration_holdout_origins = set()
        runner.config = SimpleNamespace(seed=self.seed)
        runner.prepared_opening_origin_index = 0
        # Exercise an ordinary unprepared slot, rather than accidentally
        # selecting the newly scheduled prepared opening.
        index = next(i for i in range(50) if prepared_opening_mode(self.seed, i) is None)
        slot = UpgradeDemonstrationSlot(index, False, 2, 5)
        descriptor = SimpleNamespace(
            map_num=2,
            player_count=5,
            metadata_path=None,
            seed=self.seed,
        )
        with patch(
            "training.upgrade_demonstration_curriculum.BalancedCurriculumRunner._generate_state",
            return_value=descriptor,
        ) as generate:
            self.assertIs(
                runner._generate_slot_state("stage", "dir", slot, self.seed, allow_fallback=False),
                descriptor,
            )
            generate.assert_called_once_with("stage", self.seed, "dir", fresh_only=False)
            descriptor.map_num = 1
            with self.assertRaisesRegex(TrainingSetupIntegrityError, "scheduled map/player"):
                runner._generate_slot_state("stage", "dir", slot, self.seed, allow_fallback=False)
            descriptor.map_num = 2
            descriptor.seed = self.seed - 1
            with self.assertRaisesRegex(TrainingSetupIntegrityError, "reserved setup seed"):
                runner._generate_slot_state("stage", "dir", slot, self.seed, allow_fallback=False)

    def test_failed_demo_generation_records_attempted_slot_not_previous_board(self):
        from training.upgrade_demonstrations import UpgradeDemonstrationUnavailable

        runner = object.__new__(UpgradeDemonstrationCurriculumRunner)
        runner._latest_descriptor = object()
        with patch(
            "training.upgrade_demonstration_curriculum._generate_scheduled_demonstration",
            side_effect=UpgradeDemonstrationUnavailable("exhausted"),
        ):
            with self.assertRaises(UpgradeDemonstrationUnavailable):
                runner._generate_slot_state(
                    "stage", "dir", self.slot, self.seed, allow_fallback=False
                )
        self.assertEqual(runner._latest_descriptor.seed, self.seed)
        self.assertEqual(
            (runner._latest_descriptor.map_num, runner._latest_descriptor.player_count),
            (2, 5),
        )
        self.assertEqual(runner._latest_descriptor.scenario, "fresh+upgrade_demo_keys_displace")
        self.assertEqual(runner._latest_descriptor.path, Path("dir") / f"pending-{self.seed}.hansa")


class UpgradeDemonstrationPartialRestartTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.paths = {
            "checkpoint_path": root / "checkpoint.pth",
            "playable_model_path": root / "model.pth",
            "csv_path": root / "results.csv",
            "backup_directory": root / "backups",
        }
        self.config = CurriculumConfig(training_games_per_batch=500)
        self.weights = object()
        self.trainer = SimpleNamespace(
            config=SimpleNamespace(
                opening_placement_preference=False,
                learn_avoidable_move_undos=False,
                full_income_square_green_city=False,
                disable_move_action=False,
                move_general_stock_threshold=0,
                detailed_profiling=False,
            ),
            curriculum_state={},
            model=self.weights,
        )
        self.paths["checkpoint_path"].touch()
        self.paths["playable_model_path"].touch()
        self.with_artifacts = patch(
            "training.upgrade_demonstration_curriculum._validate_backup_artifacts",
            side_effect=lambda checkpoint, model, **_: (
                self.trainer.curriculum_state
                if model.is_file()
                else self.fail("Missing playable model was not rejected")
            ),
        )
        self.with_artifacts.start()
        self.addCleanup(self.with_artifacts.stop)
        holdout = patch(
            "training.upgrade_demonstration_curriculum.verified_holdout",
            return_value=(set(), "heldout"),
        )
        holdout.start()
        self.addCleanup(holdout.stop)
        with self.paths["csv_path"].open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=csv_fields())
            writer.writeheader()
            writer.writerow({"game#": 500, "batch#": 1, "run": "evaluation"})
        self.trainer.curriculum_state = {
            "batch_complete": True,
            "batch_number": 1,
            "game_number": 500,
            "training_generation_number": 500,
            "results_sha256": hashlib.sha256(self.paths["csv_path"].read_bytes()).hexdigest(),
        }

    def runner(self):
        return UpgradeDemonstrationCurriculumRunner(self.trainer, self.config, **self.paths)

    def save_partial(self):
        runner = self.runner()
        runner.batch_number += 1
        runner.report_batch_number += 1
        for group in (6, 2):
            rows = []
            for _ in range(group):
                runner._record_completed_training_game()
                rows.append(
                    {
                        "game#": runner.report_game_number,
                        "batch#": runner.report_batch_number,
                        "run": "training_fresh",
                    }
                )
            runner._append_csv(rows)
            self.trainer.curriculum_state = runner._curriculum_state(batch_complete=False)
            self.assertEqual(
                self.trainer.curriculum_state["results_sha256"],
                hashlib.sha256(self.paths["csv_path"].read_bytes()).hexdigest(),
            )
        return runner

    def test_old_completed_context_resumes_existing_weights_csv_and_schedule(self):
        from training.upgrade_demonstration_curriculum import DEMONSTRATION_CONTEXT_PROTOCOL

        runner = self.runner()
        old = runner._curriculum_state(batch_complete=True)
        old.pop("upgrade_demonstration_context_protocol")
        old_csv = self.paths["csv_path"].read_bytes()
        old["results_sha256"] = hashlib.sha256(old_csv).hexdigest()
        self.trainer.curriculum_state = old
        resumed = self.runner()
        self.assertIs(resumed.trainer.model, self.weights)
        self.assertEqual(resumed.training_generation_number, runner.training_generation_number)
        self.assertEqual(resumed._current_slot(), runner._current_slot())
        self.assertEqual(self.paths["csv_path"].read_bytes(), old_csv)
        self.assertEqual(
            resumed._curriculum_state()["upgrade_demonstration_context_protocol"],
            DEMONSTRATION_CONTEXT_PROTOCOL,
        )

    def test_old_partial_context_rejected_before_regeneration_even_with_planner_off(self):
        self.save_partial()
        saved = self.trainer.curriculum_state.copy()
        self.trainer.config.route_planning = False
        csv_bytes = self.paths["csv_path"].read_bytes()
        for old in (None, "legacy-income-first"):
            with self.subTest(old=old):
                self.trainer.curriculum_state = saved.copy()
                if old is None:
                    self.trainer.curriculum_state.pop("upgrade_demonstration_context_protocol")
                else:
                    self.trainer.curriculum_state["upgrade_demonstration_context_protocol"] = old
                with (
                    patch(
                        "training.upgrade_demonstration_curriculum.generate_upgrade_demonstration"
                    ) as generate,
                    patch(
                        "training.upgrade_demonstration_curriculum.validate_legacy_upgrade_partial"
                    ) as legacy,
                    self.assertRaisesRegex(ValueError, "generator changed"),
                ):
                    self.runner()
                generate.assert_not_called()
                legacy.assert_not_called()
                self.assertIs(self.trainer.model, self.weights)
                self.assertEqual(self.paths["csv_path"].read_bytes(), csv_bytes)

    def test_partial_restarts_next_batch_at_same_absolute_cursor_and_same_weights(self):
        previous = self.save_partial()
        restart = self.runner()
        self.assertIs(restart.trainer.model, self.weights)
        self.assertEqual(restart.training_generation_number, 508)
        self.assertEqual(restart.demonstration_origin_generation, 500)
        self.assertEqual(restart.report_batch_number, 2)
        self.assertEqual(restart.report_game_number, 508)
        self.assertEqual(restart._current_slot(), previous._current_slot())
        self.assertEqual(restart.demonstration_resume_offset, 8)
        slots = [upgrade_demonstration_slot(124, index) for index in range(8, 508)]
        self.assertEqual(sum(slot.demonstration for slot in slots), 450)
        restart.batch_number += 1
        restart.report_batch_number += 1
        for _ in range(500):
            restart._record_completed_training_game()
        finished = restart._curriculum_state()
        self.assertEqual(finished["upgrade_demonstration_resume_offset"], 8)
        self.assertEqual(
            demonstration_resume_origin(
                finished, 1008, "heldout", finished["upgrade_demonstration_policy"]
            ),
            500,
        )

    def test_unbound_and_mismatched_rejected_missing_csv_restarts(self):
        self.save_partial()
        original = self.trainer.curriculum_state.copy()
        self.trainer.curriculum_state.pop("upgrade_demonstration_partial_version")
        with self.assertRaisesRegex(ValueError, "Restore a verified"):
            self.runner()
        self.trainer.curriculum_state = original
        self.paths["playable_model_path"].unlink()
        with self.assertRaisesRegex(ValueError, "Missing the partial checkpoint"):
            self.runner()
        self.paths["playable_model_path"].touch()
        with self.paths["csv_path"].open("a", encoding="utf-8") as output:
            output.write("changed")
        with self.assertRaisesRegex(ValueError, "results CSV do not match"):
            self.runner()
        self.paths["csv_path"].unlink()
        restart = self.runner()
        self.assertTrue(restart._start_new_results_csv)
        self.assertEqual(restart.training_generation_number, 508)
        self.assertEqual(restart.report_game_number, 508)
        self.assertIs(restart.trainer.model, self.weights)

    def test_external_log_change_before_next_save_is_rejected(self):
        previous = self.save_partial()
        with self.paths["csv_path"].open("a", encoding="utf-8") as output:
            output.write("changed")
        with self.assertRaisesRegex(ValueError, "changed during"):
            previous._append_csv([])

    def test_mismatched_partial_report_number_rejected(self):
        self.save_partial()
        self.trainer.curriculum_state["partial_report_game_number"] += 1
        with self.assertRaisesRegex(ValueError, "does not match saved results"):
            self.runner()

    def test_legacy_missing_csv_requires_separate_validation_and_preserves_original(self):
        self.save_partial()
        saved = self.trainer.curriculum_state
        saved.pop("results_sha256")
        saved.pop("upgrade_demonstration_partial_version")
        self.paths["csv_path"].unlink()
        evidence = {"retained_training_games": 8, "new_report_only": True}
        with patch(
            "training.upgrade_demonstration_curriculum.validate_legacy_upgrade_partial",
            return_value=evidence,
        ) as verified:
            migrated = self.runner()
            verified.assert_called_once()
        self.assertTrue(migrated._start_new_results_csv)
        self.assertEqual(migrated.training_generation_number, 508)
        self.assertEqual(migrated.report_batch_number, 2)
        self.assertEqual(migrated.demonstration_resume_offset, 8)
        self.assertIs(migrated.trainer.model, self.weights)
        with patch(
            "training.upgrade_demonstration_curriculum.BalancedCurriculumRunner.run",
            return_value=None,
        ):
            migrated.run()
        preserved = self.paths["backup_directory"] / "legacy_batch_0002"
        self.assertTrue((preserved / "training_checkpoint.pth").is_file())
        self.assertTrue((preserved / "hansa_nn_model.pth").is_file())
        self.assertFalse(self.paths["csv_path"].exists())
        self.assertFalse((preserved / "results.csv").exists())
