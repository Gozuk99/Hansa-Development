from collections import Counter, defaultdict
from itertools import product
import json
import unittest

from tools import run_curriculum_training as cli

from training.upgrade_demonstration_curriculum import (
    DEMONSTRATION_ABILITIES,
    DEMONSTRATION_PROFILE,
    DEMONSTRATION_STAGES,
    demonstration_resume_origin,
    dual_upgrade_summary_lines,
    summarize_upgrade_rankings,
    upgrade_ranking_summary_lines,
    upgrade_demonstration_slot,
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

    def test_keys_schedule_uses_exact_bell_distribution_and_no_other_ability_network_size(self):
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

    def test_resume_uses_same_completed_schedule_and_rejects_incompatible_metadata(self):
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
                self.row(self.ranking(3, 4), self.ranking(1, 1)),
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
                    before, summarize_upgrade_rankings((self.row(self.ranking(1, 4), map_num=2),))
                )
            ),
            [],
        )

    def test_each_game_has_equal_weight_and_conflicting_changes_are_not_improvements(self):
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
