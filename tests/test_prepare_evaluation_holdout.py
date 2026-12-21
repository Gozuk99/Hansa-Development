import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from game.persistence import load_game
from tools.evaluation_suite import suite_fingerprint
from tools.prepare_evaluation_holdout import STRATA, validate_plan
from tools.report_paired_evaluation import holdout_plan

SCRIPT = Path(__file__).resolve().parents[1] / "tools/prepare_evaluation_holdout.py"


def sample_plan():
    return {
        "engine_revision": "a" * 40,
        "max_actions": 5_000,
        "fixtures": [
            {
                "name": f"test-{index}",
                "seed": 124 + index,
                "map_num": board,
                "player_count": seats,
                "round": target,
            }
            for index, (board, seats, target) in enumerate(
                (board, seats, target) for board, seats in sorted(STRATA) for target in (None, 2)
            )
        ],
    }


class PrepareEvaluationHoldoutTests(unittest.TestCase):
    def test_rejects_duplicate_and_known_seeds(self):
        for kind in ("duplicate", "monitoring", "excluded"):
            plan = sample_plan()
            first, second = plan["fixtures"][:2]
            known = set()
            if kind == "duplicate":
                second["seed"] = first["seed"]
            elif kind == "monitoring":
                known.add(first["seed"])
            else:
                plan["excluded_seeds"] = [first["seed"]]
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "already in use"):
                validate_plan(plan, known)

    def test_requires_planned_fresh_and_midgame_in_every_cell(self):
        plan = sample_plan()
        plan["fixtures"].pop()
        with self.assertRaisesRegex(ValueError, "each of the nine"):
            validate_plan(plan, set())

    def test_synthetic_endgame_rejects_unknown_ending_condition(self):
        plan = sample_plan()
        plan["fixtures"] = [{**plan["fixtures"][0], "ending_condition": "other"}]
        with self.assertRaisesRegex(ValueError, "invalid ending_condition"):
            validate_plan(plan, set(), synthetic_endgame=True)

    def run_cli(self, directory, plan, *options):
        input_file = directory / "synthetic-plan.json"
        input_file.write_text(json.dumps(plan), encoding="utf-8")
        return subprocess.run(
            [
                sys.executable,
                "-B",
                str(SCRIPT),
                str(input_file),
                str(directory / "output"),
                *options,
            ],
            check=False,
            capture_output=True,
            text=True,
            cwd=directory,
            timeout=90,
        )

    def test_real_cli_builds_a_suite_without_loading_a_model(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            result = self.run_cli(root, sample_plan())
            self.assertEqual(result.returncode, 0, result.stderr)
            suite = root / "output"
            manifest = suite / "manifest.json"
            entries = json.loads(manifest.read_text())
            saved = load_game(suite / entries[1]["save_file"], restore_ai_model=False)
            self.assertEqual(saved.round_number, 2)
            metadata = json.loads((suite / entries[1]["metadata_file"]).read_text())
            self.assertGreater(metadata["cut_after_interactions"], 0)
            self.assertGreater(
                len(metadata["source_replay"]["action_trace"]), metadata["cut_after_interactions"]
            )
            plan_bytes = (root / "synthetic-plan.json").read_bytes()
            self.assertEqual(metadata["plan_sha256"], hashlib.sha256(plan_bytes).hexdigest())
            fingerprint, _ = suite_fingerprint(suite, entries)
            self.assertIn(fingerprint, result.stdout)

            # Verify compatibility with the same coverage gate; no models are played.
            config = root / "mock-run-config.json"
            config.write_text(
                json.dumps({"evaluation_suite_sha256": fingerprint, "head_to_head_limit": None})
            )
            monitoring = SCRIPT.parents[1] / "training_data/generated/evaluation/manifest.json"
            self.assertEqual(len(holdout_plan(manifest, monitoring, config)), 18)
            original = manifest.read_bytes()
            self.assertNotEqual(self.run_cli(root, sample_plan()).returncode, 0)
            self.assertEqual(manifest.read_bytes(), original)

    def test_synthetic_endgame_cli_pins_a_distinct_setup_seed(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            plan = {
                "engine_revision": "a" * 40,
                "fixtures": [
                    {"name": "britannia-5p", "seed": 960072672, "map_num": 3, "player_count": 5},
                    {
                        "name": "base-markers",
                        "seed": 10,
                        "map_num": 1,
                        "player_count": 3,
                        "ending_condition": "near_bonus_markers",
                    },
                    {
                        "name": "base-cities",
                        "seed": 8,
                        "map_num": 1,
                        "player_count": 3,
                        "ending_condition": "near_completed_cities",
                    },
                ],
            }
            result = self.run_cli(root, plan, "--synthetic-endgame")
            self.assertEqual(result.returncode, 0, result.stderr)
            suite = root / "output"
            entries = json.loads((suite / "manifest.json").read_text())
            self.assertEqual(len(entries), 3)
            entry = entries[0]
            saved = load_game(suite / entry["save_file"], restore_ai_model=False)
            self.assertEqual((saved.map_num, len(saved.players)), (3, 5))
            self.assertEqual(entry["seed"], 960072672)
            self.assertEqual(entry["setup_seed"], saved.seed)
            self.assertEqual(saved.seed, 961072675)
            self.assertEqual(entry["starting_seat"], saved.current_player.order)
            self.assertEqual(entry["scenario"], "endgame")
            metadata = json.loads((suite / entry["metadata_file"]).read_text())
            self.assertEqual(metadata["policy"], "synthetic_two_action_score_witness")
            self.assertEqual(
                [entry["ending_condition"] for entry in entries],
                ["near_score", "near_bonus_markers", "near_completed_cities"],
            )
            for entry in entries:
                metadata = json.loads((suite / entry["metadata_file"]).read_text())
                self.assertEqual(metadata["ending_condition"], entry["ending_condition"])
            marker_start = load_game(suite / entries[1]["save_file"], restore_ai_model=False)
            self.assertFalse(marker_start.selected_map.bonus_marker_pool)
            city_start = load_game(suite / entries[2]["save_file"], restore_ai_model=False)
            self.assertEqual(
                city_start.current_full_cities_count, city_start.selected_map.max_full_cities - 1
            )
            fingerprint, _ = suite_fingerprint(suite, entries)
            self.assertIn(f"Suite SHA-256: {fingerprint}", result.stdout)

    def test_synthetic_endgame_preflights_every_witness_before_creating_output(self):
        for excluded_seed, expected_error in (
            (None, "No two-paid-action"),
            (961072675, "Actual setup seed is repeated or excluded"),
        ):
            with self.subTest(excluded_seed=excluded_seed), TemporaryDirectory() as temp:
                root = Path(temp)
                plan = {
                    "engine_revision": "a" * 40,
                    "excluded_seeds": [excluded_seed] if excluded_seed else [],
                    "fixtures": [
                        {"name": "base-3p", "seed": 960000130, "map_num": 1, "player_count": 3},
                        {
                            "name": "britannia-5p",
                            "seed": 960072672 if excluded_seed else 960035100,
                            "map_num": 3,
                            "player_count": 5,
                        },
                    ],
                }
                result = self.run_cli(root, plan, "--synthetic-endgame")
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(expected_error, result.stderr)
                self.assertFalse((root / "output").exists())

    def test_missing_round_does_not_publish_a_manifest(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            plan = sample_plan()
            plan["fixtures"][1]["round"] = 1000
            result = self.run_cli(root, plan)
            self.assertEqual(result.returncode, 2)
            self.assertIn("never reached", result.stderr)
            self.assertFalse((root / "output/manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
