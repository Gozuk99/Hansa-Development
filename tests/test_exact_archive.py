"""Exact-only completed game archive regression independent of HTN syntax."""

from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from drawing.game_window import GameWindow
from experiments.human_teacher import eligible_actions, sample_archives
from game.game_config import PlayerControl
from game.action_schema import LEGACY_ACTION_SCHEMA_VERSION, LEGACY_ACTION_SCHEMA_FINGERPRINT
from notation.exact_archive import digest, save_exact_game
from tests.test_htn_rotation_export import _completed_rotation_game
from tools.audit_played_archive import audit, verified_archive_examples


class ExactArchiveTests(unittest.TestCase):
    def test_desktop_fallback_replays_wholly_stationary_move_and_teaches_winner(self):
        record, played = _completed_rotation_game("stationary")
        game = deepcopy(played)
        winner = game.end_the_game()[0]
        for player in game.players:
            player.control = PlayerControl.HUMAN if player is winner else PlayerControl.HARD
        window = object.__new__(GameWindow)
        window.game = game
        window._htn_actions = list(record.action_trace)
        window._htn_favours = None
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch(
                "notation.exact_archive.save_exact_game",
                side_effect=partial(save_exact_game, root=root),
            ):
                window.save_completed_for_learning()
                self.assertEqual(window.htn_status, "Exact game saved for learning")
                window.save_completed_for_learning()
            (path,) = root.rglob("*.exact")
            self.assertFalse(list(root.rglob("*.htn")))
            legacy = json.loads(path.read_bytes())
            legacy["payload"]["recording"].update(
                action_schema_version=LEGACY_ACTION_SCHEMA_VERSION,
                action_schema_fingerprint=LEGACY_ACTION_SCHEMA_FINGERPRINT,
            )
            legacy["sha256"] = digest(legacy["payload"])
            path.write_text(json.dumps(legacy, indent=2) + "\n", encoding="utf-8")
            original = path.read_bytes()
            with patch(
                "notation.exact_archive.save_exact_game",
                side_effect=partial(save_exact_game, root=root),
            ):
                window.save_completed_for_learning()
            self.assertEqual(window.htn_status, "Exact game saved for learning")
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(
                json.loads(original)["payload"]["recording"]["action_trace"],
                list(record.action_trace),
            )
            self.assertEqual(sample_archives(root, random.Random(1)), [path])
            result = audit([path], root=root)["games"][0]
            self.assertEqual(result["scores"], tuple(p.final_score for p in game.players))
            self.assertEqual(result["human_winner_seats"], [game.players.index(winner) + 1])
            (examples,) = verified_archive_examples(
                [path],
                root=root,
                eligible_actions=partial(eligible_actions, full_income_square_green_city=True),
            ).values()
            self.assertTrue(examples)
            from experiments import human_teacher
            from experiments.tests.test_human_teacher import HumanTeacherTests
            from experiments.tests.test_search_teacher import FixedPolicy
            import torch

            example = examples[0]
            better = example.legal_groups[example.selected_group]
            baseline = next(
                g for i, g in enumerate(example.legal_groups) if i != example.selected_group
            )
            model = FixedPolicy(baseline[0], better[0])
            with torch.no_grad():
                model.bias.zero_()
                model.bias[list(baseline)] = 100
                model.bias[list(better)] = 90
            runner = HumanTeacherTests().runner(model)
            with patch.object(human_teacher, "sample_decisions", return_value=[example]):
                receipt = human_teacher.teach_batch(runner, root=root)
            self.assertTrue(receipt["updated"], receipt)
            self.assertEqual(receipt["q_margin_improved"], 1)
            self.assertEqual(path.read_bytes(), original)
            tampered = json.loads(original)
            tampered["payload"]["outcome"]["scores"][0] += 1
            path.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError, "integrity"):
                audit([path], root=root)
            tampered["sha256"] = digest(tampered["payload"])
            path.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError, "normal game ending"):
                audit([path], root=root)

    def test_same_history_in_both_formats_is_not_taught_twice(self):
        from game.game_runner import FAVOUR_ACTION_TIMING_VERSION
        from notation.export_base import export_base_game
        from notation.played_archive import save_played_game
        from experiments import human_teacher
        from experiments.tests.test_human_teacher import HumanTeacherTests
        from experiments.tests.test_search_teacher import FixedPolicy

        record, played = _completed_rotation_game("mixed")
        game = deepcopy(played)
        humans = tuple(sorted(game.players.index(p) + 1 for p in game.end_the_game()))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            htn = save_played_game(
                export_base_game(record),
                map_num=record.map_num,
                player_count=record.num_players,
                setup_seed=record.seed,
                human_seats=humans,
                action_trace=record.action_trace,
                root=root,
                explicit_bonus_end_turn=record.explicit_bonus_end_turn,
                britannia_rules_version=record.britannia_rules_version,
                green_city_tribute_rules_version=record.green_city_tribute_rules_version,
            )
            exact = save_exact_game(
                game,
                record.action_trace,
                None,
                humans,
                timing=FAVOUR_ACTION_TIMING_VERSION,
                root=root,
            )
            with self.assertRaisesRegex(ValueError, "only once"):
                audit([htn, exact], root=root)
            runner = HumanTeacherTests().runner(FixedPolicy())
            receipt = human_teacher.teach_batch(runner, root=root)
            self.assertEqual(len(receipt["archive_ids"]), 1, receipt)
            self.assertEqual(receipt["statuses"]["invalid_or_unsupported"], 1)
