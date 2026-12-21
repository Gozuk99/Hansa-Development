"""Synthetic planner checks: no model or game is played."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from game.game_config import GameConfiguration, human_players
from game.game_runner import create_headless_game
from game.structured_actions import PostInteraction, PieceShape
from game.turn_state import TurnPhase
from training import mixed_batch_plan as mixed
from training.practice_positions import save_practice_position
from training.training_balance import CONFIGURATIONS


class MixedBatchPlanTests(unittest.TestCase):
    def setUp(self):
        self.paths = tuple(Path(f"practice-{i}.hansa") for i in range(mixed.SAVED_PAIRS))
        self.suite = Path("held-out")
        self.root = Path("managed-training")
        self.games = {}
        for i, path in enumerate(self.paths):
            board, seats = CONFIGURATIONS[i % len(CONFIGURATIONS)]
            self.games[path] = SimpleNamespace(
                map_num=board,
                players=[None] * seats,
                seed=i,
                game_end=False,
                turn_phase=TurnPhase.ACTIONS,
                ai_action_mask=lambda: [True, True],
            )
        self.metadata = self.enterContext(patch.object(mixed, "practice_position_metadata"))
        self.enterContext(patch.object(mixed, "configure_simulation_rules"))
        self.enterContext(patch.object(mixed, "_file_sha256", side_effect=lambda path: path.name))
        self.enterContext(
            patch.object(
                mixed,
                "load_practice_position",
                side_effect=lambda path, *, root: (self.games[path], {}),
            )
        )
        self.canonical = self.enterContext(
            patch.object(mixed, "message_neutral_position_key", side_effect=lambda game: game.seed)
        )
        self.groups = self.enterContext(
            patch.object(mixed, "unmasked_action_groups", return_value=((0,), (1,)))
        )
        self.holdout = self.enterContext(
            patch.object(mixed, "verified_holdout", return_value=(frozenset(), "fixed-id"))
        )
        self.overlap = self.enterContext(patch.object(mixed, "verify_practice_disjoint"))

    def build(self, paths=None, *, seed=124):
        return mixed.build_mixed_batch_plan(
            self.paths if paths is None else paths,
            seed=seed,
            practice_root=self.root,
            evaluation_suite=self.suite,
        )

    def test_exact_counts_and_balanced_fresh_rotation(self):
        plan = self.build()
        self.assertEqual(
            plan.counts(), {"fresh_games": 250, "saved_pairs": 125, "saved_games": 250}
        )
        for offset in (0, 1, 27):
            actual = plan.fresh_configurations(offset)
            counts = Counter(actual)
            self.assertEqual(sum(counts.values()), 250)
            self.assertEqual(set(counts), set(CONFIGURATIONS))
            self.assertEqual(set(counts.values()), {27, 28})
            self.assertEqual(actual, self.build().fresh_configurations(offset))
        self.assertNotEqual(plan.fresh_configurations(0), plan.fresh_configurations(1))
        self.holdout.assert_called_with((self.suite,), pin_assets=True)
        self.overlap.assert_called_with(list(self.games.values()), held_out=frozenset())

    def test_resume_identity_pins_order_bytes_and_seed(self):
        plan = self.build()
        mixed.verify_mixed_plan_resume(plan, plan.identity)
        mixed.verify_mixed_plan_resume(plan, self.build().identity)
        mixed.verify_mixed_plan_resume(plan, None)
        for other in (None, self.build(tuple(reversed(self.paths))), self.build(seed=125)):
            with self.assertRaisesRegex(ValueError, "same saved positions"):
                mixed.verify_mixed_plan_resume(other, plan.identity)
        with patch.object(mixed, "_file_sha256", side_effect=lambda path: path.name + "-changed"):
            with self.assertRaisesRegex(ValueError, "same saved positions"):
                mixed.verify_mixed_plan_resume(self.build(), plan.identity)

    def test_refuses_short_pool_and_duplicate_position(self):
        with self.assertRaisesRegex(ValueError, "exactly 125"):
            self.build(self.paths[:-1])
        with self.assertRaisesRegex(ValueError, "same board"):
            self.build((*self.paths[:-1], self.paths[0]))

    def test_refuses_snapshots_from_same_starting_setup(self):
        same_stratum = self.games[self.paths[len(CONFIGURATIONS)]]
        same_stratum.seed = 0
        self.canonical.side_effect = lambda game: id(game)
        with self.assertRaisesRegex(ValueError, "one position"):
            self.build()

    def test_refuses_missing_variety_and_holdout_overlap(self):
        self.overlap.side_effect = ValueError("belongs to held-out eval")
        with self.assertRaisesRegex(ValueError, "held-out eval"):
            self.build()
        for path in self.paths[:: len(CONFIGURATIONS)]:
            self.games[path].map_num = 2
        with self.assertRaisesRegex(ValueError, "missing map 1/3 players"):
            self.build()

    def test_cannot_use_untrusted_files_or_fewer_than_two_distinct_choices(self):
        self.metadata.side_effect = ValueError("Choose an active practice position")
        with patch.object(mixed, "_file_sha256") as digest:
            with self.assertRaisesRegex(ValueError, "active practice position"):
                self.build()
            digest.assert_not_called()
        self.metadata.side_effect = None
        self.groups.return_value = ((0, 1),)
        with self.assertRaisesRegex(ValueError, "two distinct legal choices"):
            self.build()

    def test_refuses_file_changed_during_validation(self):
        with patch.object(mixed, "_file_sha256", side_effect=("before", "after")):
            with self.assertRaisesRegex(ValueError, "save changed"):
                self.build()


class ManagedInputTests(unittest.TestCase):
    def test_accepts_one_real_managed_save_before_rejecting_its_duplicate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            game = GameConfiguration(
                map_num=2, player_count=4, player_controls=human_players(4), seed=124
            ).create_game()
            saved = save_practice_position(game, stage="fresh", root=root)
            with self.assertRaisesRegex(ValueError, "same board"):
                mixed.build_mixed_batch_plan(
                    (saved,) * mixed.SAVED_PAIRS,
                    seed=124,
                    evaluation_suite=root / "held-out",
                    practice_root=root,
                )

    def test_legacy_midturn_britannia_is_rejected_before_plan_can_train(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            game = create_headless_game(
                3, 4, seed=124, explicit_bonus_end_turn=False, britannia_rules_version=0
            )
            place = next(
                action
                for action in game.get_legal_actions()
                if isinstance(action, PostInteraction) and action.shape == PieceShape.TRADER
            )
            game.apply_structured_action(place)
            self.assertIs(game.turn_phase, TurnPhase.ACTIONS)
            saved = save_practice_position(game, stage="mid", root=root)
            before = saved.read_bytes()
            with self.assertRaisesRegex(ValueError, "Cannot change Britannia rules midway"):
                mixed.build_mixed_batch_plan(
                    (saved,) * mixed.SAVED_PAIRS,
                    seed=124,
                    evaluation_suite=root / "held-out",
                    practice_root=root,
                )
            self.assertEqual(saved.read_bytes(), before)

    def test_clean_legacy_start_converts_without_changing_saved_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            game = create_headless_game(
                3, 4, seed=124, explicit_bonus_end_turn=False, britannia_rules_version=0
            )
            saved = save_practice_position(game, stage="fresh", root=root)
            before = saved.read_bytes()
            raw_game, _ = mixed.load_practice_position(saved, root=root)
            original_key = mixed.message_neutral_position_key(raw_game)
            observed = []

            def groups(current, legal):
                self.assertTrue(current.explicit_bonus_end_turn)
                self.assertEqual(current.britannia_rules_version, 1)
                observed.append(current)
                return ((legal[0],), (legal[1],))

            with (
                patch.object(mixed, "unmasked_action_groups", side_effect=groups),
                self.assertRaisesRegex(ValueError, "same board"),
            ):
                mixed.build_mixed_batch_plan(
                    (saved,) * mixed.SAVED_PAIRS,
                    seed=124,
                    evaluation_suite=root / "held-out",
                    practice_root=root,
                )
            self.assertEqual(len(observed), 2)
            self.assertEqual(saved.read_bytes(), before)
            raw_game, _ = mixed.load_practice_position(saved, root=root)
            self.assertEqual(mixed.message_neutral_position_key(raw_game), original_key)
