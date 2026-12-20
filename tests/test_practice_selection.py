"""Select only active positions matching the player's requested settings."""

from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from game.game_config import GameConfiguration, human_players
from game.game_info import Game
from training.practice_positions import (
    RetiredPracticePositionError,
    load_practice_position,
    retire_practice_position,
    save_close_call_practice,
    save_practice_position,
    save_upgrade_practice_position,
    trusted_close_call_input,
)
from training.practice_selection import select_practice_paths


class PracticeSelectionTests(unittest.TestCase):
    def test_map_seat_stage_and_settings_select_one_active_save(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = GameConfiguration(
                map_num=2,
                player_count=4,
                player_controls=human_players(4),
                use_emperors_favour=True,
                seed=18,
            )
            late = save_practice_position(config.create_game(), stage="late", root=root)
            early = save_practice_position(config.create_game(), stage="early", root=root)
            save_practice_position(Game(2, 4, seed=23), stage="late", root=root)
            save_practice_position(Game(1, 3, seed=18), stage="late", root=root)
            retired = retire_practice_position(early, root=root)
            self.assertTrue(retired.is_file())
            self.assertFalse(early.exists())
            self.assertEqual(
                select_practice_paths(
                    pool="all",
                    map_num=2,
                    players=4,
                    stage="late",
                    settings={"tiles": True, "promo_markers": False, "mission_cards": False},
                    root=root,
                ),
                [late],
            )
            self.assertEqual(select_practice_paths(pool="all", stage="early", root=root), [])
            self.assertEqual(select_practice_paths(pool="close_calls", root=root), [])

    def test_retired_close_call_alias_is_ineligible_but_manual_and_other_boards_remain(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            game = GameConfiguration(seed=5824).create_game()
            manual = save_practice_position(game, stage="late", root=root)
            manual_before = manual.read_bytes()

            def capture(path, stage):
                loaded, document = trusted_close_call_input(path, root=root)
                return save_close_call_practice(
                    loaded, document, stage=stage, discovery={}, root=root
                )[0]

            late = capture(manual, "late")
            end = capture(manual, "end")
            self.assertNotEqual(late, end)
            self.assertEqual(
                load_practice_position(late, root=root)[1]["payload_sha256"],
                load_practice_position(end, root=root)[1]["payload_sha256"],
            )
            for selection_seed in (None, 17):
                paths = select_practice_paths(
                    pool="close_calls", root=root, selection_seed=selection_seed
                )
                self.assertEqual(len(paths), 1)
            end_before = end.read_bytes()
            retired = retire_practice_position(late, root=root)
            retired_before = retired.read_bytes()

            # Direct diagnostic access to the retired file remains possible.
            load_practice_position(retired, root=root / "retired")
            with self.assertRaises(RetiredPracticePositionError):
                load_practice_position(end, root=root)
            for selection_seed in (None, 17):
                self.assertEqual(
                    select_practice_paths(
                        pool="close_calls", root=root, selection_seed=selection_seed
                    ),
                    [],
                )
                self.assertEqual(
                    select_practice_paths(pool="all", root=root, selection_seed=selection_seed),
                    [manual],
                )
            self.assertEqual(end.read_bytes(), end_before)
            self.assertEqual(retired.read_bytes(), retired_before)
            self.assertEqual(manual.read_bytes(), manual_before)

            other_manual = save_practice_position(
                GameConfiguration(seed=5825).create_game(), stage="end", root=root
            )
            other = capture(other_manual, "end")
            for selection_seed in (None, 17):
                self.assertEqual(
                    select_practice_paths(
                        pool="close_calls", root=root, selection_seed=selection_seed
                    ),
                    [other],
                )
            specialist = save_upgrade_practice_position(game, claim={}, root=root)
            with patch("training.practice_positions._require_not_retired") as check:
                load_practice_position(manual, root=root)
                load_practice_position(specialist, root=root)
                check.assert_not_called()

            retired.write_text("invalid snapshot", encoding="utf-8")
            for selection_seed in (None, 17):
                with self.assertRaises(ValueError) as failure:
                    select_practice_paths(
                        pool="close_calls", root=root, selection_seed=selection_seed
                    )
                self.assertNotIsInstance(failure.exception, RetiredPracticePositionError)
            with self.assertRaises(ValueError) as failure:
                retire_practice_position(end, root=root)
            self.assertNotIsInstance(failure.exception, RetiredPracticePositionError)
            self.assertEqual(end.read_bytes(), end_before)

            # Explicit cleanup remains available once the original tombstone is valid.
            retired.write_bytes(retired_before)
            retired_alias = retire_practice_position(end, root=root)
            self.assertEqual(retired_alias, root / "retired" / end.relative_to(root))
            self.assertFalse(end.exists())
            self.assertEqual(retired_alias.read_bytes(), end_before)
            self.assertEqual(retired.read_bytes(), retired_before)
            self.assertEqual(manual.read_bytes(), manual_before)
            load_practice_position(retired_alias, root=root / "retired")
            for selection_seed in (None, 17):
                self.assertEqual(
                    select_practice_paths(
                        pool="close_calls", root=root, selection_seed=selection_seed
                    ),
                    [other],
                )

    def test_unique_pool_limit_preserves_both_rngs_and_source_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = GameConfiguration(seed=5823)
            controller = Random(5823).getstate()
            graphical = save_practice_position(
                config.create_game(), stage="early", root=root, controller_rng_state=controller
            )
            headless = config.create_game()
            headless.set_interactive_errors(False)
            quiet = save_practice_position(
                headless, stage="early", root=root, controller_rng_state=controller
            )
            self.assertNotEqual(graphical, quiet)
            game, document = trusted_close_call_input(quiet, root=root)
            automatic, _ = save_close_call_practice(
                game, document, stage="early", discovery={"test": True}, root=root
            )
            changed_controller = save_practice_position(
                headless, stage="early", root=root, controller_rng_state=Random(11).getstate()
            )
            headless.rng.random()
            changed_game = save_practice_position(
                headless, stage="early", root=root, controller_rng_state=controller
            )
            before = {path: path.read_bytes() for path in root.rglob("*.hansa")}
            selected = select_practice_paths(pool="all", stage="early", limit=3, root=root)
            self.assertEqual(len(selected), 3)
            self.assertTrue({changed_controller, changed_game} <= set(selected))
            self.assertEqual(len({graphical, quiet} & set(selected)), 1)
            self.assertEqual(select_practice_paths(pool="close_calls", root=root), [automatic])
            balanced = select_practice_paths(pool="all", selection_seed=17, limit=3, root=root)
            self.assertEqual(len(balanced), 3)
            self.assertTrue({changed_controller, changed_game} <= set(balanced))
            self.assertEqual(len({graphical, quiet, automatic} & set(balanced)), 1)
            self.assertEqual(before, {path: path.read_bytes() for path in root.rglob("*.hansa")})

    def test_seeded_unfiltered_pool_rotates_maps_players_and_saved_stages(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for map_num, players in ((1, 3), (2, 4), (3, 5)):
                for offset, stage in enumerate(("early", "end")):
                    for extra in range(2):
                        game = Game(
                            map_num, players, seed=100 * map_num + 10 * offset + extra
                        )
                        save_practice_position(game, stage=stage, root=root)
            # More available Map 1 saves must not crowd out the other boards.
            for seed in range(201, 205):
                save_practice_position(Game(1, 3, seed=seed), stage="early", root=root)
            kwargs = dict(pool="manual", limit=6, root=root)
            chosen = select_practice_paths(**kwargs, selection_seed=17)
            self.assertEqual(len(chosen), 6)
            self.assertEqual(len({path.parent for path in chosen[:3]}), 3)
            self.assertEqual(
                len({(path.parent, path.name.split("-")[0]) for path in chosen}), 6
            )
            self.assertEqual(select_practice_paths(**kwargs, selection_seed=17), chosen)
            self.assertNotEqual(select_practice_paths(**kwargs, selection_seed=18), chosen)
            explicit = select_practice_paths(pool="manual", map_num=1, limit=6, root=root)
            self.assertTrue(all(path.parent.parent.name == "map1" for path in explicit))

    def test_unknown_promo_is_not_standard(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save_practice_position(Game(1, 3, seed=99), stage="fresh", root=root)
            self.assertEqual(
                select_practice_paths(pool="all", settings={"promo_markers": False}, root=root), []
            )
            self.assertEqual(len(select_practice_paths(pool="all", root=root)), 1)

    def test_invalid_filters_and_limit_are_rejected_without_scanning(self):
        with self.assertRaisesRegex(ValueError, "true or false"):
            select_practice_paths(pool="manual", settings={"tiles": 1})
        with self.assertRaisesRegex(ValueError, "positive"):
            select_practice_paths(pool="manual", limit=0)
        with self.assertRaisesRegex(ValueError, "unfiltered pool"):
            select_practice_paths(pool="manual", map_num=1, selection_seed=17)
