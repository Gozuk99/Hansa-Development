"""Select only active positions matching the player's requested settings."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from game.game_config import GameConfiguration, human_players
from game.game_info import Game
from training.practice_positions import retire_practice_position, save_practice_position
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
