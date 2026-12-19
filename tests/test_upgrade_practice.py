import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_config import GameConfiguration, human_players
from game.game_runner import legal_action_indices
from game.structured_actions import RouteInteraction
from tools.generate_training_states import main
from training.practice_positions import practice_position_metadata
from training.practice_selection import select_practice_positions
from training.upgrade_practice import available_upgrade_claims


class UpgradePracticeTests(unittest.TestCase):
    def test_fresh_board_has_no_upgrade_claim(self):
        game = GameConfiguration(
            map_num=2, player_count=3, player_controls=human_players(3), seed=1
        ).create_game()
        self.assertEqual(list(available_upgrade_claims(game, legal_action_indices(game))), [])

    def test_cli_saves_verified_upgrade_claims_in_separate_pool(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            main(
                [
                    "--upgrade-claim-practice",
                    "--map",
                    "3",
                    "--players",
                    "4",
                    "--count",
                    "2",
                    "--output",
                    directory,
                ]
            )
            root = Path(directory) / "training"
            self.assertEqual(select_practice_positions(pool="all", root=root), [])
            self.assertFalse((Path(directory) / "evaluation").exists())
            positions = select_practice_positions(pool="upgrade_claims", root=root)
            self.assertEqual(len(positions), 2)
            self.assertEqual(len({game.current_player_index for _, game in positions}), 2)
            for path, game in positions:
                claim = practice_position_metadata(path, root=root)["discovery"]
                player = game.current_player
                self.assertEqual(game.current_player_index + 1, claim["seat"])
                legal = legal_action_indices(game)
                action = DEFAULT_ACTION_CODEC.decode(claim["action_index"])
                route = game.selected_map.routes[action.route_slot]
                self.assertTrue(all(post.owner is player for post in route.posts))
                self.assertIn(claim["action_index"], legal)
                points = DEFAULT_ACTION_CODEC.encode(RouteInteraction(action.route_slot, 0))
                self.assertIn(points, legal)
                upgrade = claim["upgrade"].lower()
                self.assertEqual(getattr(player, upgrade), claim["before"])

                points_game = deepcopy(game)
                points_game.apply_ai_action(points)
                self.assertEqual(
                    getattr(points_game.players[claim["seat"] - 1], upgrade), claim["before"]
                )

                game.apply_ai_action(claim["action_index"])
                self.assertEqual(getattr(player, upgrade), claim["after"])
                self.assertNotEqual(claim["before"], claim["after"])

    def test_upgrade_practice_cannot_write_evaluation(self):
        with self.assertRaisesRegex(SystemExit, "cannot be combined"):
            main(["--upgrade-claim-practice", "--eval"])
