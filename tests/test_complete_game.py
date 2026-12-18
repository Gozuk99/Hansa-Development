import contextlib
import io
import json
import unittest

from game.action_schema import action_schema_metadata
from game.game_runner import ReplayRecord, run_game
from map_data.map_attributes import Map


class CompleteGameTests(unittest.TestCase):
    def test_known_seed_finishes_and_is_deterministic(self):
        with contextlib.redirect_stdout(io.StringIO()):
            first = run_game(map_num=2, num_players=3, seed=124)
            second = run_game(map_num=2, num_players=3, seed=124)
        self.assertEqual(first.terminal_reason, "game_end")
        self.assertEqual(first.action_trace, second.action_trace)
        self.assertEqual(first.final_scores, second.final_scores)

    def test_replay_preserves_optional_setup(self):
        supply = [
            marker
            for marker, count in Map.STANDARD_BONUS_MARKER_SUPPLY.items()
            for _ in range(count)
        ]
        supply[-1] = "BlockTradeRoute"
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_game(
                map_num=1,
                num_players=3,
                seed=124,
                use_mission_cards=True,
                use_emperors_favour=True,
                bonus_marker_supply=iter(supply),
            )
            record = ReplayRecord.from_dict(
                json.loads(json.dumps(result.replay_record().to_dict()))
            )
            self.assertTrue(record.use_mission_cards)
            self.assertTrue(record.use_emperors_favour)
            self.assertEqual(record.bonus_marker_supply, tuple(supply))
            game = record.replay()
        self.assertTrue(game.game_end)
        self.assertTrue(game.use_mission_cards)
        self.assertTrue(game.use_emperors_favour)
        self.assertEqual(tuple(player.final_score for player in game.players), result.final_scores)

    def test_replay_reads_legacy_record_with_default_setup(self):
        data = {
            **action_schema_metadata(),
            "map_num": 2,
            "num_players": 3,
            "seed": 124,
            "action_trace": [],
        }
        self.assertEqual(ReplayRecord.from_dict(data), ReplayRecord(2, 3, 124, ()))

    def test_complete_smoke_games_cover_each_map_and_player_count(self):
        cases = (
            (1, 3, 124),
            (2, 4, 125),
            (3, 5, 125),
        )
        for map_num, num_players, seed in cases:
            with self.subTest(map_num=map_num, num_players=num_players, seed=seed):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = run_game(map_num, num_players, seed)
                self.assertEqual(result.terminal_reason, "game_end")


if __name__ == "__main__":
    unittest.main()
