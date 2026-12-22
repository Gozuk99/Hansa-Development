from pathlib import Path
from types import SimpleNamespace
import unittest

from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from notation.export_base import export_base_game
from notation.game_archive import (
    CompletedGame,
    _BoardObservations,
    _completed_facts,
    read_game_archive,
)
from notation.htn import parse
from notation.replay import replay
from tests.htn_fixtures import rules_of
from tests.test_htn_ordinary_markers import _play
from tests.test_htn_permanent_markers import play_fixture


class PlayerBoardFactsTests(unittest.TestCase):
    def completed(self, trace):
        record = parse(export_base_game(trace))
        observations = _BoardObservations()
        result = replay(
            record,
            **rules_of(trace),
            after_item=observations.after_item,
            on_route_move=observations.route_move,
        )
        self.assertTrue(result.game.game_end)
        return _completed_facts(record, result, board_observations=observations)

    def test_indexed_replay_records_ordinary_relocations_and_ability_counts(self):
        folder = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games/map2/3p"
        (game,) = read_game_archive(folder).games
        self.assertEqual(game.recorded_controller, "mixed")
        self.assertEqual(game.pieces_relocated_by_seat, (3, 0, 0))
        self.assertEqual(game.bonus_pieces_relocated_by_seat, (0, 0, 0))
        self.assertEqual(game.upgrades_by_ability, ((0, 1, 1, 0, 0), (0,) * 5, (0,) * 5))
        self.assertEqual(tuple(row.upgrades for row in game.player_action_counts), (2, 0, 0))
        self.assertEqual(game.end_trigger_seat, 1)

    def test_city_control_changes_do_not_create_offices(self):
        game = self.completed(
            _play(131, {BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"]}, avoid_unused_moves=True)
        )
        self.assertEqual(game.offices_established_by_seat, (3, 2, 2))
        self.assertEqual(game.city_controls_acquired_by_seat, (3, 2, 3))
        self.assertEqual(game.final_offices_by_seat, (3, 2, 2))
        self.assertEqual(game.final_controlled_cities_by_seat, (3, 1, 2))

    def test_permanent_move_is_not_an_ordinary_move(self):
        trace, _, _ = play_fixture("MoveAny2", 125, move_count=2)
        game = self.completed(trace)
        self.assertEqual(game.pieces_relocated_by_seat, (0, 0, 0))
        self.assertEqual(game.bonus_pieces_relocated_by_seat, (2, 0, 0))

    def test_missing_observation_and_nonclaim_end_do_not_invent_a_trigger(self):
        game = CompletedGame(1, 3, False, ())
        self.assertIsNone(game.upgrades_by_ability)
        self.assertIsNone(game.pieces_relocated_by_seat)
        self.assertIsNone(game.final_offices_by_seat)
        self.assertIsNone(game.end_trigger_seat)

        observations = _BoardObservations()
        self.assertEqual(observations.completed(None), {})
        board = SimpleNamespace(game_end=False, game_end_pending_immediate_resolution=True)
        observations.after_item(board, SimpleNamespace(text="C GOS-HIL", seat=2))
        board.game_end, board.game_end_pending_immediate_resolution = True, False
        observations.after_item(board, SimpleNamespace(text="(1: ITt)", seat=1))
        self.assertEqual(observations._end_trigger_seat, 2)

        observations = _BoardObservations()
        observations.after_item(board, SimpleNamespace(text="(1: ITt)", seat=1))
        observations.after_item(board, SimpleNamespace(text="C GOS-HIL", seat=2))
        self.assertIsNone(observations._end_trigger_seat)
