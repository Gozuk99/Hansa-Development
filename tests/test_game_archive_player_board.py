from functools import cache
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
from tests.htn_fixtures import base_seed_124_htn, favour_htn, rules_of
from tests.test_htn_ordinary_markers import _play
from tests.test_htn_permanent_markers import play_fixture


@cache
def _britannia_move_any_two_htn():
    trace, _, _ = play_fixture("MoveAny2", 125, move_count=2)
    return export_base_game(trace), tuple(rules_of(trace).items())


class PlayerBoardFactsTests(unittest.TestCase):
    def completed(self, text, rules):
        record = parse(text)
        observations = _BoardObservations()
        result = replay(
            record,
            **rules,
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
        self.assertEqual(game.final_ability_steps_by_seat, ((0, 1, 1, 0, 0), (0,) * 5, (0,) * 5))
        self.assertEqual(tuple(row.upgrades for row in game.player_action_counts), (2, 0, 0))
        self.assertEqual(game.end_trigger_seat, 1)

    def test_city_control_changes_do_not_create_offices(self):
        trace = _play(131, {BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"]}, avoid_unused_moves=True)
        game = self.completed(export_base_game(trace), rules_of(trace))
        self.assertEqual(game.offices_established_by_seat, (3, 2, 2))
        self.assertEqual(game.city_controls_acquired_by_seat, (3, 2, 3))
        self.assertEqual(game.final_offices_by_seat, (3, 2, 2))
        self.assertEqual(game.final_controlled_cities_by_seat, (3, 1, 2))

    def test_permanent_move_is_not_an_ordinary_move(self):
        text, rules = _britannia_move_any_two_htn()
        game = self.completed(text, dict(rules))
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

    def test_final_scores_preserve_recorded_rules_and_separate_network_size(self):
        britannia, britannia_rules = _britannia_move_any_two_htn()
        cases = (
            (base_seed_124_htn(), {}, (22, 9, 3), (2, 1, 0), (1, 1, 1), (0, 0, 0)),
            (favour_htn(185, True), {}, (28, 12, 38), (2, 1, 3), (1, 1, 1), (0, 0, 0)),
            (britannia, dict(britannia_rules), (48, 33, 37), (3, 2, 3), (2, 2, 2), (7, 0, 4)),
            (britannia, {}, (46, 33, 38), (3, 2, 3), (2, 2, 2), (5, 0, 5)),
        )
        for text, rules, totals, networks, keys, region_points in cases:
            with self.subTest(totals=totals):
                record = parse(text)
                observations = _BoardObservations()
                result = replay(record, after_item=observations.after_item, **rules)
                self.assertTrue(result.game.game_end)
                game = _completed_facts(record, result, board_observations=observations)
                self.assertEqual(game.final_scores, totals)
                self.assertEqual(game.final_keys_by_seat, keys)
                self.assertEqual(game.largest_network_sizes_by_seat, networks)
                breakdowns = tuple(dict(row) for row in game.final_score_breakdowns_by_seat)
                self.assertEqual(tuple(sum(row.values()) for row in breakdowns), totals)
                self.assertEqual(
                    tuple(row["Britannia Region Points"] for row in breakdowns), region_points
                )
                self.assertTrue(all("Mission City Points" not in row for row in breakdowns))
                self.assertEqual(
                    tuple(
                        sum(count for _, count in row) for row in game.final_office_cities_by_seat
                    ),
                    game.final_offices_by_seat,
                )
                self.assertEqual(
                    tuple(map(len, game.final_controlled_city_codes_by_seat)),
                    game.final_controlled_cities_by_seat,
                )
                if game.tiles:
                    self.assertIn(("MIN", 1), game.final_office_cities_by_seat[2])
                    self.assertNotIn("MIN", game.final_controlled_city_codes_by_seat[2])

    def test_absent_or_inconsistent_score_components_are_not_zero(self):
        self.assertIsNone(CompletedGame(1, 3, False, ()).final_score_breakdowns_by_seat)
        record = parse(base_seed_124_htn())
        observations = _BoardObservations()
        result = replay(record, after_item=observations.after_item)
        player = result.game.players[0]
        original = player.final_score_breakdown.copy()
        for malformed in ({}, original | {"Initial Points": original["Initial Points"] + 1}):
            player.final_score_breakdown = malformed
            facts = observations.completed(result)
            self.assertIsNone(facts["final_score_breakdowns_by_seat"])
            self.assertIsNone(facts["largest_network_sizes_by_seat"])
            self.assertEqual(facts["final_offices_by_seat"], (3, 1, 0))

        # A nondivisible network component preserves the recorded score but not its inferred size.
        player.final_score_breakdown = original | {"Largest Network Points": 3}
        player.final_score += 1
        player.keys = 2
        facts = observations.completed(result)
        self.assertIsNotNone(facts["final_score_breakdowns_by_seat"])
        self.assertEqual(facts["largest_network_sizes_by_seat"], (None, 1, 0))
