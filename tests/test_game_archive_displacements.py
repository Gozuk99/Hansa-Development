import unittest
from collections import Counter
from unittest.mock import Mock, patch

import pygame

from drawing import game_analysis
from notation.game_archive import CompletedGame, GameArchive, GameFilter, _completed_facts
from notation.htn import parse
from notation.replay import replay
from tests.htn_fixtures import base_seed_124_htn


class DisplacementCountsTests(unittest.TestCase):
    def test_rotated_displacement_ignores_response_placements(self):
        for players in (3, 4, 5):
            with self.subTest(players=players):
                start = players
                received = Counter()
                record = parse(
                    f'[Spec "0.1.0-draft"]\n[Board "HT-BASE-{3 if players == 3 else 45}"]\n'
                    f'[BoardVersion "1"]\n[Players "{players}"]\n[Modules "-"]\n'
                    f'[StartSeat "{start}"]\n[Markers "BRE-OSN=EXg LUN-PER=APg GOS-HIL=M3g"]\n\n'
                    f"1. {start}: Pt GOS-HIL.3 Pt GOS-HIL.1\n"
                    "2. 1: Pt LUN-PER.3 Pt LUN-PER.1\n"
                    "3. 2: Pm LUN-PER.2 Dt LUN-PER.3 -t "
                    "(1: Rt HAM-LUN.2 At HAM-LUN.4)\n"
                )
                observer = Mock(side_effect=lambda seat: received.update((seat,)))
                replay(record, on_displacement=observer)
                observer.assert_called_once_with(1)
                self.assertEqual(received, Counter({1: 1}))

    def test_completed_game_counts_and_missing_observation(self):
        text = base_seed_124_htn()
        record = parse(text)
        received = Counter()
        result = replay(record, on_displacement=lambda seat: received.update((seat,)))
        self.assertTrue(result.game.game_end)
        game = _completed_facts(record, result, displacements_received=received)
        legacy = _completed_facts(record, result)
        self.assertGreater(sum(a for a, _ in game.displacement_counts), 0)
        self.assertEqual(sum(b for _, b in game.displacement_counts), received.total())
        self.assertEqual(sum(a for a, _ in game.displacement_counts), received.total())
        self.assertEqual(
            legacy.displacement_counts, tuple((a, None) for a, _ in game.displacement_counts)
        )

    def test_player_table_filters_and_marks_missing_received_counts(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        game = CompletedGame(
            1,
            3,
            False,
            ((1, "GOS-HIL", 2), (2, "LUN-PER", 1)),
            displacements_received_by_seat=(1, 0, 2),
        )
        unknown = CompletedGame(1, 3, False, ((2, "GOS-HIL", 1),))
        other_count = CompletedGame(1, 4, False, ((4, "GOS-HIL", 1),))
        cases = (
            ((game,), [("Player 1", "2", "1"), ("Player 2", "1", "0"), ("Player 3", "0", "2")]),
            (
                (game, unknown, other_count),
                [
                    ("Player 1", "1.0", "1.0"),
                    ("Player 2", "1.0", "0.0"),
                    ("Player 3", "0.0", "2.0"),
                ],
            ),
            (
                (unknown,),
                [
                    ("Player 1", "0", "Unavailable"),
                    ("Player 2", "1", "Unavailable"),
                    ("Player 3", "0", "Unavailable"),
                ],
            ),
            ((), []),
        )
        for games, expected in cases:
            with self.subTest(games=len(games)):
                with patch.object(
                    game_analysis, "_draw_analysis_table", wraps=game_analysis._draw_analysis_table
                ) as draw:
                    game_analysis.render_heat_board(
                        GameArchive(games, 0, 0, 0),
                        GameFilter(),
                        view_map=1,
                        view_seats=3,
                        metric="displacement_players",
                    )
                self.assertEqual(draw.call_args.args[-1], expected)
