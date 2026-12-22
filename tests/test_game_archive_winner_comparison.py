from pathlib import Path
import unittest
from unittest.mock import Mock

from notation.game_archive import (
    CompletedGame,
    GameArchive,
    GameFilter,
    OutcomeComparison,
    OutcomeMean,
    read_game_archive,
)


class WinnerComparisonTests(unittest.TestCase):
    def test_verified_replay_counts_both_official_winners(self):
        folder = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games/map2/3p"
        archive = read_game_archive(folder)

        def rows(game):
            return (
                (actions.income, score)
                for actions, score in zip(game.player_action_counts, game.final_scores, strict=True)
            )

        comparison = archive.compare_player_outcomes(
            GameFilter(map_num=2, player_count=3, recorded_controller="mixed"), rows, metric_count=2
        )
        self.assertEqual(
            comparison,
            OutcomeComparison(
                1,
                0,
                2,
                1,
                ((OutcomeMean(3.5, 2), OutcomeMean(4, 1)), (OutcomeMean(12, 2), OutcomeMean(3, 1))),
            ),
        )

    def test_per_metric_missing_facts_unknown_winners_and_filters(self):
        tied = CompletedGame(1, 3, False, (), winner_seats=(1, 2), human_seats=(1, 2, 3))
        win = CompletedGame(1, 3, False, (), winner_seats=(3,), human_seats=(1, 2, 3))
        unknown = CompletedGame(1, 3, False, (), human_seats=(1, 2, 3))
        mixed = CompletedGame(1, 3, False, (), winner_seats=(3,), human_seats=(1,))
        other_map = CompletedGame(2, 3, False, (), winner_seats=(1,), human_seats=(1, 2, 3))
        archive = GameArchive((tied, win, unknown, mixed, other_map), 0, 0, 0)
        rows = Mock(side_effect=[((0, None), (6, 4), (3, None)), ((6, None), (None, 0), (None, 2))])
        comparison = archive.compare_player_outcomes(
            GameFilter(map_num=1, recorded_controller="human-only"), rows, metric_count=2
        )
        self.assertEqual(
            comparison,
            OutcomeComparison(
                3,
                1,
                3,
                3,
                ((OutcomeMean(3, 2), OutcomeMean(4.5, 2)), (OutcomeMean(3, 2), OutcomeMean(0, 1))),
            ),
        )
        self.assertEqual([call.args[0] for call in rows.call_args_list], [tied, win])

    def test_no_other_players_or_matching_games_has_no_mean(self):
        tied = CompletedGame(1, 3, False, (), winner_seats=(1, 2, 3))
        archive = GameArchive((tied,), 0, 0, 0)

        def measure(_):
            return (0,), (0,), (0,)

        self.assertEqual(
            archive.compare_player_outcomes(GameFilter(), measure, metric_count=1),
            OutcomeComparison(1, 0, 3, 0, ((OutcomeMean(0, 3), OutcomeMean(None, 0)),)),
        )
        self.assertEqual(
            archive.compare_player_outcomes(GameFilter(map_num=2), measure, metric_count=1),
            OutcomeComparison(0, 0, 0, 0, ((OutcomeMean(None, 0), OutcomeMean(None, 0)),)),
        )
