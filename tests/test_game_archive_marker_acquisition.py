import re
import unittest
from pathlib import Path
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_runner import run_game, select_progress_action
from game.structured_actions import BonusMarkerInteraction
from notation.export_base import export_base_game
from notation.game_archive import (
    CompletedGame,
    GameArchive,
    GameFilter,
    _completed_facts,
    _observe_marker_acquisitions,
    read_game_archive,
)
from notation.htn import parse
from notation.replay import replay
from tests.test_htn_permanent_markers import play_fixture


def marker_facts(text):
    record = parse(text)
    events = []
    seen = set()
    start_seat = int(record.headers.get("StartSeat", "1"))
    result = replay(
        record,
        after_item=lambda game, item: _observe_marker_acquisitions(
            game, item, start_seat, seen, events
        ),
    )
    assert result.game.game_end
    assert seen == {
        marker
        for player in result.game.players
        for marker in (*player.bonus_markers, *player.used_bonus_markers)
    }
    return record, _completed_facts(record, result, marker_acquisitions=events), result


class MarkerAcquisitionTests(unittest.TestCase):
    def test_acquired_type_is_not_the_replacement_draw_and_last_marker_counts(self):
        text = export_base_game(run_game(1, 3, 124).replay_record())
        record, facts, result = marker_facts(text)
        self.assertEqual(len(facts.marker_acquisitions), 13)
        self.assertEqual(facts.marker_acquisitions[0], (1, 4, "GOS-HIL", "Move3"))
        self.assertIn("C GOS-HIL >GOS =EX", text)
        self.assertEqual(facts.marker_acquisitions[-1], (2, 47, "BRE-HAN", "UpgradeAbility"))
        self.assertEqual(record.turns[-1].items[-1].text, "C BRE-HAN >HAN")
        self.assertFalse(result.game.selected_map.bonus_marker_pool)

        rotated = text.replace('[StartSeat "1"]', '[StartSeat "3"]')

        def rotate_seat(match):
            seat = (int(match[2]) + 1) % 3 + 1
            return f"{match[1]}{seat}:"

        _, other, _ = marker_facts(re.sub(r"(?m)(^\d+\. |\()([1-3]):", rotate_seat, rotated))
        self.assertEqual(
            other.marker_acquisitions,
            tuple(
                ((seat + 1) % 3 + 1, turn, route, marker)
                for seat, turn, route, marker in facts.marker_acquisitions
            ),
        )

    def test_spending_markers_does_not_count_the_same_marker_twice(self):
        develop = DEFAULT_ACTION_CODEC.encode(
            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["UpgradeAbility"]),
        )

        def choose(game, legal, rng):
            return develop if develop in legal else select_progress_action(game, legal, rng)

        with patch("game.game_runner.select_progress_action", side_effect=choose):
            text = export_base_game(run_game(1, 3, 129).replay_record())
        _, facts, result = marker_facts(text)
        self.assertIn("B DVs[B]", text)
        self.assertIn("B DVs[L]", text)
        self.assertEqual(len(result.game.players[1].used_bonus_markers), 2)
        self.assertEqual(len(facts.marker_acquisitions), 13)
        self.assertEqual(sum(seat == 2 for seat, *_ in facts.marker_acquisitions), 6)

    def test_permanent_green_city_effect_is_not_an_acquired_marker(self):
        record, _, _ = play_fixture("ClaimGreenCity", seed=124)
        parsed, facts, _ = marker_facts(export_base_game(record))
        permanent_claims = [
            (item.seat, item.turn, item.text.split()[1])
            for turn in parsed.turns
            for item in turn.items
            if item.text.startswith("C ") and " +GC[" in item.text
        ]
        self.assertTrue(permanent_claims)
        self.assertTrue(
            all(event[:3] not in permanent_claims for event in facts.marker_acquisitions)
        )

    def test_one_verified_replay_counts_each_official_winner_and_filters(self):
        folder = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games/map2/3p"
        with patch("notation.game_archive.replay", wraps=replay) as scan:
            archive = read_game_archive(folder)
        scan.assert_called_once()
        game = archive.games[0]
        self.assertEqual(game.winner_seats, (2, 3))
        self.assertEqual(game.marker_acquisitions[0], (2, 5, "BRA-TAN", "SwapOffice"))
        stats = archive.marker_acquisition_counts(GameFilter(map_num=2, player_count=3))
        self.assertEqual((stats.matching_games, stats.unknown_games), (1, 0))
        self.assertEqual((stats.total_events, stats.winner_events), (13, 10))
        self.assertIn((2, "BRA-STT", "PlaceAdjacent", 1, 0), stats.counts)
        self.assertIn((2, "BRA-STT", "4Actions", 1, 1), stats.counts)
        self.assertEqual(archive.marker_acquisition_counts(GameFilter(map_num=1)).total_events, 0)

    def test_unknown_and_verified_empty_do_not_inflate_counts(self):
        archive = GameArchive(
            (
                CompletedGame(2, 3, False, (), marker_acquisitions=()),
                CompletedGame(2, 3, False, ()),
            ),
            0,
            0,
            0,
        )
        stats = archive.marker_acquisition_counts(GameFilter())
        self.assertEqual((stats.matching_games, stats.unknown_games), (2, 1))
        self.assertEqual((stats.total_events, stats.winner_events, stats.counts), (0, 0, ()))


if __name__ == "__main__":
    unittest.main()
