import unittest

from game.action_schema import ADDITIONAL_TRADING_POST_SLOT, BONUS_MARKER_SLOT_BY_TYPE
from notation.game_archive import (
    CompletedGame,
    PlayerMarkerCounts,
    _completed_facts,
    _observe_marker_acquisitions,
)
from notation.export_base import export_base_game
from notation.htn import parse
from notation.replay import replay
from tests.htn_fixtures import favour_htn
from tests.test_htn_ordinary_markers import _play


def completed(text):
    record = parse(text)
    start = int(record.headers.get("StartSeat", "1"))
    seen, acquired = set(), []
    result = replay(
        record,
        after_item=lambda game, item: _observe_marker_acquisitions(
            game, item, start, seen, acquired
        ),
    )
    assert result.game.game_end
    return _completed_facts(record, result, marker_acquisitions=acquired)


class PlayerMarkerCountsTests(unittest.TestCase):
    def test_actual_marker_activations_include_additional_trading_post(self):
        record = _play(
            146,
            {
                BONUS_MARKER_SLOT_BY_TYPE["Move3"],
                BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"],
                ADDITIONAL_TRADING_POST_SLOT,
            },
        )
        game = completed(export_base_game(record))
        self.assertEqual(
            game.player_marker_counts,
            (
                PlayerMarkerCounts(4, 2, 2, 0, ()),
                PlayerMarkerCounts(5, 2, 3, 0, ()),
                PlayerMarkerCounts(4, 0, 4, 0, ()),
            ),
        )

    def test_favour_payments_are_not_marker_activations(self):
        game = completed(favour_htn(185, True))
        self.assertEqual(game.purchased_tiles, ((3, "IT"),))
        self.assertEqual(
            game.player_marker_counts,
            (
                PlayerMarkerCounts(1, 0, 1, 0, ()),
                PlayerMarkerCounts(1, 0, 1, 0, ()),
                PlayerMarkerCounts(2, 0, 0, 2, ("IT",)),
            ),
        )
        no_purchase = completed(favour_htn(193, False))
        self.assertEqual(
            no_purchase.player_marker_counts, (PlayerMarkerCounts(0, 0, 0, 0, ()),) * 3
        )

    def test_missing_facts_and_ordered_purchases(self):
        game = CompletedGame(1, 3, False, ())
        self.assertEqual(
            game.player_marker_counts, (PlayerMarkerCounts(None, None, None, None, None),) * 3
        )
        purchases = ((3, "IT"), (1, "DA"), (3, "CS"))
        game = CompletedGame(1, 3, True, (), purchased_tiles=purchases)
        self.assertEqual(
            game.player_marker_counts,
            (
                PlayerMarkerCounts(None, None, None, 2, ("DA",)),
                PlayerMarkerCounts(None, None, None, 0, ()),
                PlayerMarkerCounts(None, None, None, 4, ("IT", "CS")),
            ),
        )
        self.assertEqual(game.purchased_tiles, purchases)
