import re
import unittest

from notation.game_archive import (
    CompletedGame,
    PlayerActionCounts,
    _completed_facts,
    _observe_upgrade_steps,
)
from notation.htn import parse
from notation.replay import replay
from tests.htn_fixtures import base_seed_129_develop_htn


class PlayerActionCountsTests(unittest.TestCase):
    def test_completed_replay_counts_actions_in_htn_seat_order(self):
        text = base_seed_129_develop_htn()
        self.assertIn(" B DVs[B]", text)
        self.assertIn(" B DVs[L]", text)
        expected = (
            PlayerActionCounts(
                income=7,
                moves=3,
                placements=14,
                route_claims=3,
                upgrades=0,
                paid_actions=31,
                turns_taken=16,
            ),
            PlayerActionCounts(
                income=6,
                moves=0,
                placements=6,
                route_claims=6,
                upgrades=2,
                paid_actions=30,
                turns_taken=15,
            ),
            PlayerActionCounts(
                income=7,
                moves=0,
                placements=13,
                route_claims=4,
                upgrades=0,
                paid_actions=30,
                turns_taken=15,
            ),
        )

        def rotate_seat(match):
            return f"{match[1]}{(int(match[2]) + 1) % 3 + 1}:"

        rotated = re.sub(
            r"(?m)(^\d+\. |\()([1-3]):",
            rotate_seat,
            text.replace('[StartSeat "1"]', '[StartSeat "3"]'),
        )
        for start, source, rows in (
            (1, text, expected),
            (3, rotated, expected[1:] + expected[:1]),
        ):
            with self.subTest(start_seat=start):
                record = parse(source)
                previous, first, upgrades = {}, {}, []

                def observe(game, item):
                    _observe_upgrade_steps(game, item, 0, start, previous, first, upgrades)

                result = replay(record, after_item=observe)
                self.assertTrue(result.game.game_end)
                self.assertEqual(
                    _completed_facts(record, result, upgrade_steps=upgrades).player_action_counts,
                    rows,
                )

    def test_unavailable_upgrades_stay_separate_from_verified_zero(self):
        item = CompletedGame(1, 3, False, ())
        self.assertEqual(item.player_action_counts, (PlayerActionCounts(),) * 3)

        record = parse(base_seed_129_develop_htn())
        result = replay(record)
        facts = _completed_facts(record, result)
        self.assertEqual(tuple(row.upgrades for row in facts.player_action_counts), (None,) * 3)
        self.assertEqual(tuple(row.route_claims for row in facts.player_action_counts), (3, 6, 4))
        self.assertEqual(tuple(row.moves for row in facts.player_action_counts), (3, 0, 0))
