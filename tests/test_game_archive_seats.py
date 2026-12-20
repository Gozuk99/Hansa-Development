from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from game.game_runner import run_game
from notation.export_base import export_base_game
from notation.game_archive import GameArchive, GameFilter, _completed_facts, read_game_archive
from notation.htn import parse
from notation.replay import replay


class ArchiveSeatFactsTests(unittest.TestCase):
    def test_rotated_game_keeps_turn_owner_separate_from_winner_and_responder(self):
        text = export_base_game(run_game(1, 3, 124).replay_record())
        text = text.replace('[StartSeat "1"]', '[StartSeat "3"]')

        def rotate_seat(match):
            seat = (int(match[2]) + 1) % 3 + 1
            return f"{match[1]}{seat}:"

        # Rotate both turn headers and the displaced players' response labels.
        record = parse(re.sub(r"(?m)(^\d+\. |\()([1-3]):", rotate_seat, text))
        result = replay(record)
        self.assertTrue(result.game.game_end)
        game = _completed_facts(record, result)

        self.assertEqual(game.winner_seats, (3,))
        self.assertEqual(game.ending_seat, 1)
        first, second, third = (player.final_score for player in result.game.players)
        self.assertNotEqual((first, second, third), (second, third, first))
        self.assertEqual(game.final_scores, (second, third, first))
        displacements = {(seat, route): count for seat, route, count in game.displacements_by_seat}
        claims = {(seat, route): count for seat, route, count in game.claims_by_seat}
        self.assertEqual([displacements.get((seat, "LUN-PER"), 0) for seat in (1, 2, 3)], [5, 7, 0])
        # The response placed pieces there but was not a displacement.
        self.assertNotIn("HAM-LUN", {route for _, route in displacements})
        self.assertEqual(claims[1, "BRE-HAN"], 1)  # The final claim was not the winner's.
        self.assertEqual(claims[3, "GOS-HIL"], 2)

        archive = GameArchive((game,), unfinished=0, excluded=0, duplicates=0)
        scope = GameFilter(map_num=1, player_count=3)
        self.assertEqual(archive.average_final_score(scope), (first + second + third) / 3)
        displaced = archive.route_activity(scope)
        claimed = archive.route_activity(scope, claims=True)
        self.assertEqual((displaced.matching_games, displaced.total_events), (1, 21))
        self.assertIn((1, "LUN-PER", 12), displaced.counts)
        self.assertEqual((claimed.matching_games, claimed.total_events), (1, 13))
        self.assertIn((1, "GOS-HIL", 2), claimed.counts)

    def test_winner_first_route_actions_include_each_official_shared_winner(self):
        root = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games/map2/3p"
        archive = read_game_archive(root)
        (game,) = archive.games
        self.assertEqual(game.winner_seats, (2, 3))
        self.assertEqual(game.winner_first_routes, ((2, "BRA-TAN", 1), (3, "ALL-BRN", 1)))
        heat = archive.winner_first_route_activity(GameFilter(map_num=2, player_count=3))
        self.assertEqual((heat.matching_games, heat.total_events), (1, 2))
        self.assertEqual(heat.rates, ((2, "ALL-BRN", 0.5), (2, "BRA-TAN", 0.5)))
        excluded = archive.winner_first_route_activity(GameFilter(tiles=True))
        self.assertEqual(
            (excluded.matching_games, excluded.total_events, excluded.rates), (0, 0, ())
        )

    def test_response_whitespace_deduplicates_without_merging_rotated_seats(self):
        original = export_base_game(run_game(1, 3, 124).replay_record())
        compact = re.sub(r"\(([1-5]): (.*?)\)", r"(\1:\2)", original)
        padded = re.sub(r"\(([1-5]): (.*?)\)", r"(\1: \2 )", original)
        self.assertNotEqual(compact, original)
        self.assertNotEqual(padded, original)

        def rotate_seat(match):
            seat = (int(match[2]) + 1) % 3 + 1
            return f"{match[1]}{seat}:"

        rotated = re.sub(
            r"(?m)(^\d+\. |\()([1-3]):",
            rotate_seat,
            original.replace('[StartSeat "1"]', '[StartSeat "3"]'),
        )
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, text in (
                ("original", original),
                ("compact", compact + "\n{annotation}\n"),
                ("padded", padded),
                ("rotated", rotated),
            ):
                (folder / f"{name}.htn").write_text(text, encoding="utf-8")
            archive = read_game_archive(folder)
        self.assertEqual((len(archive.games), archive.duplicates, archive.excluded), (2, 2, 0))
        self.assertEqual({game.winner_seats for game in archive.games}, {(1,), (3,)})
        self.assertEqual(archive.route_activity(GameFilter(map_num=1)).matching_games, 2)
