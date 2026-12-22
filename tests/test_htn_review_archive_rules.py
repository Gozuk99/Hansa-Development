from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from drawing.htn_review import HTNReview, _OpenedHTN
from game.game_runner import run_game
from notation.export_base import export_base_game
from notation.htn import HTNError
from notation.played_archive import save_played_game


class HTNReviewArchiveRulesTests(unittest.TestCase):
    def test_historical_recording_keeps_its_winner_across_seeks(self):
        trace = run_game(
            3, 3, 131, explicit_bonus_end_turn=False, britannia_rules_version=0
        ).replay_record()
        text = export_base_game(trace)

        def final_scores(review):
            return tuple(player.final_score for player in review.result.game.players)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = save_played_game(
                text,
                map_num=3,
                player_count=3,
                setup_seed=trace.seed,
                human_seats=(1,),
                action_trace=trace.action_trace,
                root=root,
            )
            sidecar = path.with_suffix(".json")
            original = path.read_bytes(), sidecar.read_bytes()

            opened = _OpenedHTN.read(path)
            historical = opened.review(opened.text, None, None)
            self.assertEqual(final_scores(historical), (19, 9, 14))
            last = historical.through
            historical.seek(last, item=0)
            self.assertFalse(historical.result.game.game_end)
            historical.seek(0)
            self.assertEqual(historical.result.game.britannia_rules_version, 0)
            historical.seek(last)
            self.assertEqual(final_scores(historical), (19, 9, 14))

            self.assertEqual(final_scores(HTNReview.open(text)), (12, 9, 14))
            self.assertEqual(final_scores(opened.review(text + "\n", None, None)), (12, 9, 14))
            portable = root / path.name
            portable.write_bytes(original[0])
            portable_opened = _OpenedHTN.read(portable)
            self.assertEqual(
                final_scores(portable_opened.review(portable_opened.text, None, None)),
                (12, 9, 14),
            )
            self.assertEqual((path.read_bytes(), sidecar.read_bytes()), original)
            sidecar.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(HTNError, "Cannot verify the played-game metadata"):
                _OpenedHTN.read(path)
            sidecar.unlink()
            with self.assertRaisesRegex(HTNError, "Cannot verify the played-game metadata"):
                _OpenedHTN.read(path)
            try:
                sidecar.symlink_to(portable)
            except (OSError, NotImplementedError):
                pass
            else:
                with self.assertRaisesRegex(HTNError, "Cannot verify the played-game metadata"):
                    _OpenedHTN.read(path)
