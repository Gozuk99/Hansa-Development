from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_runner import (
    ReplayRecord,
    create_headless_game,
    legal_action_indices,
    run_game,
    select_progress_action,
)
from game.structured_actions import (
    ControlInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
)
from notation.export_base import export_base_game
from notation.htn import HTNError, parse
from notation.replay import replay
from run_headless_game import _write_htn


def play_supported_match():
    game = create_headless_game(1, 3, 124)
    rng = random.Random(124)
    trace = []
    for _ in range(500):
        if game.game_end:
            return ReplayRecord(1, 3, 124, tuple(trace)), game
        supported = []
        for index in legal_action_indices(game):
            action = DEFAULT_ACTION_CODEC.decode(index)
            if isinstance(action, (IncomeInteraction, ControlInteraction, RouteInteraction)) or (
                isinstance(action, PostInteraction)
                and not game.post_context(action.post_slot)[1].owner
            ):
                supported.append(index)
        index = select_progress_action(game, supported, rng)
        game.apply_ai_action(index)
        trace.append(index)
    raise AssertionError("Test match did not finish")


def board_ownership(game):
    return (
        [
            [(p.owner.order if p.owner else None, p.owner_piece_shape) for p in r.posts]
            for r in game.selected_map.routes
        ],
        [
            [(o.controller.order if o.controller else None, o.owner_piece_shape) for o in c.offices]
            for c in game.selected_map.cities
        ],
    )


class BaseHTNExportTests(unittest.TestCase):
    def test_failed_htn_write_or_close_does_not_publish_and_can_retry(self):
        original = tempfile.NamedTemporaryFile
        for failure in ("write", "close"):

            @contextmanager
            def failing_file(*args, **kwargs):
                with original(*args, **kwargs) as output:
                    if failure == "write":
                        write = output.write

                        def partial_write(text):
                            write(text[:3])
                            raise OSError("injected write failure")

                        output.write = partial_write
                    yield output
                if failure == "close":
                    raise OSError("injected close failure")

            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "game.htn"
                with patch("run_headless_game.tempfile.NamedTemporaryFile", failing_file):
                    with self.assertRaisesRegex(OSError, f"injected {failure}"):
                        _write_htn(path, "complete HTN")
                self.assertFalse(path.exists())
                self.assertEqual(list(path.parent.iterdir()), [])
                _write_htn(path, "complete HTN")
                self.assertEqual(path.read_text(encoding="utf-8"), "complete HTN")
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_complete_actual_game_round_trips_through_existing_htn_entry_points(self):
        trace, expected = play_supported_match()
        text = export_base_game(trace)
        imported = replay(parse(text)).game
        self.assertEqual(len(trace.action_trace), 301)
        self.assertEqual(imported.turn_number, expected.turn_number)
        self.assertEqual(board_ownership(imported), board_ownership(expected))
        self.assertEqual(imported.projected_scores(), (24, 16, 36))
        self.assertEqual([player.order for player in imported.end_the_game()], [3])
        for game in (expected, imported):
            self.assertTrue(game.game_end)

        root = Path(__file__).resolve().parents[1]
        command = subprocess.run(
            [sys.executable, "-B", "tools/import_htn.py", "-"],
            input=text,
            text=True,
            capture_output=True,
            cwd=root,
            check=True,
        )
        self.assertIn("Game over. Scores: seat 1: 24, seat 2: 16, seat 3: 36", command.stdout)
        self.assertIn("Winners: [3]", command.stdout)

    def test_export_rejects_same_score_board_or_stock_divergence_on_replay(self):
        trace, _ = play_supported_match()

        def moved_piece(game):
            post = next(
                post for route in game.selected_map.routes for post in route.posts if post.owner
            )
            post.owner = game.players[1]

        def changed_stock(game):
            game.current_player.general_stock_squares += 1

        for name, diverge in (("posts", moved_piece), ("stocks", changed_stock)):

            def replay_with_divergence(record, *, after_item):
                def inject(game, item):
                    diverge(game)
                    after_item(game, item)

                return replay(record, after_item=inject)

            with (
                self.subTest(name=name),
                patch("notation.export_base.replay", side_effect=replay_with_divergence),
                self.assertRaisesRegex(HTNError, rf"turn 1.*Exported replay differs in {name}"),
            ):
                export_base_game(trace)

    def test_rejects_unsupported_setup_choice_and_incomplete_match(self):
        trace, _ = play_supported_match()
        with self.assertRaisesRegex(HTNError, "standard marker pool"):
            export_base_game(replace(trace, use_emperors_favour=True))
        with self.assertRaisesRegex(HTNError, "complete game"):
            export_base_game(replace(trace, action_trace=trace.action_trace[:1]))
        game = create_headless_game(1, 3, 124)
        place = next(
            index
            for index in legal_action_indices(game)
            if isinstance(DEFAULT_ACTION_CODEC.decode(index), PostInteraction)
        )
        game.apply_ai_action(place)
        self.assertIn(place, legal_action_indices(game))
        with self.assertRaisesRegex(HTNError, "Unsupported Move pickup"):
            export_base_game(replace(trace, action_trace=(place, place)))

    def test_completed_base_cli_exports_displacement_and_protects_mission_privacy(self):
        root = Path(__file__).resolve().parents[1]
        trace = run_game(1, 3, 124).replay_record()
        expected = trace.replay()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.htn"
            command = [
                sys.executable,
                "-B",
                "run_headless_game.py",
                "--map",
                "1",
                "--export-htn",
                str(path),
            ]

            def run(*options):
                return subprocess.run(
                    command + list(options), text=True, capture_output=True, cwd=root, check=False
                )

            missions = run("--mission-cards")
            self.assertNotEqual(missions.returncode, 0)
            self.assertIn("Mission Cards", missions.stderr)
            self.assertFalse(path.exists())

            exported = run()
            self.assertEqual(exported.returncode, 0, exported.stderr)
            text = path.read_text(encoding="utf-8")
            self.assertIn(" D", text)
            self.assertRegex(text, r"\([1-3]: R[tm]")
            self.assertNotIn("[Missions", text)
            actual = replay(parse(text)).game
            self.assertEqual(board_ownership(actual), board_ownership(expected))
            self.assertEqual(actual.projected_scores(), (22, 9, 3))
            self.assertEqual([player.order for player in actual.end_the_game()], [1])

            review_result = subprocess.run(
                [sys.executable, "-B", "tools/import_htn.py", str(path)],
                text=True,
                capture_output=True,
                cwd=root,
                check=True,
            )
            self.assertIn(
                "Game over. Scores: seat 1: 22, seat 2: 9, seat 3: 3", review_result.stdout
            )
            refused = run()
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("refused to overwrite", refused.stderr)
            self.assertEqual(path.read_text(encoding="utf-8"), text)
