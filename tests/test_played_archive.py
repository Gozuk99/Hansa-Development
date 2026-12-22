from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pygame

from drawing.game_window import GameWindow
from drawing.win_odds import WIN_ODDS_WIDTH
from game.action_schema import ACTION_SPACE_SIZE, action_schema_metadata
from game.game_config import GameConfiguration, PlayerControl
from game.persistence import load_game
from notation.htn import parse
from notation.played_archive import save_played_game, write_htn
from notation.replay import replay
from tests.htn_fixtures import rules_of, set_fixture_rules
from tests.test_htn_export_base import play_supported_match
from tests.test_htn_favour_export import play_ef_fixture


class PlayedArchiveTests(unittest.TestCase):
    def test_completed_mixed_game_click_saves_only_actual_human_seat_and_deduplicates(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        trace, expected = play_supported_match(2)
        game = GameConfiguration(map_num=2, seed=124).create_game()
        set_fixture_rules(game, rules_of(trace))
        game.players[0].control = PlayerControl.HARD
        game.players[2].control = PlayerControl.HARD
        window = GameWindow(game, record_htn=True)
        window.clock = Mock()
        for index in trace.action_trace:
            window._apply_action(index)
        window.display.resize(window.display.logical_size)
        window.draw_turn_panel(window.legal_actions())
        x, y = window.learning_rect.center
        click = pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(x + WIN_ODDS_WIDTH, y))
        pygame.event.clear()
        pygame.event.post(click)
        pygame.event.post(click)
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch(
                    "notation.played_archive.save_played_game",
                    side_effect=partial(save_played_game, root=root),
                ) as archive,
                patch("drawing.game_window.choose_htn_file") as normal_picker,
            ):
                window.run()
                self.assertEqual(archive.call_count, 1)
                # A later intentional save still reaches the idempotent archive writer.
                window.save_completed_for_learning()
                self.assertEqual(archive.call_count, 2)
                normal_picker.assert_not_called()
                files = root / "played_games" / "map2" / "3p"
                (replay_path,) = files.glob("*.htn")
                provenance_path = replay_path.with_suffix(".json")
                before = (replay_path.read_bytes(), provenance_path.read_bytes())
                provenance = json.loads(before[1])
                self.assertEqual(provenance["human_seats"], [2])
                self.assertEqual(provenance["setup_seed"], 124)
                self.assertEqual(provenance["action_trace"], list(trace.action_trace))
                self.assertIsNone(provenance["initial_favours"])
                self.assertEqual(
                    {key: provenance[key] for key in action_schema_metadata()},
                    action_schema_metadata(),
                )
                self.assertEqual(provenance["htn_sha256"], sha256(before[0]).hexdigest())
                self.assertEqual(replay_path.stem, provenance["archive_id"])
                restored = replay(parse(before[0].decode())).game
                self.assertEqual(restored.projected_scores(), expected.projected_scores())
                self.assertTrue(restored.game_end)
                self.assertNotIn("Missions", parse(before[0].decode()).headers)
                for player in game.players:
                    player.control = PlayerControl.HARD
                window.draw_turn_panel(window.legal_actions())
                self.assertFalse(window.learning_rect.width)
                window.save_completed_for_learning()
                self.assertEqual(archive.call_count, 2)
                game.players[0].control = PlayerControl.HUMAN
                window.save_completed_for_learning()
                self.assertIn("different data", window.htn_status)
                self.assertEqual((replay_path.read_bytes(), provenance_path.read_bytes()), before)

    def test_favour_archive_keeps_starting_display_after_a_tile_is_bought(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        trace, _ = play_ef_fixture(185, purchase=True)
        game = GameConfiguration(seed=185, use_emperors_favour=True).create_game()
        set_fixture_rules(game, rules_of(trace))
        start = tuple(game.tile_pool)
        window = GameWindow(game, record_htn=True)
        self.addCleanup(window.live_rollouts.close)
        for action in trace.action_trace:
            window._apply_action(action)
        self.assertNotEqual(tuple(game.tile_pool), start)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch(
                "notation.played_archive.save_played_game",
                side_effect=partial(save_played_game, root=root),
            ):
                window.save_completed_for_learning()
            (metadata,) = root.rglob("*.json")
            provenance = json.loads(metadata.read_text(encoding="utf-8"))
            self.assertEqual(provenance["initial_favours"], list(start))
            self.assertEqual(provenance["action_trace"], list(trace.action_trace))

    def test_fixed_evaluation_origin_is_refused_before_export_or_write(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        suite = Path(__file__).resolve().parents[1] / "training_data/generated/evaluation"
        manifest = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
        held_out = load_game(suite / manifest[0]["save_file"], restore_ai_model=False)
        game = GameConfiguration(
            map_num=held_out.map_num,
            player_count=len(held_out.players),
            player_controls=(PlayerControl.HUMAN,) * len(held_out.players),
            seed=held_out.seed,
        ).create_game()
        game.game_end = True
        window = GameWindow(game, record_htn=True)
        self.addCleanup(window.live_rollouts.close)
        with (
            patch.object(window, "_verified_completed_htn") as export,
            patch("notation.played_archive.save_played_game") as archive,
        ):
            window.save_completed_for_learning()
        self.assertIn("held-out eval", window.htn_status)
        export.assert_not_called()
        archive.assert_not_called()

    def test_same_htn_different_seed_or_action_order_keeps_separate_games(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = dict(
                map_num=1,
                player_count=3,
                setup_seed=124,
                human_seats=(2,),
                action_trace=(1, 2),
                root=root,
            )
            text = "same portable HTN bytes\n"
            first = save_played_game(text, **args)
            second = save_played_game(text, **(args | {"setup_seed": 125}))
            third = save_played_game(text, **(args | {"action_trace": (2, 1)}))
            self.assertEqual(len({first, second, third}), 3)
            self.assertEqual(first, save_played_game(text, **args))
            self.assertEqual(len(list(root.rglob("*.htn"))), 3)
            self.assertEqual(
                {
                    json.loads(path.with_suffix(".json").read_text())["htn_sha256"]
                    for path in (first, second, third)
                },
                {sha256(text.encode()).hexdigest()},
            )
            with self.assertRaisesRegex(ValueError, "different data"):
                save_played_game(text, **(args | {"human_seats": (1,)}))

    def test_partial_write_never_publishes_htn_and_exact_retry_recovers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def fail_htn(path, text, **kwargs):
                if path.suffix == ".htn":
                    raise OSError("simulated failure")
                write_htn(path, text, **kwargs)

            text = '[Test "archive bytes"]\n'
            args = dict(
                map_num=1,
                player_count=3,
                setup_seed=124,
                human_seats=(2,),
                action_trace=(1, 2),
                root=root,
            )
            for bad in ((), (True,), (-1,), (ACTION_SPACE_SIZE,)):
                with self.subTest(trace=bad), self.assertRaisesRegex(ValueError, "action trace"):
                    save_played_game(text, **(args | {"action_trace": bad}))
            self.assertEqual(list(root.iterdir()), [])
            with patch("notation.played_archive.write_htn", side_effect=fail_htn):
                with self.assertRaisesRegex(OSError, "simulated failure"):
                    save_played_game(text, **args)
            self.assertEqual(list(root.rglob("*.htn")), [])
            path = save_played_game(text, **args)
            self.assertEqual(path.read_text(), text)
            with self.assertRaisesRegex(ValueError, "different data"):
                save_played_game(text, **(args | {"human_seats": (1,)}))
