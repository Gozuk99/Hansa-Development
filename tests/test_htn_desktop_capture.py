from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

import pygame

import hansa_game
from drawing.game_window import GameWindow
from drawing.win_odds import WIN_ODDS_WIDTH
from drawing.new_game_menu import NewGameMenu
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_actions import InvalidActionError
from game.game_config import GameConfiguration, PlayerControl
from game.game_runner import legal_action_indices, run_game, select_progress_action
from game.structured_actions import BonusMarkerInteraction, IncomeInteraction
from notation.export_base import _public_outcome
from notation.htn import parse
from notation.replay import replay


class DesktopHTNCaptureTests(unittest.TestCase):
    def test_launcher_assigns_a_seed_only_to_supported_fresh_games(self):
        for configuration, eligible in (
            (GameConfiguration(), True),
            (GameConfiguration(use_mission_cards=True), False),
            (GameConfiguration(randomize_starting_bonus_marker_locations=True), False),
        ):
            menu = object.__new__(NewGameMenu)
            menu.state = Mock()
            menu.state.build_configuration.return_value = configuration

            def start():
                menu._start()
                return menu.result

            with (
                self.subTest(configuration=configuration),
                patch("pygame.init"),
                patch("pygame.quit"),
                patch(
                    "drawing.new_game_menu.run_new_game_menu",
                    side_effect=start,
                ),
                patch("drawing.game_window.GameWindow") as window,
                patch("drawing.new_game_menu.randbits", return_value=124) as seed,
            ):
                self.assertEqual(hansa_game.main(), 0)
                game = window.call_args.args[0]
                if eligible:
                    seed.assert_called_once_with(64)
                    self.assertEqual(
                        window.call_args.kwargs, {"record_htn": True, "fresh_game": True}
                    )
                    self.assertEqual(game.seed, 124)
                else:
                    seed.assert_not_called()
                    self.assertEqual(
                        window.call_args.kwargs, {"record_htn": False, "fresh_game": True}
                    )
                    self.assertIsNone(game.seed)

    def test_human_and_ai_events_record_once_and_rejected_action_does_not(self):
        pygame.font.init()
        game = GameConfiguration(seed=124).create_game()
        game.players[1].control = PlayerControl.MAGNUS
        display = Mock()
        display.canvas = pygame.Surface((3300, 1350))
        with patch("drawing.game_window.ScaledDisplay", return_value=display):
            window = GameWindow(game, record_htn=True)
        applied = []
        legal = window.legal_actions
        income = DEFAULT_ACTION_CODEC.encode(IncomeInteraction(0))

        def human_income_first():
            return sorted(legal(), key=lambda index: index != income)

        def choose_ai(indices):
            applied.append(indices[0])
            return indices[0]

        enter = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)
        quit_event = pygame.event.Event(pygame.QUIT)
        with (
            patch("pygame.event.get", side_effect=[[enter], [enter], [], [quit_event]]),
            patch.object(window, "choose_ai_action", side_effect=choose_ai),
            patch.object(window, "legal_actions", side_effect=human_income_first),
            patch.object(game, "apply_action", wraps=game.apply_action) as apply,
        ):
            window.run()
        self.assertEqual(len(applied), 1)
        self.assertEqual(len(window._htn_actions), 3)
        self.assertEqual(window._htn_actions, [call.args[0] for call in apply.call_args_list])
        self.assertEqual(window._htn_actions[-1], applied[0])
        with self.assertRaises(InvalidActionError):
            window._apply_action(-1)
        self.assertEqual(len(window._htn_actions), 3)
        self.assertFalse(hasattr(game, "_htn_actions"))

    def test_completed_desktop_game_exports_from_the_result_screen(self):
        self.assert_completed_desktop_export(124, (22, 9, 3), 161)

    def test_completed_desktop_export_includes_both_action_grants(self):
        self.assert_completed_desktop_export(125, (9, 20, 3), 199, prefer_grants=True)

    def assert_completed_desktop_export(self, seed, scores, decisions, *, prefer_grants=False):
        pygame.font.init()
        game = GameConfiguration(seed=seed).create_game()
        game.players[1].control = PlayerControl.MAGNUS
        rng = random.Random(seed)
        display = Mock()
        display.canvas = pygame.Surface((3300, 1350))
        display.to_logical.side_effect = lambda point: (point[0] + WIN_ODDS_WIDTH, point[1])
        with patch("drawing.game_window.ScaledDisplay", return_value=display):
            window = GameWindow(game, record_htn=True)
        window.clock = Mock()
        exported = False

        grants = {
            DEFAULT_ACTION_CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[kind]))
            for kind in ("3Actions", "4Actions")
        }

        def choose_action(indices):
            if prefer_grants:
                for index in indices:
                    if index in grants:
                        return index
            return select_progress_action(game, indices, rng)

        def events():
            nonlocal exported
            if game.game_end:
                if exported:
                    return [pygame.event.Event(pygame.QUIT)]
                exported = True
                self.assertGreater(window.htn_rect.width, 0)
                return [
                    pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=window.htn_rect.center)
                ]
            self.assertEqual(window.htn_rect.width, 0)
            if not window.acting_player.control.is_human:
                return []
            indices = legal_action_indices(game)
            window.selected = indices.index(choose_action(indices))
            return [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "desktop.htn"
            with (
                patch("pygame.event.get", side_effect=events),
                patch.object(window, "choose_ai_action", side_effect=choose_action),
                patch("drawing.game_window.choose_htn_file", return_value=path) as dialog,
            ):
                game.set_interactive_errors(False)
                window.run()
                self.assertEqual(window.htn_status, "HTN saved: desktop.htn")
                self.assertTrue(exported)
                dialog.assert_called_once_with()
                text = path.read_text(encoding="utf-8")
                imported = replay(parse(text)).game
                self.assertEqual(_public_outcome(imported), _public_outcome(game))
                self.assertEqual(imported.projected_scores(), scores)
                self.assertEqual(len(window._htn_actions), decisions)
                if prefer_grants:
                    self.assertIn(" B A3s", text)
                    self.assertIn(" B A4s", text)
                window.export_completed_htn()
                self.assertIn("won't overwrite", window.htn_status)
                self.assertEqual(path.read_text(encoding="utf-8"), text)
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_finished_export_refuses_a_different_displayed_winner(self):
        record = run_game(1, 3, 124).replay_record()
        window = GameWindow.__new__(GameWindow)
        window.game = record.replay()
        window._htn_actions = list(record.action_trace)
        self.assertEqual([player.order for player in window.game.end_the_game()], [1])
        projected = window.game.projected_scores()

        # Only change the saved final score, leaving board and projections untouched.
        window.game.players[1].final_score = window.game.players[0].final_score + 1
        self.assertEqual(window.game.projected_scores(), projected)
        self.assertEqual([player.order for player in window.game.end_the_game()], [2])
        with patch("drawing.game_window.choose_htn_file", return_value=None) as dialog:
            window.export_completed_htn()
        dialog.assert_not_called()
        self.assertIn("does not match the finished game", window.htn_status)

    def test_desktop_export_refuses_incomplete_unsupported_and_divergent_sessions(self):
        run = run_game(1, 3, 124)
        window = GameWindow.__new__(GameWindow)
        with patch("drawing.game_window.choose_htn_file") as dialog:
            window.game = GameConfiguration(seed=124).create_game()
            window._htn_actions = []
            window.export_completed_htn()
            self.assertIn("requires a finished game", window.htn_status)

            window.game = run.replay_record().replay()
            window._htn_actions = None
            window.export_completed_htn()
            self.assertIn("fresh standard Base", window.htn_status)

            marker = DEFAULT_ACTION_CODEC.encode(
                BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"])
            )

            def choose_grant(game, legal, rng):
                return marker if marker in legal else select_progress_action(game, legal, rng)

            with patch("game.game_runner.select_progress_action", side_effect=choose_grant):
                unsupported = run_game(1, 3, 131)
            self.assertIn(marker, unsupported.action_trace)
            supported_game = window.game
            window.game = unsupported.replay_record().replay()
            window._htn_actions = list(unsupported.action_trace)
            window.export_completed_htn()
            self.assertRegex(window.htn_status, r"Unsupported (choice|bonus marker) at decision")
            window.game = supported_game

            window._htn_actions = list(run.action_trace)
            window.game.players[0].general_stock_squares += 1
            window.export_completed_htn()
            self.assertIn("does not match the finished game", window.htn_status)
            dialog.assert_not_called()


if __name__ == "__main__":
    unittest.main()
