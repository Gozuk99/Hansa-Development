from pathlib import Path
from queue import Empty
import re
from tempfile import TemporaryDirectory
from threading import Event
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import pygame

from drawing.game_questions import MAX_ENTRIES, MAX_FILES, answer_question, start_question
from drawing.new_game_menu import WINDOW_SIZE, NewGameMenu
from notation.export_base import export_base_game
from notation.htn import parse
from notation.replay import Replay, replay
from tests.test_htn import HEADER
from tests.test_htn_export_base import play_supported_match


class GameQuestionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.font.init()
        trace, _ = play_supported_match()
        cls.finished = export_base_game(trace)

    def folder(self, root):
        for name, text in (
            ("finished.htn", self.finished),
            (
                "copy.htn",
                self.finished.replace('[StartSeat "1"]', '[Ruleset "HTBB-1"]') + "\n{same game}\n",
            ),
            ("open.htn", HEADER),
            ("unsupported.htn", "not a game"),
            ("not-htn.hansa", self.finished),
        ):
            (root / name).write_text(text, encoding="utf-8")

    def test_menu_button_answers_from_completed_local_htn(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.folder(root)
            display = Mock()
            display.canvas = pygame.Surface(WINDOW_SIZE)
            display.to_logical.side_effect = lambda point: point
            tk = ModuleType("tkinter")
            tk.Tk = Mock()
            tk.simpledialog = Mock()
            tk.simpledialog.askstring.return_value = "How often did seat 3 win?"
            tk.filedialog = Mock()
            tk.filedialog.askdirectory.return_value = directory
            tk.messagebox = Mock()
            events = [
                [pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(45, 875), button=1)],
                [pygame.event.Event(pygame.QUIT)],
            ]
            with (
                patch("drawing.new_game_menu.ScaledDisplay", return_value=display),
                patch("pygame.event.get", side_effect=events),
                patch(
                    "drawing.game_questions.Thread",
                    side_effect=lambda target, daemon: Mock(start=target),
                ),
                patch.dict("sys.modules", {"tkinter": tk}),
            ):
                menu = NewGameMenu()
                self.assertIsNone(menu.run())

            tk.messagebox.showinfo.assert_called_once_with(
                "Ask about games",
                "Player 3 won outright in 1 of 1 completed games (100.0%) "
                "and shared the win in 0.\n\n"
                "1 completed HTN record in this folder. "
                "Excluded: 1 unfinished, 1 unreadable or unsupported, 1 duplicate HTN.",
                parent=tk.Tk.return_value,
            )
            self.assertEqual(tk.Tk.return_value.destroy.call_count, 2)

    def test_distinct_seat_setup_stays_distinct_and_unsupported_setup_is_excluded(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            # Rotate both the starting seat and every HTN turn/response seat,
            # preserving the game actions and final scores but not their seats.
            rotated = self.finished.replace('[StartSeat "1"]', '[StartSeat "2"]')
            rotated = re.sub(
                r"(^(?:[0-9]+\. )|\()([1-3]):",
                lambda match: f"{match[1]}{int(match[2]) % 3 + 1}:",
                rotated,
                flags=re.MULTILINE,
            )
            for filename, text in (
                ("original.htn", self.finished),
                ("rotated.htn", rotated),
                ("bad-ruleset.htn", '[Ruleset "unknown"]\n' + self.finished),
                ("unsupported.htn", '[Promo "on"]\n' + self.finished),
            ):
                (root / filename).write_text(text, encoding="utf-8")
            self.assertEqual(
                answer_question(root, "How many completed games?"),
                "2 completed HTN records in this folder. "
                "Excluded: 0 unfinished, 2 unreadable or unsupported, 0 duplicate HTN.",
            )

    def test_player_two_no_upgrade_rate_uses_only_qualifying_games(self):
        winning_record, _ = play_supported_match(128)
        upgraded_win = self.finished.replace('[StartSeat "1"]', '[StartSeat "3"]')
        upgraded_win = re.sub(
            r"(^(?:[0-9]+\. )|\()([1-3]):",
            lambda match: f"{match[1]}{(int(match[2]) + 1) % 3 + 1}:",
            upgraded_win,
            flags=re.MULTILINE,
        )
        question = "How often did Player 2 win without upgrading Actions?"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "upgraded-win.htn").write_text(upgraded_win, encoding="utf-8")
            self.assertIn(
                "No completed games where Player 2 never upgraded", answer_question(root, question)
            )
            (root / "loss.htn").write_text(self.finished, encoding="utf-8")
            (root / "win.htn").write_text(export_base_game(winning_record), encoding="utf-8")
            self.assertIn(
                "Player 2 never upgraded Actions in 2 of 3 completed games. "
                "Of those 2, Player 2 won outright in 1 (50.0%) and shared the win in 0. "
                "Temporary bonus actions do not count as upgrades.",
                answer_question(root, question),
            )

    def test_typed_queries_use_any_supported_seat_and_upgrade_track(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "finished.htn").write_text(self.finished, encoding="utf-8")
            result = replay(parse(self.finished))
            winner = next(p for i, p in enumerate(result.game.players) if result.seat(i) == 3)
            self.assertIn(
                "Player 3 won outright in 1 of 1",
                answer_question(root, "What percentage of games did seat 3 win?"),
            )
            for label, attribute, level in (
                ("Keys", "keys_index", 1),
                ("Book of Knowledge", "book", 3),
                ("Privilege", "privilege", "ORANGE"),
                ("Bank", "bank", 5),
            ):
                with self.subTest(track=label):
                    with (
                        patch("drawing.game_questions.replay", return_value=result),
                        patch.object(winner, attribute, level),
                    ):
                        positive = answer_question(
                            root, f"How often did Player 3 win after upgrading {label}?"
                        )
                        negative = answer_question(
                            root, f"How many games did seat 3 win without upgrading their {label}?"
                        )
                    self.assertIn("Player 3 won outright in 1", positive)
                    self.assertIn("No completed games where Player 3 never upgraded", negative)
            self.assertIn(
                "No completed games had HTN seat 5",
                answer_question(root, "How often did seat 5 win?"),
            )
            with self.assertRaisesRegex(ValueError, "seats 1 to 5"):
                answer_question(root, "How often did seat 6 win?")

    def test_empty_count_and_wins_are_not_estimates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(
                answer_question(root, "How many completed games?"),
                "0 completed HTN records in this folder. "
                "Excluded: 0 unfinished, 0 unreadable or unsupported, 0 duplicate HTN.",
            )
            self.assertTrue(
                answer_question(root, "How often did player 2 win?").startswith(
                    "No completed games to calculate Player 2’s win rate."
                )
            )
            with self.assertRaisesRegex(ValueError, "For now, try"):
                answer_question(root, "Who is the best player?")

    def test_rotated_seat_wins_and_shared_wins_are_not_counted_as_outright(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "finished.htn").write_text(self.finished, encoding="utf-8")
            game = replay(parse(self.finished)).game
            # StartSeat 3 maps engine player index 2, the fixture winner, to HTN seat 2.
            result = Replay(game, 3)
            with patch("drawing.game_questions.replay", return_value=result):
                answer = answer_question(root, "How often did player 2 win?")
                self.assertIn("1 of 1 completed games (100.0%)", answer)
                other, _, winner = game.players
                other.final_score = winner.final_score
                other.actions_index = winner.actions_index
                other.final_score_breakdown = winner.final_score_breakdown.copy()
                answer = answer_question(root, "How often did player 2 win?")
                self.assertIn("0 of 1 completed games (0.0%) and shared the win in 1", answer)

    def test_scan_does_not_block_the_menu_thread(self):
        scanning, release = Event(), Event()
        tk = ModuleType("tkinter")
        tk.Tk = Mock()
        tk.simpledialog = Mock()
        tk.simpledialog.askstring.return_value = "How many completed games?"
        tk.filedialog = Mock()
        tk.filedialog.askdirectory.return_value = "selected"
        tk.messagebox = Mock()

        def answer(folder, question):
            scanning.set()
            if not release.wait(3):
                raise TimeoutError("Menu did not regain control during scan")
            return "done"

        with (
            patch.dict("sys.modules", {"tkinter": tk}),
            patch("drawing.game_questions.answer_question", side_effect=answer),
        ):
            results = start_question()
            try:
                self.assertTrue(scanning.wait(3))
                with self.assertRaises(Empty):
                    results.get_nowait()
            finally:
                release.set()
            self.assertEqual(results.get(timeout=3), (True, "done"))

    def test_entry_cap_does_not_scan_or_report_a_partial_result(self):
        with patch("drawing.game_questions.Path.iterdir") as entries:
            entries.return_value = iter([Path("unrelated.txt")] * (MAX_ENTRIES + 1))
            with self.assertRaisesRegex(ValueError, "at most 1000 entries"):
                answer_question(".", "How many completed games?")

    def test_oversized_folder_does_not_report_a_partial_result(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(MAX_FILES + 1):
                (root / f"{index}.htn").touch()
            with self.assertRaisesRegex(ValueError, "Choose a smaller folder"):
                answer_question(root, "How many completed games?")


if __name__ == "__main__":
    unittest.main()
