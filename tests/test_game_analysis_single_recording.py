from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from drawing import game_analysis, save_dialogs
from drawing.new_game_menu import NewGameMenu
from notation.game_archive import CompletedGame, GameArchive, GameFilter


class SingleRecordingViewTests(unittest.TestCase):
    def test_native_open_picker_returns_original_path_and_destroys_root(self):
        root = Mock()
        path = Path("saved match.HTN")
        for selection in (str(path), ""):
            with self.subTest(selection=selection):
                root.reset_mock()
                with (
                    patch.object(save_dialogs, "_dialog_root", return_value=root),
                    patch("tkinter.filedialog.askopenfilename", return_value=selection) as ask,
                ):
                    self.assertEqual(
                        save_dialogs.choose_analysis_file(), path if selection else None
                    )
                self.assertIs(ask.call_args.kwargs["parent"], root)
                self.assertEqual(
                    ask.call_args.kwargs["filetypes"], (("Hansa Teutonica Notation", "*.htn"),)
                )
                root.destroy.assert_called_once()

    def test_folder_and_single_buttons_launch_distinct_modes_and_cancel_does_nothing(self):
        file = Path("one saved recording.htn").absolute()
        folder = Path("played_games").absolute()
        for single, selected in ((True, file), (False, folder), (True, None), (False, None)):
            with self.subTest(single=single, selected=selected):
                menu = NewGameMenu.__new__(NewGameMenu)
                menu.analysis_process = None
                with (
                    patch(
                        "drawing.new_game_menu.choose_analysis_file", return_value=selected
                    ) as choose_file,
                    patch(
                        "drawing.new_game_menu.choose_analysis_folder", return_value=selected
                    ) as choose_folder,
                    patch("drawing.new_game_menu.subprocess.Popen") as launch,
                ):
                    if single:
                        menu._open_single_recording()
                    else:
                        menu._open_game_analysis()
                self.assertEqual(choose_file.call_count, int(single))
                self.assertEqual(choose_folder.call_count, int(not single))
                if selected is None:
                    launch.assert_not_called()
                else:
                    mode = "--single-recording" if single else "--choose-scan"
                    launch.assert_called_once()
                    self.assertEqual(
                        launch.call_args.args[0],
                        [sys.executable, "-B", "-m", "drawing.game_analysis", mode, str(selected)],
                    )

    def test_selected_game_opens_matching_map_and_seats_without_folder_cap_picker(self):
        path = Path("Eastern game.htn")
        archive = GameArchive((CompletedGame(2, 5, False, ()),), 0, 0, 0)
        with (
            patch.object(game_analysis, "scan_folder", return_value=archive) as scan,
            patch.object(game_analysis, "choose_scan_size") as choose,
            patch.object(game_analysis, "play_view") as play,
            patch.object(game_analysis.pygame, "init"),
            patch.object(game_analysis.pygame, "quit"),
        ):
            game_analysis.main(["--single-recording", str(path)])
        scan.assert_called_once_with(path, extended=False, single_recording=True)
        choose.assert_not_called()
        play.assert_called_once_with(
            archive, GameFilter(), view_map=2, view_seats=5, metric="final_cities_players"
        )

    def test_cancel_incomplete_or_unverified_file_never_opens_an_empty_view(self):
        for archive, message in (
            (None, None),
            (GameArchive((), 1, 0, 0), "The selected recording is not a completed game."),
            (GameArchive((), 0, 1, 0), "The selected recording could not be verified."),
        ):
            with self.subTest(archive=archive):
                with (
                    patch.object(game_analysis, "scan_folder", return_value=archive),
                    patch.object(game_analysis, "play_view") as play,
                    patch.object(game_analysis, "show_archive_error") as error,
                    patch.object(game_analysis.pygame, "init"),
                    patch.object(game_analysis.pygame, "quit"),
                ):
                    game_analysis.main(["--single-recording", "one.htn"])
                play.assert_not_called()
                if message is None:
                    error.assert_not_called()
                else:
                    error.assert_called_once_with(message)
