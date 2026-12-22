"""Answer two basic questions about completed local HTN replays."""

from pathlib import Path
from queue import SimpleQueue
from threading import Thread

from notation.game_archive import read_game_archive

_COUNT = "How many completed games?"
_WINS = "How often did player 2 win?"


def _question_kind(question):
    normalized = " ".join(question.lower().split()).rstrip("?!.")
    if normalized in ("how many completed games", "how many games were completed"):
        return "count"
    if normalized in ("how often did player 2 win", "how many games did player 2 win"):
        return "wins"
    raise ValueError(f"For now, try “{_COUNT}” or “{_WINS}”")


def answer_question(folder, question):
    kind = _question_kind(question)
    folder = Path(folder)
    archive = read_game_archive(folder, played_archive=folder.name == "played_games")
    completed = len(archive.games)
    outright = sum(game.winner_seats == (2,) for game in archive.games)
    shared = sum(2 in game.winner_seats and len(game.winner_seats) > 1 for game in archive.games)

    records = "record" if completed == 1 else "records"
    coverage = (
        f"{completed} completed HTN {records} in this folder. "
        f"Excluded: {archive.unfinished} unfinished, {archive.excluded} unreadable or unsupported, "
        f"{archive.duplicates} duplicate HTN."
    )
    if kind == "count":
        return coverage
    if not completed:
        return f"No completed games to calculate Player 2’s win rate. {coverage}"
    return (
        f"Player 2 won outright in {outright} of {completed} completed games "
        f"({outright / completed:.1%}) and shared the win in {shared}.\n\n{coverage}"
    )


def start_question():
    import tkinter as tk
    from tkinter import filedialog, simpledialog

    title = "Ask about games"
    root = tk.Tk()
    root.withdraw()
    try:
        question = simpledialog.askstring(
            title, f"Type one of these questions:\n{_COUNT}\n{_WINS}", parent=root
        )
        if question is None:
            return None
        _question_kind(question)
        folder = filedialog.askdirectory(
            parent=root, title="Choose a local HTN folder", mustexist=True
        )
    finally:
        root.destroy()
    if not folder:
        return None

    results = SimpleQueue()

    def scan():
        try:
            results.put((True, answer_question(folder, question)))
        except Exception as error:
            results.put((False, str(error)))

    Thread(target=scan, daemon=True).start()
    return results


def show_answer(success, answer):
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.withdraw()
    try:
        show = messagebox.showinfo if success else messagebox.showerror
        show("Ask about games", answer, parent=root)
    finally:
        root.destroy()
