"""Answer two basic questions about completed local HTN replays."""

from pathlib import Path
from queue import SimpleQueue
from threading import Thread

from notation.htn import HTNError, parse
from notation.replay import replay

_COUNT = "How many completed games?"
_WINS = "How often did player 2 win?"
MAX_FILES = 30
MAX_ENTRIES = 1000
MAX_BYTES = 256 * 1024


def _question_kind(question):
    normalized = " ".join(question.lower().split()).rstrip("?!.")
    if normalized in ("how many completed games", "how many games were completed"):
        return "count"
    if normalized in ("how often did player 2 win", "how many games did player 2 win"):
        return "wins"
    raise ValueError(f"For now, try “{_COUNT}” or “{_WINS}”")


def _replay_key(record):
    # Match notation.setup's optional defaults. Retain all other headers rather
    # than guessing whether a distinguishing tag identifies a separate game.
    headers = {"Ruleset": "HTBB-1", "StartSeat": "1", **record.headers}
    # Marker assignments are keyed by route, not by their order in the header.
    headers["Markers"] = " ".join(sorted(headers["Markers"].split()))
    if "Favours" in headers:
        headers["Favours"] = " ".join(headers["Favours"].split())
    return (
        tuple(sorted(headers.items())),
        tuple(
            (turn.number, turn.seat, tuple(item.text for item in turn.items))
            for turn in record.turns
        ),
    )


def answer_question(folder, question):
    kind = _question_kind(question)
    files = []
    # Refuse oversized folders rather than present a sample as a full-folder result.
    for index, path in enumerate(Path(folder).iterdir(), 1):
        if index > MAX_ENTRIES:
            raise ValueError(f"Choose a smaller folder with at most {MAX_ENTRIES} entries.")
        if path.suffix.lower() == ".htn":
            files.append(path)
            if len(files) > MAX_FILES:
                raise ValueError(f"Choose a smaller folder with at most {MAX_FILES} HTN files.")

    completed = outright = shared = unfinished = excluded = duplicates = 0
    seen = set()
    for path in sorted(files):
        try:
            if path.is_symlink() or not path.is_file():
                excluded += 1
                continue
            with path.open("rb") as source:
                data = source.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                excluded += 1
                continue
            record = parse(data.decode("utf-8-sig"))
            # Validate before deduplication: an unsupported input is not a copy
            # of a valid game merely because their moves or apparent setup match.
            result = replay(record)
            key = _replay_key(record)
        except (OSError, UnicodeError, HTNError):
            excluded += 1
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        game = result.game
        if not game.game_end:
            unfinished += 1
            continue
        completed += 1
        winners = game.end_the_game()
        if any(
            result.seat(index) == 2 and player in winners
            for index, player in enumerate(game.players)
        ):
            if len(winners) == 1:
                outright += 1
            else:
                shared += 1

    records = "record" if completed == 1 else "records"
    coverage = (
        f"{completed} completed HTN {records} in this folder. "
        f"Excluded: {unfinished} unfinished, {excluded} unreadable or unsupported, "
        f"{duplicates} duplicate HTN."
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
