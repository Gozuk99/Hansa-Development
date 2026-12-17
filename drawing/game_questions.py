"""Answer basic questions about completed local HTN replays."""

from pathlib import Path
from queue import SimpleQueue
import re
from threading import Thread

from map_data.constants import BANK_MAX_VALUES, BOOK_OF_KNOWLEDGE_MAX_VALUES, PRIVILEGE_COLORS
from notation.htn import HTNError, parse
from notation.replay import replay

_HELP = (
    "For now, try a completed-game count or a win question about HTN seats 1 to 5.\n"
    "Examples: How many completed games? How often did Player 3 win without upgrading Keys?\n"
    "You can filter wins by upgrading or not upgrading Actions, Keys, Book, Privilege, or Bank."
)
_WIN_QUESTION = re.compile(
    r"(?:how often did|how many games did|what percentage of games did) "
    r"(?:player|seat) ([1-5]) win"
    r"(?: (after|with|without) upgrading (?:their )?(actions|keys|book(?: of knowledge)?|privilege|bank))?"
)
_UPGRADE_STARTS = {
    "actions": ("actions_index", 0),
    "keys": ("keys_index", 0),
    "book": ("book", BOOK_OF_KNOWLEDGE_MAX_VALUES[0]),
    "privilege": ("privilege", PRIVILEGE_COLORS[0]),
    "bank": ("bank", BANK_MAX_VALUES[0]),
}
MAX_FILES = 30
MAX_ENTRIES = 1000
MAX_BYTES = 256 * 1024


def _parse_question(question):
    normalized = " ".join(question.lower().split()).rstrip("?!.")
    if normalized in ("how many completed games", "how many games were completed"):
        return None, None, None
    match = _WIN_QUESTION.fullmatch(normalized)
    if match:
        seat, condition, track = match.groups()
        if track == "book of knowledge":
            track = "book"
        return int(seat), condition, track
    raise ValueError(_HELP)


def _replay_key(record):
    # Match notation.setup's optional defaults. Retain all other headers rather
    # than guessing whether a distinguishing tag identifies a separate game.
    headers = {"Ruleset": "HTBB-1", "StartSeat": "1", **record.headers}
    # Marker assignments are keyed by route, not by their order in the header.
    headers["Markers"] = " ".join(sorted(headers["Markers"].split()))
    return (
        tuple(sorted(headers.items())),
        tuple(
            (turn.number, turn.seat, tuple(item.text for item in turn.items))
            for turn in record.turns
        ),
    )


def answer_question(folder, question):
    seat, condition, track = _parse_question(question)
    files = []
    # Refuse oversized folders rather than present a sample as a full-folder result.
    for index, path in enumerate(Path(folder).iterdir(), 1):
        if index > MAX_ENTRIES:
            raise ValueError(f"Choose a smaller folder with at most {MAX_ENTRIES} entries.")
        if path.suffix.lower() == ".htn":
            files.append(path)
            if len(files) > MAX_FILES:
                raise ValueError(f"Choose a smaller folder with at most {MAX_FILES} HTN files.")

    completed = seated = eligible = outright = shared = unfinished = excluded = duplicates = 0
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
        if seat is None or seat > len(game.players):
            continue
        seated += 1
        player = next(
            player for index, player in enumerate(game.players) if result.seat(index) == seat
        )
        if track:
            attribute, starting_value = _UPGRADE_STARTS[track]
            upgraded = getattr(player, attribute) != starting_value
            if upgraded != (condition != "without"):
                continue
        eligible += 1
        winners = game.end_the_game()
        if player in winners:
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
    if seat is None:
        return coverage
    label = f"Player {seat}"
    if not seated:
        if not completed:
            return f"No completed games to calculate {label}’s win rate. {coverage}"
        return f"No completed games had HTN seat {seat}. {coverage}"
    if seated < completed:
        coverage += f" {completed - seated} completed games did not include HTN seat {seat}."
    if track:
        verb = "upgraded" if condition != "without" else "never upgraded"
        if not eligible:
            return f"No completed games where {label} {verb} {track.title()}. {coverage}"
        bonus = " Temporary bonus actions do not count as upgrades." if track == "actions" else ""
        return (
            f"{label} {verb} {track.title()} in {eligible} of {seated} completed games. "
            f"Of those {eligible}, {label} won outright in {outright} "
            f"({outright / eligible:.1%}) and shared the win in {shared}.{bonus}\n\n{coverage}"
        )
    return (
        f"{label} won outright in {outright} of {seated} completed games "
        f"({outright / seated:.1%}) and shared the win in {shared}.\n\n{coverage}"
    )


def start_question():
    import tkinter as tk
    from tkinter import filedialog, simpledialog

    title = "Ask about games"
    root = tk.Tk()
    root.withdraw()
    try:
        question = simpledialog.askstring(title, _HELP, parent=root)
        if question is None:
            return None
        _parse_question(question)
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
