"""Read-only board review. Never dispatch imported games to the play loop."""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path

import pygame

from ai.current_model import WIDE_PLAYABLE_PATH, verify_default_playable
from drawing.action_ui import fit_text, phase_prompt
from drawing.drawing_utils import redraw_window
from drawing.scaled_display import ScaledDisplay
from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_config import model_window_caption, selected_ai_model_path
from game.structured_actions import PostInteraction, RouteInteraction
from map_data.constants import COLOR_NAMES
from notation.htn import HTNError, Record, parse
from notation.played_archive import (
    MAX_PROVENANCE_BYTES,
    canonical_played_archive_parent,
    read_played_archive,
)
from notation.replay import Replay, replay
from notation.review import choice_label, suggestions


@dataclass
class HTNReview:
    record: Record
    missions: dict | None
    through: int
    result: Replay
    item: int | None = None
    replay_rules: dict = field(default_factory=dict)

    @classmethod
    def open(cls, text, through=None, missions=None):
        return cls._from_record(parse(text), through, missions, {})

    @classmethod
    def _from_record(cls, record, through, missions, rules):
        if through is None:
            through = len(record.turns)
        result = replay(record, through_turn=through, missions=missions, **rules)
        return cls(record, missions, through, result, replay_rules=rules)

    @property
    def items(self):
        return self.record.turns[self.through - 1].items if self.through else ()

    @property
    def items_shown(self):
        return len(self.items) if self.item is None else self.item

    def seek(self, through, *, item=None):
        record = self.record
        if item is not None:
            if not 1 <= through <= len(record.turns):
                raise HTNError("Select a recorded turn before stepping through actions")
            turn = record.turns[through - 1]
            if not 0 <= item <= len(turn.items):
                raise HTNError("Action is outside the selected turn")
            # Include the header at step zero: it can end the preceding turn implicitly.
            record = replace(
                record,
                turns=record.turns[: through - 1] + (replace(turn, items=turn.items[:item]),),
            )

        # A failed replay must leave both the board and the cursor at the last good position.
        self.result = replay(
            record, through_turn=through, missions=self.missions, **self.replay_rules
        )
        self.through = through
        self.item = item


@dataclass(frozen=True)
class _OpenedHTN:
    text: str
    record: Record | None = None
    rules: dict = field(default_factory=dict)

    @classmethod
    def read(cls, path):
        path = Path(path)
        root = canonical_played_archive_parent(path)
        if root is None:
            return cls(path.read_text(encoding="utf-8-sig"))
        try:
            _, text, record, indexed, _, _ = read_played_archive(
                path, root, max_sidecar_bytes=MAX_PROVENANCE_BYTES
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise HTNError(f"Cannot verify the played-game metadata: {error}") from error
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        return cls(
            text,
            record,
            {
                "explicit_bonus_end_turn": indexed.explicit_bonus_end_turn,
                "britannia_rules_version": indexed.britannia_rules_version,
                "green_city_tribute_rules_version": indexed.green_city_tribute_rules_version,
                "favour_action_timing_version": indexed.favour_action_timing_version,
            },
        )

    def review(self, text, through, missions):
        if self.record is not None and text == self.text:
            return HTNReview._from_record(self.record, through, missions, self.rules)
        return HTNReview.open(text, through, missions)


def import_dialog():
    import tkinter as tk
    from tkinter import filedialog, ttk
    from tkinter.scrolledtext import ScrolledText

    root = tk.Tk()
    root.title("Hansa Teutonica | Import HTN")
    result = None
    missions = None
    opened = None
    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)
    ttk.Label(
        frame, text="Paste HTN setup and moves, or open a .htn file.", font=("Segoe UI", 13, "bold")
    ).pack(anchor="w")
    ttk.Label(
        frame, text="Promo markers are not yet supported. Standard starts only (no snapshots)."
    ).pack(anchor="w")
    editor = ScrolledText(frame, width=86, height=18, wrap="word", undo=True)
    editor.pack(fill="both", expand=True, pady=10)
    editor.focus_set()
    bar = ttk.Frame(frame)
    bar.pack(fill="x")
    status = ttk.Label(frame, foreground="#9e302b", wraplength=600)
    status.pack(fill="x", pady=8)

    def choose_file(extension):
        return filedialog.askopenfilename(
            parent=root, filetypes=[(extension.upper(), "*." + extension)]
        )

    def load_text():
        nonlocal opened
        try:
            path = choose_file("htn")
            if path:
                opened = _OpenedHTN.read(path)
                editor.delete("1.0", "end")
                editor.insert("1.0", opened.text)
                editor.edit_modified(False)
                status.configure(text="")
        except (OSError, ValueError) as error:
            status.configure(text=str(error))

    def load_cards():
        nonlocal missions
        try:
            path = choose_file("json")
            if path:
                cards = json.loads(Path(path).read_text(encoding="utf-8-sig"))
                if not isinstance(cards, dict):
                    raise HTNError("Expected a JSON object mapping mission IDs to cities.")
                missions = cards
                cards_button.configure(text="Mission IDs loaded")
                status.configure(text="")
        except (OSError, ValueError) as error:
            status.configure(text=str(error))

    def submit():
        nonlocal result
        try:
            number = through.get().strip()
            if number and not number.isdecimal():
                raise HTNError("Enter a turn number, or leave blank for the latest position.")
            text = editor.get("1.0", "end-1c")
            turn = int(number) if number else None
            if opened is not None and not editor.edit_modified():
                result = opened.review(text, turn, missions)
            else:
                result = HTNReview.open(text, turn, missions)
        except ValueError as error:
            status.configure(text=str(error).replace("--missions", "Mission IDs JSON"))
            return
        root.destroy()

    ttk.Button(bar, text="Open file...", command=load_text).pack(side="left")
    cards_button = ttk.Button(bar, text="Mission IDs JSON...", command=load_cards)
    cards_button.pack(side="left", padx=8)
    ttk.Label(bar, text="Through turn (blank = latest)").pack(side="left")
    through = ttk.Entry(bar, width=6)
    through.pack(side="left", padx=6)
    ttk.Button(bar, text="Review board", command=submit).pack(side="right")
    ttk.Button(bar, text="Cancel", command=root.destroy).pack(side="right", padx=6)
    root.bind("<Escape>", lambda event: root.destroy())
    root.mainloop()
    return result


INK = (46, 37, 30)
PAPER = (253, 248, 233)
GREEN = (36, 92, 76)
MUTED = (105, 84, 63)
ERROR = (160, 45, 45)
GOLD = (255, 196, 61)

MODEL_PATH = WIDE_PLAYABLE_PATH


class ReviewWindow:
    def __init__(self, review):
        self.review = review
        board = review.result.game.selected_map
        self.x = board.map_width + 810
        self.height = board.map_height
        self.display = ScaledDisplay(
            (self.x + 570, self.height), model_window_caption("Hansa Teutonica | HTN review")
        )
        self.screen = self.display.canvas
        self.title = pygame.font.Font(None, 46)
        self.font = pygame.font.Font(None, 34)
        self.small = pygame.font.Font(None, 28)
        self.model = None
        self.buttons = {}
        self.refresh()

    def refresh(self):
        self.error = ""
        self.selected = 0
        self.choices = []
        result = self.review.result
        game = result.game
        if game.game_end:
            return
        try:
            if self.model is None:
                from ai.ai_model import HansaNN

                model_path = selected_ai_model_path(MODEL_PATH)
                if not model_path.is_file():
                    raise FileNotFoundError(f"Missing {model_path}")
                # Never let a vanished file fall back to the constructor's random weights.
                model = HansaNN()
                verify_default_playable(model_path)
                model.load_model(model_path)
                self.model = model
            self.choices = [
                (group[0], choice_label(result, group[0]), score)
                for group, score in suggestions(game, self.model, 5)
            ]
        except Exception as error:
            # A missing or incompatible local checkpoint shouldn't prevent board review.
            self.error = f"AI unavailable: {error}"

    def seek(self, through, *, item=None):
        if not 0 <= through <= len(self.review.record.turns):
            return
        if (through, item) == (self.review.through, self.review.item):
            return
        try:
            self.review.seek(through, item=item)
        except HTNError as error:
            self.error = f"Still at {self.review.through}. {error}"
        else:
            self.refresh()

    def step_item(self, delta):
        count = self.review.items_shown + delta
        if self.review.through and 0 <= count <= len(self.review.items):
            self.seek(self.review.through, item=count)

    def highlight(self, index):
        game = self.review.result.game
        action = DEFAULT_ACTION_CODEC.decode(index)
        if isinstance(action, PostInteraction):
            posts = [game.post_context(action.post_slot)[1]]
        elif isinstance(action, RouteInteraction):
            posts = game.selected_map.routes[action.route_slot].posts
        else:
            return
        for post in posts:
            pygame.draw.circle(self.screen, INK, post.pos, 32, 9)
            pygame.draw.circle(self.screen, GOLD, post.pos, 30, 5)

    def text(self, value, x, y, font=None, color=INK, width=510, lines=1):
        font = font or self.font
        for row in range(lines):
            if row == lines - 1:
                line = fit_text(font, value, width)
            else:
                line = value
                while " " in line and font.size(line)[0] > width:
                    line = line.rsplit(" ", 1)[0]
                value = value[len(line) :].lstrip()
                line = fit_text(font, line, width)
            self.screen.blit(font.render(line, True, color), (x, y + row * font.get_linesize()))
            if not value:
                break

    def button(self, key, label, x, y, width, enabled=True):
        rect = pygame.Rect(x, y, width, 54)
        pygame.draw.rect(self.screen, GREEN if enabled else (184, 175, 156), rect, border_radius=8)
        text = self.font.render(label, True, PAPER)
        self.screen.blit(text, text.get_rect(center=rect.center))
        if enabled:
            self.buttons[key] = rect

    def draw(self):
        result = self.review.result
        game = result.game
        self.buttons.clear()
        redraw_window(self.screen, game, show_scoreboard=False)
        if self.choices:
            self.highlight(self.choices[self.selected][0])
        x = self.x + 30
        pygame.draw.rect(self.screen, PAPER, (self.x, 0, 570, self.height))
        self.text("HTN REVIEW   /   READ ONLY", x, 26, self.small, GREEN)
        self.button("back", "Menu", x + 382, 16, 128)
        count = len(self.review.record.turns)
        self.text(f"Recorded turns: {self.review.through} / {count}", x, 82, self.title)
        if self.review.through:
            shown = self.review.items_shown
            choice = self.review.items[shown - 1].text if shown else "Start of turn"
            self.text(f"Item {shown}/{len(self.review.items)}: {choice}", x, 116, self.small, MUTED)
        self.button("previous", "< Previous", x, 140, 166, self.review.through > 0)
        self.button("next", "Next >", x + 176, 140, 158, self.review.through < count)
        self.button(
            "last",
            "Latest",
            x + 344,
            140,
            166,
            self.review.through < count or self.review.items_shown < len(self.review.items),
        )
        active = result.seat(game.active_player)
        owner = result.seat(game.current_player_index)
        if game.game_end:
            winners = ", ".join(str(result.seat(p.order - 1)) for p in game.end_the_game())
            self.text(f"Game over  /  Winning seat(s): {winners}", x, 224)
        else:
            self.text(f"Turn {game.turn_number}   /   Seat {owner}", x, 224)
            if active != owner:
                self.text(f"Seat {active} responds", x + 252, 224, color=GREEN)
            self.text(phase_prompt(game), x, 264, self.small, MUTED, lines=2)
        self.text(
            "FINAL SCORES" if game.game_end else "SEATS   /   CURRENT POINTS",
            x,
            323,
            self.small,
            GREEN,
        )
        for i, player in enumerate(game.players):
            y = 360 + i * 39
            seat = result.seat(i)
            color = COLOR_NAMES[player.color].title()
            pygame.draw.circle(self.screen, INK, (x + 14, y + 11), 14)
            pygame.draw.circle(self.screen, player.color, (x + 14, y + 11), 11)
            self.text(f"Seat {seat}   {color}", x + 44, y)
            if seat == active and not game.game_end:
                self.text("TO ACT", x + 302, y + 2, self.small, GREEN)
            self.text(str(player.final_score if game.game_end else player.score), x + 454, y)
        y = 375 + len(game.players) * 39
        if self.choices:
            self.text("AI   /   NEXT CHOICE", x, y, self.small, GREEN)
            self.text("Q VALUE", x + 422, y, self.small, MUTED)
            for i, (_, label, score) in enumerate(self.choices):
                rect = pygame.Rect(x - 6, y + 36 + 90 * i, 522, 84)
                self.buttons[i] = rect
                selected = i == self.selected
                pygame.draw.rect(
                    self.screen, GREEN if selected else (240, 230, 208), rect, border_radius=8
                )
                color = PAPER if selected else INK
                self.text(
                    f"{i + 1}. {label}", x + 6, rect.y + 8, self.small, color, width=385, lines=3
                )
                self.text(f"{score:.1f}", x + 402, rect.y + 8, self.small, color, width=108)
            if not self.error:
                self.text(
                    "Select a choice to highlight its post or route.", x, y + 494, self.small, MUTED
                )
        elif game.game_end:
            self.text("Go back a turn to see AI suggestions.", x, y, self.font, GREEN, lines=2)
        if self.error:
            self.text(self.error, x, self.height - 170, self.small, ERROR, lines=5)
        self.text("[ / ]: step within the selected turn", x, self.height - 72, self.small, MUTED)
        self.text(
            "Left / Right: turn     Up / Down: choice     Esc: menu",
            x,
            self.height - 44,
            self.small,
            MUTED,
        )
        self.display.present()

    def run(self):
        """True returns to the menu; closing the window exits the application."""
        self.draw()
        while True:
            event = pygame.event.wait()
            if event.type not in (pygame.MOUSEMOTION, pygame.KEYUP, pygame.MOUSEBUTTONDOWN):
                command = None
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.VIDEORESIZE:
                    self.display.resize(event.size)
                elif event.type == pygame.KEYDOWN:
                    command = {
                        pygame.K_ESCAPE: "back",
                        pygame.K_LEFT: "previous",
                        pygame.K_RIGHT: "next",
                        pygame.K_HOME: "first",
                        pygame.K_END: "last",
                    }.get(event.key)
                    if event.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
                        self.step_item(-1 if event.key == pygame.K_LEFTBRACKET else 1)
                    if self.choices and event.key in (pygame.K_UP, pygame.K_DOWN):
                        delta = 1 if event.key == pygame.K_DOWN else -1
                        self.selected = (self.selected + delta) % len(self.choices)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    position = self.display.to_logical(event.pos)
                    command = next(
                        (key for key, rect in self.buttons.items() if rect.collidepoint(position)),
                        None,
                    )
                if command == "back":
                    return True
                if isinstance(command, int):
                    self.selected = command
                elif command is not None:
                    self.seek(
                        {
                            "first": 0,
                            "previous": self.review.through - 1,
                            "next": self.review.through + 1,
                            "last": len(self.review.record.turns),
                        }[command]
                    )
                self.draw()
