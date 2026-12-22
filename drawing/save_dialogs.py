"""Native file pickers for Hansa saves and exports."""

from __future__ import annotations

import os
from pathlib import Path

from game.persistence import SAVE_EXTENSION, default_save_directory, suggested_save_name


def _dialog_root():
    import tkinter

    root = tkinter.Tk()
    root.withdraw()
    return root


def _initial_directory() -> Path:
    directory = default_save_directory()
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return Path.home()
    return directory


def _initial_save_directory() -> Path:
    project = Path(__file__).resolve().parents[1]
    directory = project / "saves"
    try:
        if (project / ".git").exists():
            directory.mkdir(exist_ok=True)
            if os.access(directory, os.W_OK):
                return directory
    except OSError:
        pass
    return _initial_directory()


def choose_save_file(game) -> Path | None:
    from tkinter import filedialog

    directory = _initial_save_directory()
    root = _dialog_root()
    try:
        filename = filedialog.asksaveasfilename(
            parent=root,
            title="Save Hansa Game",
            initialdir=directory,
            initialfile=suggested_save_name(game),
            defaultextension=SAVE_EXTENSION,
            filetypes=(("Hansa saved games", f"*{SAVE_EXTENSION}"),),
        )
    finally:
        root.destroy()
    return Path(filename) if filename else None


def choose_htn_file() -> Path | None:
    from tkinter import filedialog

    root = _dialog_root()
    try:
        filename = filedialog.asksaveasfilename(
            parent=root,
            title="Export Completed Game as HTN",
            initialdir=_initial_directory(),
            initialfile="game.htn",
            defaultextension=".htn",
            filetypes=(("Hansa Teutonica Notation", "*.htn"),),
        )
    finally:
        root.destroy()
    return Path(filename) if filename else None


def choose_load_file() -> Path | None:
    from tkinter import filedialog

    directory = _initial_directory()
    root = _dialog_root()
    try:
        filename = filedialog.askopenfilename(
            parent=root,
            title="Load Hansa Game",
            initialdir=directory,
            filetypes=(("Hansa saved games", f"*{SAVE_EXTENSION}"),),
        )
    finally:
        root.destroy()
    return Path(filename) if filename else None


def choose_practice_stage(stages) -> str | None:
    """Ask which stage this position represents without inferring it from private state."""
    from tkinter import StringVar, simpledialog, ttk

    class StageDialog(simpledialog.Dialog):
        def body(self, parent):
            ttk.Label(parent, text="Choose the stage of this practice position.").pack(
                padx=12, pady=8
            )
            self.stage = StringVar(parent)
            choices = ttk.Combobox(parent, textvariable=self.stage, values=stages, state="readonly")
            choices.pack(padx=12, pady=(0, 8))
            return choices

        def validate(self):
            return self.stage.get() in stages

        def apply(self):
            self.result = self.stage.get()

    root = _dialog_root()
    try:
        return StageDialog(root, title="Use for training").result
    finally:
        root.destroy()


def choose_analysis_folder() -> Path | None:
    from tkinter import filedialog

    root = _dialog_root()
    try:
        directory = filedialog.askdirectory(
            parent=root,
            title="Choose the Game Analysis folder",
            mustexist=True,
        )
    finally:
        root.destroy()
    return Path(directory) if directory else None


def choose_analysis_file() -> Path | None:
    """Select one original HTN recording without changing or exporting it."""
    from tkinter import filedialog

    root = _dialog_root()
    try:
        filename = filedialog.askopenfilename(
            parent=root,
            title="Open a completed HTN recording",
            filetypes=(("Hansa Teutonica Notation", "*.htn"),),
        )
    finally:
        root.destroy()
    return Path(filename) if filename else None
