"""Primary interactive entry point for Hansa Teutonica."""

import argparse
from pathlib import Path
import sys


def main(argv=()) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--inspect-save", type=Path, help="Open one trusted .hansa file read-only"
    )
    selection.add_argument(
        "--model", type=Path, help="Trusted playable .pth for games and HTN review"
    )
    args = parser.parse_args(argv)

    from game.game_config import GameConfiguration, ai_model_path, use_ai_model

    with use_ai_model(args.model):
        if args.model is not None:
            try:
                # Check explicit selections even for an all-human game or review.
                model = GameConfiguration._load_ai_model()
                print(
                    f"Selected AI model: {ai_model_path()} "
                    f"(owner {model.owner_input_version}, posts {model.post_symmetry_version}, width {model.hidden_width_version})"
                )
                del model
            except ValueError as error:
                parser.error(str(error))
        return _run(args, parser)


def _run(args, parser):
    import pygame

    pygame.init()
    try:
        if args.inspect_save is not None:
            from drawing.saved_board import show_saved_board
            from game.persistence import SAVE_EXTENSION, load_game

            source = args.inspect_save
            if (
                source.suffix.lower() != SAVE_EXTENSION
                or source.is_symlink()
                or not source.is_file()
            ):
                parser.error("Choose one trusted .hansa file")
            try:
                game = load_game(source, restore_ai_model=False, allow_legacy_terminal_review=True)
            except (OSError, ValueError) as error:
                parser.exit(1, f"Could not inspect save: {error}\n")
            show_saved_board(game)
            return 0
        from drawing.game_window import GameWindow
        from drawing.htn_review import HTNReview, ReviewWindow
        from drawing.new_game_menu import FreshGame, run_new_game_menu
        from game.game_info import Game

        while True:
            selection = run_new_game_menu()
            if selection is None:
                return 0
            if isinstance(selection, HTNReview):
                if ReviewWindow(selection).run():
                    continue
                return 0
            if isinstance(selection, FreshGame):
                window = GameWindow(
                    selection.game, record_htn=selection.record_htn, fresh_game=True
                )
            else:
                game = selection if isinstance(selection, Game) else selection.create_game()
                window = GameWindow(game)
            window.run()
            return 0
    finally:
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
