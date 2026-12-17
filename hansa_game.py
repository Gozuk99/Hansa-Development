"""Primary interactive entry point for Hansa Teutonica."""


def main() -> int:
    import pygame

    pygame.init()
    try:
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
    raise SystemExit(main())
