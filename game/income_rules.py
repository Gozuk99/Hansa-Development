"""Bank C takes all General Stock; explicitly recorded legacy choices can replay."""

from contextlib import contextmanager
from contextvars import ContextVar

from game.action_schema import INCOME
from game.turn_state import TurnPhase
from map_data.constants import UPGRADE_MAX_VALUES


_LEGACY_REPLAY_GAME = ContextVar("legacy_bank_all_income_replay_game", default=None)


def legacy_bank_all_replay_enabled(game):
    return _LEGACY_REPLAY_GAME.get() is game


def legacy_bank_all_replay_player_enabled(player):
    game = _LEGACY_REPLAY_GAME.get()
    return game is not None and game.current_player is player


def legacy_partial_bank_all_index(game, index):
    """Recognize an indexed partial C Income formerly legal in a recording."""
    if (
        type(index) is not int
        or not INCOME.is_assigned(index)
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.current_player.bank != UPGRADE_MAX_VALUES["bank"]
    ):
        return False
    player = game.current_player
    merchants = index - INCOME.start
    return merchants < player.general_stock_circles and (
        merchants > 0 or player.general_stock_squares > 0
    )


@contextmanager
def replay_legacy_bank_all_income(game):
    """Temporarily preserve a recorded historical quantity; never a live rule."""
    token = _LEGACY_REPLAY_GAME.set(game)
    try:
        yield
    finally:
        _LEGACY_REPLAY_GAME.reset(token)
