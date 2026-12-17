"""Translate public Emperor's Favour choices without changing the game."""

from game.structured_actions import BonusMarkerInteraction, IncomeInteraction, TileInteraction
from game.turn_state import TurnPhase
from notation.htn import HTNError
from notation.setup import MARKERS, TILES

_TILE_CODES = {tile: code for code, tile in TILES.items()}
_MARKER_CODES = {marker: code for code, marker in MARKERS.items()}


def set_initial_favours(game, display):
    """Use the public tile order recorded before any moves, never infer it."""
    if (
        not game.use_emperors_favour
        or len(display) != len(game.players)
        or any(tile not in _TILE_CODES for tile in display)
        or len(set(display)) != len(display)
    ):
        raise HTNError("Invalid recorded Emperor's Favour display")
    game.tile_pool = list(display)


class FavourChoices:
    def __init__(self, game, marker_color):
        self.marker_color = marker_color
        self.header = None
        if game.use_emperors_favour:
            display = " ".join(_TILE_CODES[tile] for tile in game.tile_pool)
            self.header = f'[Favours "{display}"]'

    def before_action(self, game, action):
        """Return a recorded response, prior tile count, or None for a non-Favour action."""
        if game.pending_income_favour_owner is not None:
            if not isinstance(action, TileInteraction) or action.tile_slot not in (0, 1, 2):
                raise HTNError("Unsupported Emperor's Favour income reply")
            seat = game.pending_income_favour_owner.order
            return f"({seat}: IT{'tm-'[action.tile_slot]})"
        if isinstance(action, TileInteraction) or (
            game.waiting_for_buy_tile_with_bm and isinstance(action, BonusMarkerInteraction)
        ):
            return len(game.current_player.tiles)
        holder = game.OneIncomeIfOthersIncomeOwner
        if (
            holder is not None
            and holder is not game.current_player
            and isinstance(action, IncomeInteraction)
            and game.turn_phase == TurnPhase.ACTIONS
            and not (holder.general_stock_squares or holder.general_stock_circles)
        ):
            raise HTNError("HTN needs an Income Favour reply that the engine did not offer")
        return None

    def after_action(self, game, actor, choice):
        if isinstance(choice, str):
            return choice
        if len(actor.tiles) == choice and game.waiting_for_buy_tile_with_bm:
            return ""
        if len(actor.tiles) != choice + 1 or len(actor.used_bonus_markers) < 2:
            raise HTNError("Could not confirm Emperor's Favour purchase and payment")
        codes = sorted(
            _MARKER_CODES[marker.type] + self.marker_color(marker)
            for marker in actor.used_bonus_markers[-2:]
        )
        return f"F {_TILE_CODES[actor.tiles[-1]]}[{','.join(codes)}]"


def favour_state(game):
    """The public state needed to verify each tile and reply on replay."""
    owner = game.pending_income_favour_owner
    return (
        tuple(game.tile_pool),
        tuple(tuple(player.tiles) for player in game.players),
        owner.order if owner is not None else None,
    )
