"""Public, bounded comparison of an extra-action tile and its two marker costs."""

from math import isfinite

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_PAYMENT_TYPES, TILE_SLOT_BY_TYPE
from game.structured_actions import BonusMarkerInteraction, TileInteraction
from game.turn_state import TurnPhase

ACTION_TILE = CODEC.encode(TileInteraction(TILE_SLOT_BY_TYPE["+1Action"]))


def marker_action_opportunity(game, marker_type, horizon):
    """Conservative replacement-action estimate, not an actual reward.

    Action grants have a known size; other unused markers retain option value.
    A Place Adjacent marker close to an East–West connection is worth preserving.
    """
    player = game.current_player
    if marker_type == "4Actions":
        return 4.0
    if marker_type == "3Actions":
        return 3.0
    if marker_type == "UpgradeAbility":
        return max(2.0, horizon - 1.0) if player.actions == 2 else 2.0
    if marker_type == "ExchangeBonusMarker":
        return 3.0
    if marker_type == "Move3":
        return 2.0
    if marker_type == "PlaceAdjacent":
        from game.east_west_planning import one_gap_cities

        return 5.0 if one_gap_cities(game, player) else 2.0
    if marker_type == "SwapOffice":
        return 1.5 if any(c.has_office_owned_by(player) for c in game.selected_map.cities) else 1.0
    return 1.5


def action_tile_savings(game, legal, horizon):
    """Extra actions remaining after paying two known held markers.

    A purchase forfeits the current turn. Its estimated cost is included in the
    goal's cost separately. Do not count a future action near a visible ending.
    """
    if game.turn_phase is not TurnPhase.ACTIONS or ACTION_TILE not in legal or horizon <= 1:
        return 0.0
    costs = sorted(
        marker_action_opportunity(game, marker.type, horizon)
        for marker in game.current_player.bonus_markers
    )
    if len(costs) < 2:
        return 0.0
    return max(0.0, horizon - 1 - costs[0] - costs[1])


def choose_action_tile_payment(game, legal, q, horizon):
    """Prefer the least costly available distinct payment for the selected tile."""
    if (
        game.turn_phase is not TurnPhase.BUY_TILE_PAYMENT
        or game.tile_to_buy != "+1Action"
        or not all(isfinite(q[index]) for index in legal)
    ):
        return None
    options = []
    for index in legal:
        action = CODEC.decode(index)
        if isinstance(action, BonusMarkerInteraction) and 0 <= action.marker_slot < len(
            BONUS_MARKER_PAYMENT_TYPES
        ):
            kind = BONUS_MARKER_PAYMENT_TYPES[action.marker_slot]
            options.append((marker_action_opportunity(game, kind, horizon), -q[index], index))
    return min(options)[-1] if options else None
