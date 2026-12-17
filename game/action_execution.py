from game.action_resolvers import (
    resolve_ability_interaction,
    resolve_additional_office_marker,
    resolve_bonus_marker_interaction,
    resolve_city_interaction,
    resolve_control_interaction,
    resolve_income_interaction,
    resolve_player_interaction,
    resolve_post_interaction,
    resolve_replacement_marker,
    resolve_route_interaction,
    resolve_tile_interaction,
)
from game.action_schema import (
    ADDITIONAL_TRADING_POST_SLOT,
    BONUS_MARKER_TYPES,
    EXCHANGED_BONUS_MARKER_START,
)
from game.game_actions import select_optional_displaced_shape
from game.turn_state import TurnPhase
from game.structured_actions import (
    AbilityInteraction,
    BonusMarkerInteraction,
    CityInteraction,
    ControlInteraction,
    IncomeInteraction,
    PieceShape,
    PlayerInteraction,
    PostInteraction,
    RouteInteraction,
    SupplyInteraction,
    TileInteraction,
)


def execute_action(game, action, *, block_payment=None):
    """Execute one already-validated structured interaction directly."""
    if isinstance(action, PostInteraction):
        shape = "circle" if action.shape is PieceShape.MERCHANT else "square"
        resolve_post_interaction(game, action.post_slot, shape, block_payment=block_payment)
    elif isinstance(action, RouteInteraction):
        if game.turn_phase == TurnPhase.REPLACE_BONUS_MARKERS:
            resolve_replacement_marker(game, action.route_slot)
        else:
            resolve_route_interaction(game, action.route_slot, action.interaction_slot)
    elif isinstance(action, IncomeInteraction):
        resolve_income_interaction(game, action.merchant_count)
    elif isinstance(action, BonusMarkerInteraction):
        if action.marker_slot == ADDITIONAL_TRADING_POST_SLOT:
            if game.waiting_for_bm_exchange_bm:
                resolve_bonus_marker_interaction(game, action.marker_slot)
            else:
                resolve_additional_office_marker(game)
        else:
            marker_type_slot = action.marker_slot
            if marker_type_slot >= EXCHANGED_BONUS_MARKER_START:
                marker_type_slot = (marker_type_slot - EXCHANGED_BONUS_MARKER_START) % len(
                    BONUS_MARKER_TYPES
                )
            resolve_bonus_marker_interaction(game, marker_type_slot)
    elif isinstance(action, TileInteraction):
        resolve_tile_interaction(game, action.tile_slot)
    elif isinstance(action, PlayerInteraction):
        resolve_player_interaction(game, action.player_slot)
    elif isinstance(action, CityInteraction):
        resolve_city_interaction(game, action)
    elif isinstance(action, AbilityInteraction):
        resolve_ability_interaction(game, action.ability_slot)
    elif isinstance(action, SupplyInteraction):
        select_optional_displaced_shape(game)
    elif isinstance(action, ControlInteraction):
        resolve_control_interaction(game)
    else:
        raise TypeError(f"Unsupported structured action: {action!r}")

    game.complete_deferred_game_end_if_ready()
    # TurnPhase is the authority for whether this interaction completed every
    # required follow-up; subtype-specific workflow flags stay inside resolvers.
    game.switch_player_if_needed()
