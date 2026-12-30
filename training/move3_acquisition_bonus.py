"""Credit only observed acquisitions of ordinary Move3 markers.

The first Move3 and replacement Move3 have the same physical marker semantics.
Never inspect a hidden replacement type or infer provenance from a route slot.
"""

from training.development_rewards import remaining_development_fraction
from game.structured_actions import RouteInteraction
from game.turn_state import TurnPhase

MOVE3_ACQUISITION_BONUS = 50.0


def capture_move3_acquisition(game, action, phase, actor, *, fraction=None):
    """Snapshot only an actual visible marker on the route about to be claimed."""
    if not isinstance(action, RouteInteraction) or phase not in (
        TurnPhase.ACTIONS,
        TurnPhase.PLACE_ADJACENT_ROUTE,
    ):
        return None
    route = game.selected_map.routes[action.route_slot]
    marker = route.bonus_marker
    if (
        marker is None
        or marker.type != "Move3"
        or marker.owner is not None
        or not route.is_controlled_by(actor)
    ):
        return None
    return route, marker, remaining_development_fraction(game) if fraction is None else fraction


def move3_acquisition_reward(game, actor, receipt, *, action_was_spent):
    """Reward only the exact marker that moved from the route to the claimant."""
    if (
        receipt is None
        or not action_was_spent
        or game.game_end
        or game.game_end_pending_immediate_resolution
    ):
        return 0.0
    route, marker, fraction = receipt
    if (
        route.bonus_marker is not None
        or marker.owner is not actor
        or not any(held is marker for held in actor.bonus_markers)
    ):
        return 0.0
    return MOVE3_ACQUISITION_BONUS * fraction
