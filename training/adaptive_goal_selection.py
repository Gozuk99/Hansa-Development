"""Shared coach candidate admission rules for teacher and learned selection."""

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.adaptive_goals import own_mission_gain
from game.structured_actions import RouteInteraction


def late_adaptive_candidates(game, candidates, progress):
    """Retain the late-window teacher gate for each choice the head can select.

    Preserve the existing decision to defer if the best strategic candidate
    is not late-relevant; never admit unrelated alternatives merely because
    the first candidate passed that decision.
    """

    def relevant(item):
        if item.kind == "ActionTile" or (item.kind == "Prestige" and item.ready):
            return True
        if item.kind != "Office" or item.claim_index is None:
            return False
        action = CODEC.decode(item.claim_index)
        if not isinstance(action, RouteInteraction) or action.interaction_slot not in (1, 2):
            return False
        city = game.selected_map.routes[action.route_slot].cities[action.interaction_slot - 1]
        return progress.get(city, 0) > 0.1 or (
            item.ready and own_mission_gain(game, game.current_player, city) >= 5
        )

    if not candidates or not relevant(candidates[0]):
        return ()
    return tuple(item for item in candidates if relevant(item))
