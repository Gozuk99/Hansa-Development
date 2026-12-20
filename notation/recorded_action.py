"""Desktop history preserves AI indexes and separately records exact Income choices."""

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import ACTION_SPACE_SIZE
from game.structured_actions import ControlInteraction


GREEN_CITY_SKIP_INDEX = DEFAULT_ACTION_CODEC.encode(ControlInteraction(0))


def is_recorded_green_city_skip(game, event):
    return type(event) is int and event == GREEN_CITY_SKIP_INDEX and game.green_city_bonus_active


def exact_income_counts(event):
    """Read a tagged exact Income event from a trusted save or its JSON sidecar."""
    if (
        isinstance(event, (tuple, list))
        and len(event) == 3
        and event[0] in ("income", "income-hold")
        and all(type(count) is int and 0 <= count <= 50 for count in event[1:])
        and any(event[1:])
    ):
        return tuple(event[1:])
    return None


def valid_recorded_action(event, *, allow_exact):
    return (type(event) is int and 0 <= event < ACTION_SPACE_SIZE) or (
        allow_exact and exact_income_counts(event) is not None
    )


def apply_recorded_action(game, event):
    if is_recorded_green_city_skip(game, event):
        game.decline_green_city_bonus()
        return
    counts = exact_income_counts(event)
    if counts is None:
        game.apply_ai_action(event)
    else:
        game.apply_exact_income(*counts, hold_turn=event[0] == "income-hold")
