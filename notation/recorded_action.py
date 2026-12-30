"""Desktop history preserves AI indexes and separately records exact Income choices."""

from game.action_schema import ACTION_SPACE_SIZE
from game.income_rules import replay_legacy_bank_all_income
from game.game_info import (
    GREEN_CITY_SKIP_INDEX as GREEN_CITY_SKIP_INDEX,
    apply_replay_action,
    is_recorded_green_city_skip as is_recorded_green_city_skip,
)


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
    counts = exact_income_counts(event)
    if counts is None:
        apply_replay_action(game, event)
    else:
        with replay_legacy_bank_all_income(game):
            game.apply_exact_income(*counts, hold_turn=event[0] == "income-hold")
