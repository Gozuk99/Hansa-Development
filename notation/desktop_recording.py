"""Optional exact desktop action history carried inside a trusted game save."""

from game.action_schema import (
    ACTION_SPACE_SIZE,
    action_schema_metadata,
    validate_action_schema_metadata,
)
from game.game_runner import create_headless_game
from notation.export_base import _public_outcome
from notation.export_favours import set_initial_favours

_VERSION = 1
_MAX_ACTIONS = 20_000


def _setup(game):
    return (game.map_num, len(game.players), game.seed, game.use_emperors_favour)


def capture_recording(game, actions, initial_favours):
    return {
        "version": _VERSION,
        "setup": _setup(game),
        "action_trace": tuple(actions),
        "initial_favours": initial_favours,
        **action_schema_metadata(),
    }


def restore_recording(game, saved):
    """Disable only export if the optional log cannot replay the trusted save."""
    if (
        not isinstance(saved, dict)
        or type(saved.get("version")) is not int
        or saved["version"] != _VERSION
    ):
        return None
    configuration = getattr(game, "configuration", None)
    if (
        saved.get("setup") != _setup(game)
        or type(game.seed) is not int
        or game.use_mission_cards
        or configuration is not None
        and (
            configuration.use_promo_markers
            or configuration.randomize_starting_bonus_marker_locations
        )
    ):
        return None
    actions = saved.get("action_trace")
    if (
        not isinstance(actions, tuple)
        or len(actions) > _MAX_ACTIONS
        or any(type(index) is not int or not 0 <= index < ACTION_SPACE_SIZE for index in actions)
    ):
        return None
    favours = saved.get("initial_favours")
    if game.use_emperors_favour != isinstance(favours, tuple):
        return None
    if not game.use_emperors_favour and favours is not None:
        return None

    try:
        validate_action_schema_metadata(saved, "Desktop HTN recording")
        replayed = create_headless_game(
            game.map_num, len(game.players), game.seed, use_emperors_favour=game.use_emperors_favour
        )
        if favours is not None:
            set_initial_favours(replayed, favours)
        for index in actions:
            replayed.apply_ai_action(index)
        if (
            replayed.game_end != game.game_end
            or replayed.round_number != game.round_number
            or replayed.rng.getstate() != game.rng.getstate()
            or _public_outcome(replayed) != _public_outcome(game)
            or tuple(replayed.ai_action_mask()) != tuple(game.ai_action_mask())
        ):
            return None
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None
    return list(actions), favours
