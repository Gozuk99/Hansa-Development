"""Optional exact desktop action history carried inside a trusted game save."""

from game.action_schema import (
    action_schema_metadata,
    validate_action_schema_metadata,
    validate_action_trace_schema,
)
from game.game_runner import (
    FAVOUR_ACTION_TIMING_VERSION,
    clear_favour_replay_timing,
    create_headless_game,
    set_favour_replay_timing,
)
from notation.export_base import _public_outcome
from notation.export_favours import set_initial_favours
from notation.recorded_action import apply_recorded_action, valid_recorded_action

_MAX_ACTIONS = 20_000


def _setup(game):
    return (game.map_num, len(game.players), game.seed, game.use_emperors_favour)


def capture_recording(
    game, actions, initial_favours, *, favour_action_timing_version=FAVOUR_ACTION_TIMING_VERSION
):
    result = {
        "version": 1 if all(type(event) is int for event in actions) else 2,
        "setup": _setup(game),
        "explicit_bonus_end_turn": getattr(game, "explicit_bonus_end_turn", False),
        "britannia_rules_version": getattr(game, "britannia_rules_version", 0),
        "green_city_tribute_rules_version": getattr(game, "green_city_tribute_rules_version", 0),
        "action_trace": tuple(actions),
        "initial_favours": initial_favours,
        **action_schema_metadata(),
    }
    if game.use_emperors_favour:
        result["favour_action_timing_version"] = favour_action_timing_version
    return result


def restore_recording(game, saved):
    """Disable only export if the optional log cannot replay the trusted save."""
    if (
        not isinstance(saved, dict)
        or type(saved.get("version")) is not int
        or saved["version"] not in (1, 2)
    ):
        return None
    explicit_end = saved.get("explicit_bonus_end_turn", False)
    britannia_version = saved.get("britannia_rules_version", 0)
    if (
        type(britannia_version) is not int
        or britannia_version not in (0, 1)
        or britannia_version != getattr(game, "britannia_rules_version", 0)
    ):
        return None
    green_city_version = saved.get("green_city_tribute_rules_version", 0)
    if (
        type(green_city_version) is not int
        or green_city_version not in (0, 1, 2)
        or green_city_version != getattr(game, "green_city_tribute_rules_version", 0)
    ):
        return None
    if type(explicit_end) is not bool or explicit_end != getattr(
        game, "explicit_bonus_end_turn", False
    ):
        return None
    favour_timing = saved.get("favour_action_timing_version", 0)
    if type(favour_timing) is not int or favour_timing not in (0, 1, FAVOUR_ACTION_TIMING_VERSION):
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
        or any(
            not valid_recorded_action(event, allow_exact=saved["version"] == 2) for event in actions
        )
    ):
        return None
    favours = saved.get("initial_favours")
    if game.use_emperors_favour != isinstance(favours, tuple):
        return None
    if not game.use_emperors_favour and favours is not None:
        return None

    try:
        validate_action_schema_metadata(saved, "Desktop HTN recording")
        validate_action_trace_schema(saved, actions, "Desktop HTN recording")
        replayed = create_headless_game(
            game.map_num,
            len(game.players),
            game.seed,
            use_emperors_favour=game.use_emperors_favour,
            explicit_bonus_end_turn=explicit_end,
            britannia_rules_version=britannia_version,
            green_city_tribute_rules_version=green_city_version,
        )
        if favours is not None:
            set_initial_favours(replayed, favours)
            set_favour_replay_timing(replayed, favour_timing)
        for event in actions:
            apply_recorded_action(replayed, event)
        clear_favour_replay_timing(replayed)
        if (
            replayed.game_end != game.game_end
            or replayed.round_number != game.round_number
            or replayed.rng.getstate() != game.rng.getstate()
            or replayed.tile_to_buy != game.tile_to_buy
            or getattr(replayed.first_bm_to_spend_on_tile, "type", None)
            != getattr(game.first_bm_to_spend_on_tile, "type", None)
            or _public_outcome(replayed) != _public_outcome(game)
            or tuple(replayed.ai_action_mask()) != tuple(game.ai_action_mask())
        ):
            return None
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None
    return list(actions), favours
