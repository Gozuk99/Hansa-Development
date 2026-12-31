"""Engine-proved full-route opening positions with unchanged starting abilities."""

from copy import deepcopy
from dataclasses import dataclass
from random import Random

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_execution import execute_action
from game.loaded_state_validation import validate_loaded_game
from game.invariants import GameInvariantError
from game.structured_actions import RouteInteraction
from game.turn_state import TurnPhase
from training.targeted_state_generator import StateGenerationError, _route_shapes
from training.upgrade_demonstrations import ABILITIES, track_index


@dataclass(frozen=True)
class PreparedOpeningGoal:
    actor: int
    route_slot: int
    action_index: int
    benefit: str


def _set_first_turn(game, actor):
    """Only for a disposable legality proof; never change the saved opening."""
    for player in game.players:
        player.actions_remaining = 0
    game.current_player_index = game.active_player = actor
    game.current_player = game.players[actor]
    game.turn_number = actor + 1
    game.current_player.start_turn()
    if game.map_num == 3:
        game.current_player.refresh_map3_priv_actions(game)


def _take_unlocked(player, shape):
    # Preserve enough personal supply for actual placement/displacement choices.
    for attr in (f"general_stock_{shape}s", f"personal_supply_{shape}s"):
        if getattr(player, attr):
            setattr(player, attr, getattr(player, attr) - 1)
            return
    raise StateGenerationError("Prepared opening exhausted unlocked pieces")


def _fill(game, actor, route_slot, shapes):
    player = game.players[actor]
    for post, shape in zip(game.selected_map.routes[route_slot].posts, shapes, strict=True):
        if post.is_owned() or post.required_shape not in (None, shape):
            raise StateGenerationError("Prepared opening post is already owned or wrong shape")
        _take_unlocked(player, shape)
        post.claim(player, shape)


def _benefits(game, actor):
    p = game.players[actor]
    return {
        **{name: track_index(p, name) for name in ABILITIES},
        "Office": sum(o.controller is p for c in game.selected_map.cities for o in c.offices),
        "BonusMarker": len(p.bonus_markers) + len(p.used_bonus_markers),
    }


def goal_is_useful(game, goal):
    """Verify the named benefit actually happens now, without altering live play."""
    if (
        goal.benefit not in (*ABILITIES, "Office", "BonusMarker")
        or not 0 <= goal.route_slot < len(game.selected_map.routes)
        or game.active_player != goal.actor
        or game.turn_phase is not TurnPhase.ACTIONS
    ):
        return False
    action = DEFAULT_ACTION_CODEC.decode(goal.action_index)
    if not isinstance(action, RouteInteraction) or action.route_slot != goal.route_slot:
        return False
    if action not in game.get_legal_actions():
        return False
    trial = deepcopy(game)
    before = _benefits(trial, goal.actor)
    execute_action(trial, action)
    return (
        trial.players[goal.actor].paid_actions_spent_this_turn
        == game.players[goal.actor].paid_actions_spent_this_turn + 1
        and _benefits(trial, goal.actor)[goal.benefit] > before[goal.benefit]
    )


def _candidate_goals(game, excluded, rng):
    """Only eligible claims, without inventing regional permission or offices."""
    buckets = {}
    for i, route in enumerate(game.selected_map.routes):
        # No player owns a regional privilege office at this opening.
        if i in excluded or route.region is not None:
            continue
        if route.bonus_marker is not None:
            buckets.setdefault("BonusMarker", []).append((i, RouteInteraction(i, 0), None))
        if (
            route.permanent_bonus_marker is not None
            and route.permanent_bonus_marker.type == "+1Priv"
        ):
            buckets.setdefault("Privilege", []).append((i, RouteInteraction(i, 0), None))
        for endpoint, city in enumerate(route.cities):
            for choice, ability in enumerate(city.upgrade_city_type):
                if ability in ABILITIES and choice < 2:
                    buckets.setdefault(ability, []).append(
                        (i, RouteInteraction(i, 3 + 2 * endpoint + choice), None)
                    )
            if city.has_empty_office():
                shape = city.get_next_open_office_shape()
                if shape in ("square", "circle"):
                    buckets.setdefault("Office", []).append(
                        (i, RouteInteraction(i, 1 + endpoint), shape)
                    )
    kinds = list(buckets)
    rng.shuffle(kinds)
    # Randomize goal categories first, so numerous office routes don't drown upgrades.
    for benefit in kinds:
        rng.shuffle(buckets[benefit])
        for i, action, required_shape in buckets[benefit]:
            yield benefit, i, action, required_shape


def prepare_opening(game):
    """Fill one distinct useful route per seat using only unlocked original stock."""
    if (
        game.turn_number != 1
        or game.round_number != 1
        or game.current_player_index != 0
        or any(post.is_owned() for route in game.selected_map.routes for post in route.posts)
        or any(
            office.controller is not None for c in game.selected_map.cities for office in c.offices
        )
    ):
        raise StateGenerationError("Prepared opening requires a genuine empty starting game")
    rng = Random(game.seed + 3_761_029)
    chosen = {}
    order = list(range(len(game.players)))
    rng.shuffle(order)
    for actor in order:
        player = game.players[actor]
        remaining = {
            shape: getattr(player, f"personal_supply_{shape}s")
            + getattr(player, f"general_stock_{shape}s")
            for shape in ("square", "circle")
        }
        for benefit, slot, action, required in _candidate_goals(
            game, {g.route_slot for g in chosen.values()}, rng
        ):
            shapes = _route_shapes(game.selected_map.routes[slot], remaining, required, rng)
            if shapes is None:
                continue
            trial = deepcopy(game)
            _set_first_turn(trial, actor)
            if not trial.check_brown_blue_priv(trial.selected_map.routes[slot]):
                continue
            _fill(trial, actor, slot, shapes)
            goal = PreparedOpeningGoal(actor, slot, DEFAULT_ACTION_CODEC.encode(action), benefit)
            if not goal_is_useful(trial, goal):
                continue
            _fill(game, actor, slot, shapes)
            chosen[actor] = goal
            break
        else:
            raise StateGenerationError(
                f"No distinct useful full route for opening seat {actor + 1}"
            )
    goals = tuple(chosen[i] for i in range(len(game.players)))
    try:
        validate_prepared_start(game, goals)
    except GameInvariantError as error:
        # A generated-invalid board is recoverable with an independent seed;
        # do not suppress unrelated programming or engine errors.
        raise StateGenerationError(f"Invalid generated prepared opening: {error}") from error
    return goals


def validate_prepared_start(game, goals):
    """Verify the final saved position and all designated claims before playing."""
    if (
        game.turn_number != 1
        or game.round_number != 1
        or game.current_player_index != 0
        or game.turn_phase is not TurnPhase.ACTIONS
        or tuple(goal.actor for goal in goals) != tuple(range(len(game.players)))
        or len({goal.route_slot for goal in goals}) != len(game.players)
        or any(
            office.controller is not None
            for city in game.selected_map.cities
            for office in city.offices
        )
    ):
        raise StateGenerationError("Invalid prepared opening start or roster")
    validate_loaded_game(game)
    occupied = {i for i, route in enumerate(game.selected_map.routes) if route.has_tradesmen()}
    if occupied != {goal.route_slot for goal in goals}:
        raise StateGenerationError("Prepared opening contains unexpected occupied routes")
    for goal in goals:
        route = game.selected_map.routes[goal.route_slot]
        if route.region is not None or not route.is_controlled_by(game.players[goal.actor]):
            raise StateGenerationError("Prepared opening route is not fully and legally owned")
        trial = deepcopy(game)
        _set_first_turn(trial, goal.actor)
        if not goal_is_useful(trial, goal):
            raise StateGenerationError("Prepared opening goal became illegal after assignment")


def prepared_opening_choice_records(goals, decisions):
    """Persist actual first choices separately from forced demonstration choices."""
    by_actor = {goal.actor: goal for goal in goals}
    records = []
    for decision in decisions:
        if (
            not getattr(decision, "prepared_opening_first_choice", False)
            or getattr(decision, "route_planned", False)
            or getattr(decision, "adaptive_goal_source", None)
        ):
            continue
        goal = by_actor[decision.acting_player_index]
        selected = DEFAULT_ACTION_CODEC.decode(decision.action_index)
        records.append(
            {
                "seat": goal.actor + 1,
                "goal": goal.benefit,
                "route": goal.route_slot,
                "designated_action": goal.action_index,
                "designated_legal": bool(decision.legal_action_mask[goal.action_index]),
                "selected_action": decision.action_index,
                "selected_type": type(selected).__name__,
                "rank": decision.model_rank,
                "forced": decision.prepared_opening_forced_claim,
                "beneficial_designated_claim": decision.prepared_opening_designated_claim,
            }
        )
    return records
