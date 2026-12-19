"""Opt-in sequence credit for the first early route upgrade of each winning seat."""

from dataclasses import dataclass, replace

from game.action_schema import ROUTE_OUTCOME_SLOT_START
from game.structured_actions import RouteInteraction
from game.turn_state import TurnPhase
from map_data.constants import UPGRADE_MAX_VALUES

MAX_OPENING_UPGRADE_BONUS = 25
OPENING_UPGRADE_ROUNDS = 3


@dataclass(frozen=True)
class OpeningUpgrade:
    seat: int
    round: int
    route: str
    ability: str
    before: int | str


def opening_upgrade_attempt(game, action):
    """Capture the selected track before executing a normal paid route claim."""
    if (
        game.round_number > OPENING_UPGRADE_ROUNDS
        or game.turn_phase is not TurnPhase.ACTIONS
        or not isinstance(action, RouteInteraction)
        or not ROUTE_OUTCOME_SLOT_START <= action.interaction_slot <= 6
    ):
        return None
    route = game.selected_map.routes[action.route_slot]
    endpoint, choice = divmod(action.interaction_slot - ROUTE_OUTCOME_SLOT_START, 2)
    upgrades = route.cities[endpoint].upgrade_city_type
    if choice >= len(upgrades):
        return None
    ability = upgrades[choice].lower()
    if ability not in UPGRADE_MAX_VALUES:
        return None
    return OpeningUpgrade(
        game.current_player_index,
        game.round_number,
        " to ".join(city.name for city in route.cities),
        ability,
        getattr(game.current_player, ability),
    )


def opening_upgrade_succeeded(attempt, player):
    """Reject claims that did not change the ability or reached its cap."""
    after = getattr(player, attempt.ability)
    return after != attempt.before and after != UPGRADE_MAX_VALUES[attempt.ability]


def credit_opening_upgrades(decisions, events, winners, bonus):
    """Add the small reward to the actual action, before standard sequence discounting."""
    if not bonus or not winners:
        return ()
    credited = []
    for index, event in events.values():
        if event.seat not in winners:
            continue
        decision = decisions[index]
        rewards = list(decision.player_reward_deltas)
        rewards[event.seat] += bonus
        decisions[index] = replace(
            decision,
            player_reward_deltas=tuple(rewards),
            immediate_reward=decision.immediate_reward + bonus,
        )
        credited.append(event)
    return tuple(credited)
