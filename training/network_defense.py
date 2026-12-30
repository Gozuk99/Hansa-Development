"""Proof of a lost, immediately claimable ordinary office network bridge."""

from copy import deepcopy
from dataclasses import dataclass

from game.structured_actions import RouteInteraction
from map_data.constants import DARK_GREEN
from training.defensive_claims import _next_seat_trial, _route_legal_claims


@dataclass(frozen=True)
class NetworkBridge:
    city: str
    network_gain: int
    projected_gain: int
    opponent_gains: tuple[int, ...]


def _joins_components(city, player):
    """Cheap graph prefilter: an empty-in-our-network city joins two components."""
    if city.has_office_owned_by(player):
        return False
    neighbors = {
        neighbor
        for route in city.routes
        for neighbor in route.cities
        if neighbor is not city and neighbor.has_office_owned_by(player)
    }
    if len(neighbors) < 2:
        return False
    first = next(iter(neighbors))
    seen = {first}
    pending = [first]
    while pending:
        current = pending.pop()
        for route in current.routes:
            for neighbor in route.cities:
                if neighbor not in seen and neighbor.has_office_owned_by(player):
                    seen.add(neighbor)
                    pending.append(neighbor)
    return bool(neighbors - seen)


def _candidate_endpoints(route, player):
    if not route.is_controlled_by(player):
        return ()
    return tuple(
        endpoint + 1
        for endpoint, city in enumerate(route.cities)
        if city.color != DARK_GREEN
        and city.has_empty_office()
        and player.player_can_claim_office(city.get_next_open_office_color())
        and city.has_required_piece_shape(player, route)
        and _joins_components(city, player)
    )


def _proved_bridge_claim(trial, slot, endpoint, threatened_index):
    action = RouteInteraction(slot, endpoint)
    if action not in _route_legal_claims(trial, slot):
        return None
    player = trial.players[threatened_index]
    city = trial.selected_map.routes[slot].cities[endpoint - 1]
    before = trial.projected_scores()
    network_before = trial.calculate_largest_network(player)
    claimed = deepcopy(trial)
    claimed.apply_structured_action(action)
    after = claimed.projected_scores()
    network_gain = (
        claimed.calculate_largest_network(claimed.players[threatened_index]) - network_before
    )
    projected_gain = after[threatened_index] - before[threatened_index]
    # An ordinary extra office increases network size by at most one; prove
    # actual enlarged largest component and own score rather than guessing.
    if network_gain <= 1 or projected_gain <= 0:
        return None
    return NetworkBridge(
        city.name,
        network_gain,
        projected_gain,
        tuple(
            new - old
            for i, (old, new) in enumerate(zip(before, after, strict=True))
            if i != threatened_index
        ),
    )


def capture_network_bridges(game, slot, threatened_index):
    """Capture only legal, immediately useful bridge choices on a full route."""
    route = game.selected_map.routes[slot]
    player = game.players[threatened_index]
    # Existing marker/upgrade/region proofs keep dealing with their own
    # independent benefits. This narrow proof is for an ordinary office.
    if route.region is not None or route.permanent_bonus_marker is not None:
        return ()
    candidates = _candidate_endpoints(route, player)
    if not candidates:
        return ()
    trial = _next_seat_trial(game, threatened_index)
    if trial is None:
        return ()
    return tuple(
        proof
        for endpoint in candidates
        if (proof := _proved_bridge_claim(trial, slot, endpoint, threatened_index)) is not None
    )


def lost_network_bridge(game, threatened_index, receipts):
    """Prove at least one old bridge is no longer equally claimable.

    A replacement route must provide the same office, at least the same
    realized network/own score, and no greater projected gains to opponents.
    """
    if not receipts:
        return False
    player = game.players[threatened_index]
    names = {receipt.city for receipt in receipts}
    candidates = [
        (slot, endpoint)
        for slot, route in enumerate(game.selected_map.routes)
        if any(city.name in names for city in route.cities)
        for endpoint in _candidate_endpoints(route, player)
        if route.cities[endpoint - 1].name in names
    ]
    if not candidates:
        return True
    trial = _next_seat_trial(game, threatened_index)
    if trial is None:
        # Another workflow still resolving: do not guess that a legal
        # equal replacement is absent.
        return False
    replacements = tuple(
        proof
        for slot, endpoint in candidates
        if (proof := _proved_bridge_claim(trial, slot, endpoint, threatened_index)) is not None
    )
    return any(
        not any(
            alternative.city == receipt.city
            and alternative.network_gain >= receipt.network_gain
            and alternative.projected_gain >= receipt.projected_gain
            and all(
                new <= old
                for old, new in zip(receipt.opponent_gains, alternative.opponent_gains, strict=True)
            )
            for alternative in replacements
        )
        for receipt in receipts
    )
