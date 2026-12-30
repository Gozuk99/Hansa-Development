"""Narrow proofs that a displaced completed route offered no extra immediate benefit."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

from game.structured_actions import PieceShape, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from map_data.constants import (
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    CITY_KEYS_MAX_VALUES,
    DARK_GREEN,
    PRIVILEGE_COLORS,
)


_TRACKS = {
    "Actions": ACTIONS_MAX_VALUES,
    "Bank": BANK_MAX_VALUES,
    "Book": BOOK_OF_KNOWLEDGE_MAX_VALUES,
    "Keys": CITY_KEYS_MAX_VALUES,
    "Privilege": PRIVILEGE_COLORS,
}


@dataclass(frozen=True)
class SoleFinalUpgrade:
    city: str
    ability: str
    track_position: int
    endpoint_points: tuple
    returned_shapes: tuple


def _track_position(player, ability):
    if ability in ("Actions", "Keys"):
        return getattr(player, ability.lower() + "_index")
    return _TRACKS[ability].index(getattr(player, ability.lower()))


def _endpoint_points(route):
    return tuple(
        sorted(
            Counter(
                owner.order
                for city in route.cities
                if (owner := city.determine_controller()) is not None
            ).items()
        )
    )


def _independent_benefit(game, route, player):
    """Conservative exceptions: retain bonus if any other outcome may be useful."""
    if (
        route.region is not None
        or route.bonus_marker is not None
        or route.block_marker_owners
        or route.tribute_owners
        or any(city.determine_controller() is player for city in route.cities)
        or any("SpecialPrestigePoints" in city.upgrade_city_type for city in route.cities)
    ):
        return True
    # Defending a deliberate terminal opportunity can matter, even if it
    # directly gives points to another player rather than the claimant.
    if any(
        game.players[order - 1].score + amount >= 20 for order, amount in _endpoint_points(route)
    ):
        return True
    if any(marker.type == "PlaceAdjacent" for marker in player.bonus_markers):
        if any(
            city.can_claim_additional_office(player, route, shape, game)
            for city in route.cities
            for shape in ("square", "circle")
        ):
            return True
    return False


def _next_seat_trial(game, player_index):
    if (
        game.game_end
        or game.game_end_pending_immediate_resolution
        or game.turn_phase not in (TurnPhase.ACTIONS, TurnPhase.TURN_COMPLETE)
    ):
        return None
    trial = deepcopy(game)
    if trial.current_player_index != player_index:
        trial.current_player.actions_remaining = 0
        trial.current_player.ending_turn = False
        trial.current_player_index = trial.active_player = player_index
        trial.current_player = trial.players[player_index]
        trial.turn_number += 1
        if player_index == 0:
            trial.round_number += 1
        trial.current_player.start_turn(
            extra_actions=int(trial.OneActionOwner is trial.current_player)
        )
        if trial.map_num == 3:
            trial.current_player.refresh_map3_priv_actions(trial)
    return trial if trial.turn_phase is TurnPhase.ACTIONS else None


def _route_legal_claims(trial, slot):
    return tuple(
        action
        for action in trial.get_legal_actions()
        if isinstance(action, RouteInteraction) and action.route_slot == slot
    )


def _sole_final_upgrade(game, slot, player):
    route = game.selected_map.routes[slot]
    if (
        not route.is_controlled_by(player)
        or route.required_circles
        or route.permanent_bonus_marker is not None
        or _independent_benefit(game, route, player)
    ):
        return None
    options = []
    for city in route.cities:
        for ability in city.upgrade_city_type:
            if ability not in _TRACKS:
                return None
            position = _track_position(player, ability)
            if position < len(_TRACKS[ability]) - 1:
                options.append((city.name, ability, position))
    if len(options) != 1:
        return None
    city, ability, position = options[0]
    if position != len(_TRACKS[ability]) - 2:
        return None
    # The surviving final Privilege upgrade could unlock a second, newly
    # legal BLACK office on the destroyed route. That is an independent
    # opportunity even though it is not legal before the upgrade.
    if ability == "Privilege" and any(
        endpoint.color != DARK_GREEN
        and endpoint.has_empty_office()
        and endpoint.get_next_open_office_color() == PRIVILEGE_COLORS[-1]
        and endpoint.has_required_piece_shape(player, route)
        for endpoint in route.cities
    ):
        return None
    return SoleFinalUpgrade(
        city,
        ability,
        position,
        _endpoint_points(route),
        tuple(sorted(Counter(p.owner_piece_shape for p in route.posts).items())),
    )


def _matching_final_upgrade(candidate, original, added_shape=None):
    if candidate is None or original is None:
        return False
    if added_shape is None:
        return candidate == original
    # A complete alternative produces the same outcome one action sooner.
    # Preserve recovery of every *preexisting* piece on the threatened
    # route. The counterfactual extra piece is merely a setup expense;
    # its shape does not make the final upgrade a second new opportunity.
    if (
        candidate.city != original.city
        or candidate.ability != original.ability
        or candidate.track_position != original.track_position
        or candidate.endpoint_points != original.endpoint_points
    ):
        return False
    required = Counter(dict(original.returned_shapes))
    supplied = Counter(dict(candidate.returned_shapes))
    if not required[added_shape] or sum(required.values()) != sum(supplied.values()):
        return False
    required[added_shape] -= 1
    return not (required - supplied)


def capture_defensive_exception(
    game, slot, threatened_index, *, added_shape=None, require_ready=True
):
    """Capture only an exact sole final-upgrade opportunity or a proven inert marker."""
    player = game.players[threatened_index]
    route = game.selected_map.routes[slot]
    permanent = route.permanent_bonus_marker
    inert_candidate = (
        route.is_controlled_by(player)
        and permanent is not None
        and permanent.type == "+1Priv"
        and player.privilege == PRIVILEGE_COLORS[-1]
        and not _independent_benefit(game, route, player)
        and not any(city.upgrade_city_type for city in route.cities)
    )
    sole = _sole_final_upgrade(game, slot, player)
    if not inert_candidate and sole is None:
        return False, None
    if (
        sole is not None
        and require_ready
        and not any(
            i != slot
            and _matching_final_upgrade(_sole_final_upgrade(game, i, player), sole, added_shape)
            for i in range(len(game.selected_map.routes))
        )
    ):
        # The common case has no already-ready duplicate. Normal defense
        # verification handles new routes created during the displacement.
        return False, None
    # The Move-block caller has already produced a disposable legal setup
    # clone belonging to the threatened player. Reading its current legal
    # claim choices directly avoids another copy.
    trial = (
        game
        if game.current_player_index == threatened_index and game.turn_phase is TurnPhase.ACTIONS
        else _next_seat_trial(game, threatened_index)
    )
    if trial is None:
        return False, None
    legal = _route_legal_claims(trial, slot)
    if inert_candidate:
        # The only legal option is points-only; it changes no own ability,
        # office, marker or score and cannot trigger a game end.
        return legal == (RouteInteraction(slot, 0),), None
    if (
        len(legal) == 2
        and RouteInteraction(slot, 0) in legal
        and any(action.interaction_slot >= 3 for action in legal)
    ):
        return False, sole
    return False, None


def surviving_final_upgrade(game, threatened_index, removed_slot, receipt, *, added_shape=None):
    """Prove an equal ready claim still exists after a real displacement response."""
    if receipt is None:
        return False
    player = game.players[threatened_index]
    candidates = [
        i
        for i in range(len(game.selected_map.routes))
        if i != removed_slot
        and _matching_final_upgrade(_sole_final_upgrade(game, i, player), receipt, added_shape)
    ]
    if not candidates:
        return False
    trial = _next_seat_trial(game, threatened_index)
    if trial is None:
        return False
    for slot in candidates:
        legal = _route_legal_claims(trial, slot)
        if (
            len(legal) == 2
            and RouteInteraction(slot, 0) in legal
            and any(action.interaction_slot >= 3 for action in legal)
        ):
            return True
    return False


def surviving_same_cost_place(game, threatened_index, removed_slot, receipt, shape):
    """Prove another one-Place-plus-Claim route still offers the identical final upgrade.

    The input is the actual still-blocked board, not the unblocked setup
    clone. A legal same-shape Place is required, without extra regional
    permission or block fee. No Move search or opponent plan guessing.
    """
    if receipt is None:
        return False
    player = game.players[threatened_index]
    actual_shape = "square" if shape is PieceShape.TRADER else "circle"
    expected = Counter(dict(receipt.returned_shapes))
    candidates = []
    offset = 0
    for slot, route in enumerate(game.selected_map.routes):
        vacancies = [i for i, p in enumerate(route.posts) if not p.is_owned()]
        if (
            slot != removed_slot
            and len(vacancies) == 1
            and all(p.owner is player or not p.is_owned() for p in route.posts)
            and not route.required_circles
            and route.permanent_bonus_marker is None
            and not _independent_benefit(game, route, player)
            and _endpoint_points(route) == receipt.endpoint_points
            and any(
                city.name == receipt.city and receipt.ability in city.upgrade_city_type
                for city in route.cities
            )
        ):
            pieces = Counter(p.owner_piece_shape for p in route.posts if p.owner is player)
            pieces[actual_shape] += 1
            if pieces == expected:
                candidates.append((slot, PostInteraction(offset + vacancies[0], shape)))
        offset += len(route.posts)
    if not candidates:
        return False
    trial = _next_seat_trial(game, threatened_index)
    if trial is None or trial.current_player.actions_remaining < 2:
        return False
    legal = set(trial.get_legal_actions())
    for slot, placement in candidates:
        if placement not in legal:
            continue
        placed = deepcopy(trial)
        placed.apply_structured_action(placement)
        if (
            placed.current_player_index != threatened_index
            or placed.turn_phase is not TurnPhase.ACTIONS
            or _sole_final_upgrade(placed, slot, placed.current_player) != receipt
        ):
            continue
        claims = _route_legal_claims(placed, slot)
        if (
            len(claims) == 2
            and RouteInteraction(slot, 0) in claims
            and any(action.interaction_slot >= 3 for action in claims)
        ):
            return True
    return False
