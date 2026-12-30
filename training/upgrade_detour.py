"""Conservative proof of a redundant transfer between equivalent upgrade routes."""

from collections import Counter
from dataclasses import dataclass

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.structured_actions import BonusMarkerInteraction, RouteInteraction
from game.turn_state import TurnPhase


_ABILITIES = frozenset(("Actions", "Bank", "Book", "Privilege", "Keys"))


def _plain_route(route):
    return (
        route.region is None
        and not route.required_circles
        and route.bonus_marker is None
        and route.permanent_bonus_marker is None
        and not route.block_marker_owners
        and not route.tribute_owners
    )


def _upgrade_signature(route, action):
    if not 3 <= action.interaction_slot <= 6:
        return None
    endpoint, choice = divmod(action.interaction_slot - 3, 2)
    city = route.cities[endpoint]
    if choice >= len(city.upgrade_city_type):
        return None
    ability = city.upgrade_city_type[choice]
    if ability not in _ABILITIES:
        return None
    return city, ability


def _route_points(route):
    # The engine awards one point to each endpoint controller.
    return Counter(
        controller.order
        for city in route.cities
        if (controller := city.get_controller()) is not None
    )


@dataclass(frozen=True)
class DirectUpgradeReceipt:
    owner: int
    source_slot: int
    options: tuple
    source_tokens: tuple


def observe_direct_upgrade(game, origin_slot, source_tokens, legal_indices):
    """Capture only actually legal direct upgrades before the first pickup."""
    actor = game.current_player
    source = game.selected_map.routes[origin_slot]
    if (
        game.turn_phase is not TurnPhase.ACTIONS
        or actor.actions_remaining < 2
        or not _plain_route(source)
        or not source.is_controlled_by(actor)
    ):
        return None
    options = tuple(
        sig
        for action in game.get_legal_actions()
        if isinstance(action, RouteInteraction)
        and action.route_slot == origin_slot
        and DEFAULT_ACTION_CODEC.encode(action) in legal_indices
        and (sig := _upgrade_signature(source, action)) is not None
    )
    if not options:
        return None
    return DirectUpgradeReceipt(actor.order, origin_slot, options, tuple(source_tokens))


@dataclass(frozen=True)
class EquivalentUpgradeReceipt:
    owner: int
    turn: int
    actions: frozenset
    source_tokens: tuple
    source_slot: int
    destination_slot: int
    route_points: tuple
    piece_counts: tuple
    upgrade_options: tuple


def prove_equivalent_transfer(game, receipt, snapshot, origin_pieces, destination_posts):
    """Certify that the paid Move did nothing but transfer one whole route.

    A claim with the same upgrade and identical endpoint points, pieces,
    markers and regional costs could have been performed before the Move.
    No broader strategic judgment is made.
    """
    if (
        receipt is None
        or snapshot is None
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.current_player.order != receipt.owner
    ):
        return None
    actor = game.current_player
    routes = game.selected_map.routes
    source = routes[receipt.source_slot]
    if len(origin_pieces) != len(source.posts) or {post for post, _, _ in origin_pieces} != set(
        source.posts
    ):
        return None
    if any(post.is_owned() for post in source.posts):
        return None
    candidates = [
        i
        for i, route in enumerate(routes)
        if i != receipt.source_slot
        and _plain_route(route)
        and len(route.posts) == len(source.posts)
        and set(route.posts) == destination_posts
        and route.is_controlled_by(actor)
        and all(owner is None for owner, _ in snapshot[i])
    ]
    if len(candidates) != 1:
        return None
    slot = candidates[0]
    destination = routes[slot]
    if Counter(shape for _, _, shape in origin_pieces) != Counter(
        post.owner_piece_shape for post in destination.posts
    ) or _route_points(source) != _route_points(destination):
        return None
    for i, route in enumerate(routes):
        if i not in (receipt.source_slot, slot) and any(
            (post.owner, post.owner_piece_shape) != before
            for post, before in zip(route.posts, snapshot[i], strict=True)
        ):
            return None
    options = frozenset(
        action
        for action in game.get_legal_actions()
        if isinstance(action, RouteInteraction)
        and action.route_slot == slot
        and _upgrade_signature(destination, action) in receipt.options
    )
    if not options:
        return None
    return EquivalentUpgradeReceipt(
        receipt.owner,
        game.turn_number,
        options,
        receipt.source_tokens,
        receipt.source_slot,
        slot,
        tuple(sorted(_route_points(source).items())),
        tuple(sorted(Counter(shape for _, _, shape in origin_pieces).items())),
        receipt.options,
    )


def equivalent_transfer_still_valid(game, receipt):
    """Check the same routes and endpoint/shape outcome before claiming or carrying."""
    if (
        receipt is None
        or game.turn_phase is not TurnPhase.ACTIONS
        or game.current_player.order != receipt.owner
        or game.turn_number != receipt.turn
    ):
        return False
    actor = game.current_player
    source = game.selected_map.routes[receipt.source_slot]
    destination = game.selected_map.routes[receipt.destination_slot]
    return (
        _plain_route(source)
        and _plain_route(destination)
        and not any(post.is_owned() for post in source.posts)
        and destination.is_controlled_by(actor)
        and tuple(sorted(_route_points(source).items())) == receipt.route_points
        and tuple(sorted(_route_points(destination).items())) == receipt.route_points
        and tuple(sorted(Counter(post.owner_piece_shape for post in destination.posts).items()))
        == receipt.piece_counts
    )


def equivalent_budget_marker_grant(game, receipt, action):
    """Only pure own +3/+4 activations may carry a proved transfer past an interaction."""
    if not isinstance(action, BonusMarkerInteraction):
        return 0
    grant = {
        BONUS_MARKER_SLOT_BY_TYPE["3Actions"]: 3,
        BONUS_MARKER_SLOT_BY_TYPE["4Actions"]: 4,
    }.get(action.marker_slot, 0)
    return grant if grant and equivalent_transfer_still_valid(game, receipt) else 0


def move3_detour_invariants(game, owner):
    """Public non-post state that must remain unchanged through a no-op Move3.

    The caller separately compares full strategic route occupancy and proves
    that exactly one own Move3 changed from unused to used. Rival marker
    identities and the hidden replacement draw order are deliberately ignored.
    """
    return (
        game.turn_number,
        game.current_player_index,
        game.active_player,
        getattr(game, "regional_permissions_spent", frozenset()),
        game.replace_bonus_marker,
        len(game.selected_map.bonus_marker_pool),
        len(game.pending_bonus_markers),
        game.current_full_cities_count,
        tuple(
            (
                player.order,
                player.score,
                player.personal_supply_squares,
                player.personal_supply_circles,
                player.general_stock_squares,
                player.general_stock_circles,
                player.actions_index,
                player.book,
                player.bank,
                player.privilege,
                player.keys_index,
                player.actions_remaining,
                player.actions_granted_this_turn,
                player.paid_actions_spent_this_turn,
                getattr(player, "brown_priv_count", 0),
                getattr(player, "blue_priv_count", 0),
                getattr(player, "london_priv_count", 0),
                tuple(player.tiles),
                len(player.bonus_markers) + len(player.used_bonus_markers),
                len(player.bonus_markers) if player.order != owner else None,
                len(player.used_bonus_markers) if player.order != owner else None,
            )
            for player in game.players
        ),
        tuple(
            tuple(
                (office.controller.order if office.controller else None, office.owner_piece_shape)
                for office in city.offices
            )
            for city in game.selected_map.cities
        ),
        tuple(
            (
                route.bonus_marker.type if route.bonus_marker else None,
                route.permanent_bonus_marker.type if route.permanent_bonus_marker else None,
                tuple(player.order for player in route.block_marker_owners),
                tuple(player.order for player in route.tribute_owners),
            )
            for route in game.selected_map.routes
        ),
    )


def observe_move3_detour(game, receipt, action):
    if (
        not isinstance(action, BonusMarkerInteraction)
        or action.marker_slot != BONUS_MARKER_SLOT_BY_TYPE["Move3"]
        or not equivalent_transfer_still_valid(game, receipt)
    ):
        return None
    actor = game.current_player
    unused = Counter(marker.type for marker in actor.bonus_markers)
    used = Counter(marker.type for marker in actor.used_bonus_markers)
    if not unused["Move3"]:
        return None
    unused["Move3"] -= 1
    used["Move3"] += 1
    return receipt, move3_detour_invariants(game, receipt.owner), +unused, +used


def restore_move3_detour(game, proof):
    if proof is None:
        return None
    receipt, before, expected_unused, expected_used = proof
    if not equivalent_transfer_still_valid(game, receipt):
        return None
    actor = game.current_player
    return (
        receipt
        if (
            move3_detour_invariants(game, receipt.owner) == before
            and Counter(marker.type for marker in actor.bonus_markers) == expected_unused
            and Counter(marker.type for marker in actor.used_bonus_markers) == expected_used
        )
        else None
    )


def matches_immediate_equivalent_claim(game, receipt, action):
    return bool(
        receipt is not None
        and action in receipt.actions
        and equivalent_transfer_still_valid(game, receipt)
        and _upgrade_signature(game.selected_map.routes[receipt.destination_slot], action)
        in receipt.upgrade_options
        and action in game.get_legal_actions()
    )
