"""Conservative proof of a redundant transfer between equivalent upgrade routes."""

from collections import Counter
from dataclasses import dataclass

from game.action_codec import DEFAULT_ACTION_CODEC
from game.structured_actions import RouteInteraction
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
    return EquivalentUpgradeReceipt(receipt.owner, game.turn_number, options, receipt.source_tokens)


def matches_immediate_equivalent_claim(game, receipt, action):
    return bool(
        receipt is not None
        and game.turn_phase is TurnPhase.ACTIONS
        and game.current_player.order == receipt.owner
        and game.turn_number == receipt.turn
        and action in receipt.actions
    )
