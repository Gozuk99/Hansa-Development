"""Identify a Move-to-Claim that was no more action-efficient than one Place."""

from collections import Counter
from dataclasses import dataclass

from game.action_groups import ACTIONS_BY_INDEX
from game.structured_actions import PieceShape, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase


def _ordinary(route):
    # Restrict the proof to ordinary uncharged land posts. A Move may avoid
    # a regional permit, Block toll or other meaningful route complication.
    return (
        route.region is None
        and not route.required_circles
        and route.bonus_marker is None
        and route.permanent_bonus_marker is None
        and not route.block_marker_owners
        and not route.tribute_owners
        and all(not post.blocked_bm and post.required_shape is None for post in route.posts)
    )


def observe_direct_places(game, legal_indices, post_contexts):
    """Collect exact compatible Place choices that would already fill a route."""
    if game.turn_phase is not TurnPhase.ACTIONS or game.current_player.actions_remaining < 2:
        return frozenset()
    actor = game.current_player
    if actor.personal_supply_squares == 0 and actor.personal_supply_circles == 0:
        return frozenset()
    choices = set()
    candidate_posts = {}
    for index in legal_indices:
        action = ACTIONS_BY_INDEX[index]
        if not isinstance(action, PostInteraction):
            continue
        route_slot, route, post = post_contexts[action.post_slot]
        if post.is_owned():
            continue
        if post not in candidate_posts:
            candidate_posts[post] = all(
                other is post or other.owner is actor for other in route.posts
            ) and _ordinary(route)
        if candidate_posts[post]:
            shape = "square" if action.shape is PieceShape.TRADER else "circle"
            if getattr(actor, f"personal_supply_{shape}s") > 0:
                choices.add((route_slot, shape))
    return frozenset(choices)


def _occupancy(route, states):
    owner_shape = tuple(((owner.order if owner else None), shape) for owner, shape in states)
    if (
        not route.required_circles
        and len({(post.required_shape, post.blocked_bm) for post in route.posts}) <= 1
    ):
        return Counter(owner_shape)
    # Distinct maritime or differently constrained posts must stay exact. Route marker/fee
    # metadata is compared separately, and eligibility still requires the
    # actual changed source/destination to pass _ordinary.
    return owner_shape


def _proof_state(game):
    """Check that free interleaved effects did not alter the comparison."""
    return (
        tuple(
            (
                _occupancy(
                    route,
                    ((post.owner, post.owner_piece_shape) for post in route.posts),
                ),
                getattr(route.bonus_marker, "type", None),
                getattr(route.permanent_bonus_marker, "type", None),
                tuple(p.order for p in route.block_marker_owners),
                tuple(p.order for p in route.tribute_owners),
                tuple(post.blocked_bm for post in route.posts),
            )
            for route in game.selected_map.routes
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
                player.score,
                player.actions_index,
                player.keys_index,
                player.privilege,
                player.bank,
                player.book,
                player.personal_supply_squares,
                player.personal_supply_circles,
                player.general_stock_squares,
                player.general_stock_circles,
            )
            for player in game.players
        ),
        tuple(game.projected_scores()),
    )


@dataclass(frozen=True)
class EqualPlaceReceipt:
    owner: int
    turn: int
    route_slot: int
    state: tuple


def prove_equal_place_transfer(game, direct_places, snapshot):
    """Prove one net cross-route transfer, not just one nominal pickup."""
    if not direct_places or snapshot is None or game.turn_phase is not TurnPhase.ACTIONS:
        return None
    actor = game.current_player
    removed = Counter()
    added = Counter()
    for slot, route in enumerate(game.selected_map.routes):
        before = _occupancy(route, snapshot[slot])
        after = _occupancy(route, ((post.owner, post.owner_piece_shape) for post in route.posts))
        if before == after:
            continue
        if not _ordinary(route):
            return None
        # Every changed ordinary route must have only the actor/empty changed.
        for (owner, shape), count in (before - after).items():
            if owner is not None:
                if owner != actor.order:
                    return None
                removed[(slot, shape)] += count
        for (owner, shape), count in (after - before).items():
            if owner is not None:
                if owner != actor.order:
                    return None
                added[(slot, shape)] += count
    if sum(removed.values()) != 1 or sum(added.values()) != 1:
        return None
    source, source_shape = next(iter(removed))
    target, target_shape = next(iter(added))
    if (
        source == target
        or source_shape != target_shape
        or (target, target_shape) not in direct_places
        or not game.selected_map.routes[target].is_controlled_by(actor)
    ):
        return None
    return EqualPlaceReceipt(actor.order, game.turn_number, target, _proof_state(game))


def matches_equal_place_claim(game, receipt, action):
    return bool(
        receipt is not None
        and game.turn_phase is TurnPhase.ACTIONS
        and isinstance(action, RouteInteraction)
        and action.route_slot == receipt.route_slot
        and game.current_player.order == receipt.owner
        and game.turn_number == receipt.turn
        and _proof_state(game) == receipt.state
    )
