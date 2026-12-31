"""AI policy choices and equivalent groups for legal engine interactions."""

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import (
    ACTION_SPACE_SIZE,
    BONUS_MARKER_SLOT_BY_TYPE,
    BONUS_MARKER_TYPES,
    EXCHANGED_BONUS_MARKER_START,
    city_pair_catalogue,
)
from game.game_actions import can_replace_bonus_marker
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    IncomeInteraction,
    PlayerInteraction,
    PostInteraction,
    TileInteraction,
)
from game.turn_state import TurnPhase


ACTIONS_BY_INDEX = tuple(
    None if DEFAULT_ACTION_CODEC.is_reserved(index) else DEFAULT_ACTION_CODEC.decode(index)
    for index in range(ACTION_SPACE_SIZE)
)


ACTION_SELECTION_PROTOCOL = (
    "exact-pickup-aliases-v1+green-city-cap10-v2+city-swap-slots-v3+replacement-reservation-v1"
    "+bank-all-income-v1+observed-exchange-loop-v1+single-shape-favour-v1"
)


class ExactPickupAliases(tuple):
    """Two click labels for the very same physical pickup; not two native posts.

    This transient marker distinguishes max-Q selection from ordinary post-group
    means. The legal action indices, engine and serialized model are unchanged.
    """


SWAP_OFFICE_ACTIVATION_INDEX = DEFAULT_ACTION_CODEC.encode(
    BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"])
)


EXCHANGE_ACTIVATION_INDEX = DEFAULT_ACTION_CODEC.encode(
    BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["ExchangeBonusMarker"])
)


def post_contexts_by_slot(game):
    return tuple(
        (route_index, route, post)
        for route_index, route in enumerate(game.selected_map.routes)
        for post in route.posts
    )


def _action_indices(indices):
    if isinstance(indices, tuple):
        return indices
    if hasattr(indices, "tolist"):
        return tuple(indices.tolist())
    return tuple(int(index) for index in indices)


def ai_income_favour_indices(game, legal_indices):
    """Accept the free Income Favour when exactly one stock shape is available.

    Keep the explicit engine response and its historical notation, so a human
    can still decline and old traces replay exactly. This is only AI selection.
    """
    indices = _action_indices(legal_indices)
    owner = getattr(game, "pending_income_favour_owner", None)
    if owner is None:
        return indices
    squares = bool(owner.general_stock_squares)
    circles = bool(owner.general_stock_circles)
    if squares == circles:
        return indices
    take = DEFAULT_ACTION_CODEC.encode(TileInteraction(0 if squares else 1))
    return (take,) if take in indices else indices


def ai_swap_office_indices(game, legal_indices):
    """Keep rightward Swaps for AI choices without changing engine legality."""
    indices = _action_indices(legal_indices)
    if getattr(game, "waiting_for_bm_swap_office", False):
        actor = game.current_player
        catalogue = city_pair_catalogue(game.selected_map.cities)

        def keeps_direction(index):
            action = ACTIONS_BY_INDEX[index]
            if not isinstance(action, CityInteraction):
                return True
            city, (left, _) = catalogue[action.city_interaction_slot]
            return city.offices[left].controller is actor

        # An older save or a human can already have committed the marker.
        return tuple(index for index in indices if keeps_direction(index)) or indices

    if SWAP_OFFICE_ACTIVATION_INDEX not in indices or getattr(game, "turn_phase", None) not in (
        TurnPhase.ACTIONS,
        TurnPhase.TURN_COMPLETE,
        TurnPhase.REPLACE_BONUS_MARKERS,
    ):
        return indices
    actor = game.current_player
    if any(
        city.offices[left].controller is actor
        for city in game.selected_map.cities
        for left, _ in city.eligible_swap_pairs(actor, game)
    ):
        return indices
    # Do not turn an existing no-progress state into an empty policy mask.
    return tuple(index for index in indices if index != SWAP_OFFICE_ACTIVATION_INDEX) or indices


def ai_exchange_loop_indices(game, legal_indices):
    """Avoid repeating a revealed no-op exchange without pre-target hidden information.

    A first exchange for another Exchange can reveal useful private marker
    types. Only actual same-turn, completed exchanges establish these facts.
    Before selecting a target, inspect public used counts and that observed
    memory, not hidden used-marker types. Never remove the last candidate.
    """
    indices = _action_indices(legal_indices)
    observed = getattr(game, "observed_exchange_noops", None)
    if (
        not isinstance(observed, tuple)
        or len(observed) != 2
        or observed[0] != (game.turn_number, game.current_player.order)
        or not isinstance(observed[1], dict)
    ):
        return indices
    facts = observed[1]
    actor = game.current_player

    def observed_target(player):
        fact = facts.get(player.order)
        # Counts are already public; a mismatch invalidates the observation.
        return (
            fact
            if isinstance(fact, tuple)
            and len(fact) == 2
            and type(fact[0]) is int
            and type(fact[1]) is bool
            and fact[0] == len(player.used_bonus_markers)
            else None
        )

    def known_exchange_only(player):
        fact = observed_target(player)
        return bool(fact is not None and fact[1])

    if game.waiting_for_bm_exchange_bm:
        target = game.exchange_target_player
        if target is None:
            # Leave other (unseen or different-type) possible targets open.
            filtered = tuple(
                index
                for index in indices
                if not isinstance(ACTIONS_BY_INDEX[index], PlayerInteraction)
                or not known_exchange_only(game.players[ACTIONS_BY_INDEX[index].player_slot])
            )
            return filtered or indices
        if observed_target(target) is None:
            return indices

        def same_type_choice(index):
            action = ACTIONS_BY_INDEX[index]
            return (
                isinstance(action, BonusMarkerInteraction)
                and action.marker_slot >= EXCHANGED_BONUS_MARKER_START
                and (action.marker_slot - EXCHANGED_BONUS_MARKER_START) % len(BONUS_MARKER_TYPES)
                == BONUS_MARKER_SLOT_BY_TYPE["ExchangeBonusMarker"]
            )

        # The target is now explicitly revealed. A second unchanged no-op is
        # unnecessary if a different marker is available; still permit it if
        # the player already committed to an all-Exchange target.
        return tuple(index for index in indices if not same_type_choice(index)) or indices

    if EXCHANGE_ACTIVATION_INDEX not in indices or game.turn_phase not in (
        TurnPhase.ACTIONS,
        TurnPhase.TURN_COMPLETE,
        TurnPhase.REPLACE_BONUS_MARKERS,
    ):
        return indices
    targets = [p for p in game.players if p is not actor and len(p.used_bonus_markers)]
    if targets and all(known_exchange_only(p) for p in targets):
        return tuple(index for index in indices if index != EXCHANGE_ACTIVATION_INDEX) or indices
    return indices


def ai_replacement_reservation_indices(game, legal_indices, post_contexts=None):
    """Avoid a provably self-inflicted final Place/replacement deadlock.

    This is an AI preference filter, not a legality rule. Reserve only the
    exact number of currently eligible routes needed for pending markers, and
    only on the last paid action if a direct safe paid alternative exists.
    A later free ability/action/movement/exchange marker may reopen options;
    leave those positions alone rather than guess the user's intended plan.
    Never inspect the types or order of the hidden replacement draws.
    """
    indices = _action_indices(legal_indices)
    pending = getattr(game, "replace_bonus_marker", 0)
    if not pending or getattr(game, "turn_phase", None) is not TurnPhase.ACTIONS:
        return indices
    if game.current_player.actions_remaining != 1:
        return indices
    if any(
        isinstance(ACTIONS_BY_INDEX[index], BonusMarkerInteraction)
        and ACTIONS_BY_INDEX[index].marker_slot
        in {
            BONUS_MARKER_SLOT_BY_TYPE[name]
            for name in ("Move3", "UpgradeAbility", "3Actions", "4Actions", "ExchangeBonusMarker")
        }
        for index in indices
    ):
        return indices
    available = {
        route_index
        for route_index, route in enumerate(game.selected_map.routes)
        if can_replace_bonus_marker(game, route)
    }
    if len(available) != pending:
        return indices

    contexts = post_contexts or post_contexts_by_slot(game)
    blocked = set()
    safe_paid_alternative = False
    for index in indices:
        action = ACTIONS_BY_INDEX[index]
        if isinstance(action, IncomeInteraction):
            safe_paid_alternative = True
        elif isinstance(action, PostInteraction):
            route_index, _, post = contexts[action.post_slot]
            if post.owner is None:
                if route_index in available:
                    blocked.add(index)
                else:
                    safe_paid_alternative = True
    if blocked and safe_paid_alternative:
        return tuple(index for index in indices if index not in blocked)
    return indices


def action_phase_selection_groups(game, legal_indices, post_contexts=None):
    """Collapse equivalent non-maritime posts and exact maritime pickup labels."""
    post_contexts = post_contexts or post_contexts_by_slot(game)
    groups = {}
    for action_index in _action_indices(legal_indices):
        action = ACTIONS_BY_INDEX[action_index]
        context = (
            post_contexts[action.post_slot]
            if isinstance(action, PostInteraction) and action.post_slot < len(post_contexts)
            else None
        )
        if context is not None:
            route_index, route, post = context
            if route.required_circles > 0:
                # On an occupied own post the engine determines the actual
                # piece shape. A different maritime post remains distinct.
                key = (
                    ("exact_pickup", action.post_slot)
                    if post.owner is game.current_player
                    else ("action", action_index)
                )
            elif post.owner is None:
                key = ("route_placement", route_index, action.shape)
            elif post.owner is game.current_player:
                key = ("move_pickup", route_index, post.owner_piece_shape)
            else:
                key = (
                    "displacement_target",
                    route_index,
                    id(post.owner),
                    post.owner_piece_shape,
                    action.shape,
                )
        else:
            key = ("action", action_index)
        groups.setdefault(key, []).append(action_index)
    grouped = tuple(
        ExactPickupAliases(group) if key[0] == "exact_pickup" and len(group) > 1 else tuple(group)
        for key, group in groups.items()
    )
    return grouped if any(len(group) > 1 for group in grouped) else None


def displacement_selection_groups(game, legal_indices, post_contexts=None):
    """Group only identical occupied-post fallback pickups, never placements."""
    if game.turn_phase is not TurnPhase.DISPLACEMENT:
        return None
    post_contexts = post_contexts or post_contexts_by_slot(game)
    groups = {}
    for index in _action_indices(legal_indices):
        action = ACTIONS_BY_INDEX[index]
        if isinstance(action, PostInteraction) and action.post_slot < len(post_contexts):
            post = post_contexts[action.post_slot][2]
            if post.owner is game.displaced_player.player and post.is_owned():
                # The supplied legal indices already proved fallback availability:
                # an occupied displaced-player post is never a placement target.
                groups.setdefault(("exact_pickup", action.post_slot), []).append(index)
                continue
        groups[("action", index)] = [index]
    grouped = tuple(
        ExactPickupAliases(group) if key[0] == "exact_pickup" and len(group) > 1 else tuple(group)
        for key, group in groups.items()
    )
    return grouped if any(isinstance(group, ExactPickupAliases) for group in grouped) else None


def move_workflow_exploration_categories(
    game,
    legal_indices,
    *,
    opponent_pickups=False,
    any_pickups=False,
    post_contexts=None,
):
    """Group equivalent normal-Move or Move-3 clicks into semantic choices."""
    post_contexts = post_contexts or post_contexts_by_slot(game)

    pickup_groups = {}
    placement_groups = {}
    for action_index in _action_indices(legal_indices):
        action = ACTIONS_BY_INDEX[action_index]
        context = (
            post_contexts[action.post_slot]
            if isinstance(action, PostInteraction) and action.post_slot < len(post_contexts)
            else None
        )
        if context is not None:
            route_index, route, post = context
            if any_pickups:
                is_pickup = post.owner is not None
            elif opponent_pickups:
                is_pickup = post.owner is not None and post.owner is not game.current_player
            else:
                is_pickup = post.owner is game.current_player
            if is_pickup and route.required_circles == 0:
                # The occupied post already determines the piece shape.
                key = (
                    "pickup",
                    route_index,
                    id(post.owner),
                    post.owner_piece_shape,
                )
                groups = pickup_groups
            elif is_pickup:
                key = ("pickup", action.post_slot)
                groups = pickup_groups
            elif post.owner is None and route.required_circles == 0:
                # Shape remains a meaningful choice when several differently shaped
                # pieces are held; only equivalent post locations are collapsed.
                key = ("route_destination", route_index, action.shape)
                groups = placement_groups
            else:
                key = ("action", action_index)
                groups = placement_groups
        else:
            key = ("action", action_index)
            groups = placement_groups
        groups.setdefault(key, []).append(action_index)
    return tuple(
        tuple(tuple(group) for group in groups.values())
        for groups in (pickup_groups, placement_groups)
        if groups
    )


def unmasked_action_groups(game, legal_indices):
    """Use evaluation's grouping without changing the supplied legal actions."""
    if game.turn_phase is TurnPhase.ACTIONS:
        groups = action_phase_selection_groups(game, legal_indices)
    elif game.turn_phase is TurnPhase.DISPLACEMENT:
        groups = displacement_selection_groups(game, legal_indices)
    elif game.turn_phase is TurnPhase.MOVE_PIECES or (
        game.turn_phase is TurnPhase.BONUS_MARKER_CHOICE
        and (game.waiting_for_bm_move3 or game.waiting_for_bm_move_any_2)
    ):
        categories = move_workflow_exploration_categories(
            game,
            legal_indices,
            opponent_pickups=game.waiting_for_bm_move3,
            any_pickups=game.waiting_for_bm_move_any_2,
        )
        groups = tuple(group for category in categories for group in category)
    else:
        groups = None
    return groups or tuple((index,) for index in legal_indices)


def group_q_score(values, group):
    """Keep the stronger preexisting Q for an exact alias, mean for ordinary groups."""
    if isinstance(group, ExactPickupAliases):
        return max(values[index] for index in group)
    return sum(values[index] for index in group) / len(group)


def group_mean_scores(values, groups):
    """Semantic Q scores: ordinary means, exact physical pickup maxima."""
    return tuple(group_q_score(values, group) for group in groups)


def representative_action(group, values, rng=None):
    """Execute one exact pickup using its highest-Q click; retain ordinary selection."""
    if isinstance(group, ExactPickupAliases):
        return max(group, key=lambda index: values[index])
    return group[0] if rng is None or len(group) == 1 else group[rng.randrange(len(group))]


def rank_group_positions(scores, count):
    """Rank by group score, keeping group order on ties."""
    return tuple(sorted(range(len(scores)), key=lambda index: -scores[index])[:count])
