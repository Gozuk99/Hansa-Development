"""Group legal engine interactions that represent the same decision."""

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import ACTION_SPACE_SIZE
from game.structured_actions import PostInteraction
from game.turn_state import TurnPhase


ACTIONS_BY_INDEX = tuple(
    None if DEFAULT_ACTION_CODEC.is_reserved(index) else DEFAULT_ACTION_CODEC.decode(index)
    for index in range(ACTION_SPACE_SIZE)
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


def action_phase_selection_groups(game, legal_indices, post_contexts=None):
    """Collapse equivalent non-maritime post interactions for action selection."""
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
                key = ("action", action_index)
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
    grouped = tuple(tuple(group) for group in groups.values())
    return grouped if any(len(group) > 1 for group in grouped) else None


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


def group_mean_scores(values, groups):
    """Use the mean Q value of the group's equivalent legal interactions."""
    return tuple(sum(values[index] for index in group) / len(group) for group in groups)


def rank_group_positions(scores, count):
    """Rank by group score, keeping group order on ties."""
    return tuple(sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:count])
