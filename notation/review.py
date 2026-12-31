"""Read-only model suggestions with HTN seat numbers and board addresses."""

from drawing.action_ui import action_label
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import (
    ai_swap_office_indices,
    ai_exchange_loop_indices,
    ai_income_favour_indices,
    group_mean_scores,
    rank_group_positions,
    unmasked_action_groups,
)
from game.structured_actions import ControlInteraction, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from notation.setup import board_addresses


def choice_label(result, index):
    """Use the record's addresses even when the local route runs backwards."""
    game = result.game
    action = DEFAULT_ACTION_CODEC.decode(index)
    if isinstance(action, ControlInteraction) and (
        game.waiting_for_bm_move3 or game.waiting_for_bm_move_any_2
    ):
        return "Finish marker pickups"
    if isinstance(action, PostInteraction):
        _, post = game.post_context(action.post_slot)
        _, posts = board_addresses(game)
        address = next(addr for addr, slot in posts.items() if slot == action.post_slot)
        if game.turn_phase == TurnPhase.DISPLACEMENT:
            displaced = game.displaced_player
            if post.owner is not None:
                verb = "Lift fallback"
            elif (
                not displaced.played_displaced_shape
                and not displaced.use_optional_displaced_shape
                and action.shape.value
                == ("merchant" if displaced.displaced_shape == "circle" else "trader")
            ):
                verb = "Relocate displaced"
            else:
                verb = "Place extra"
        elif post.owner is None:
            verb = "Put down" if game.current_player.holding_pieces else "Place"
        elif (
            post.owner is game.current_player
            or game.waiting_for_bm_move3
            or game.waiting_for_bm_move_any_2
        ):
            verb = "Pick up"
        else:
            verb = f"Displace seat {result.seat(post.owner.order - 1)} with"
        piece = action.shape.value
        if verb in ("Pick up", "Lift fallback"):
            piece = "merchant" if post.owner_piece_shape == "circle" else "trader"
        return f"{verb} {piece} {address}"
    if isinstance(action, RouteInteraction):
        routes, _ = board_addresses(game)
        code = next(key for key, slot in routes.items() if slot == action.route_slot)
        route = game.selected_map.routes[action.route_slot]
        name = "-".join(city.name for city in route.cities)
        if game.turn_phase == TurnPhase.REPLACE_BONUS_MARKERS:
            return f"{code}: Replace {game.pending_bonus_markers[0]} on {name}"
        outcome = action_label(index, game) if action.interaction_slot else "no optional reward"
        label = f"{code}: Claim {name}: {outcome}"
        if route.bonus_marker:
            label += f"; take {route.bonus_marker.type}"
        if route.permanent_bonus_marker:
            label += f"; permanent {route.permanent_bonus_marker.type}"
        return label
    return action_label(index, game)


def suggestions(game, model, count):
    """Rank the acting seat's current AI choices without selecting or applying one."""
    ranked, _ = ranked_action_values(game, model, use_ai_policy=True)
    return ranked[:count]


def ranked_action_values(game, model, *, observation=None, use_ai_policy=False):
    """Rank choices while leaving diagnostics unfiltered by default."""
    import torch

    if game.game_end:
        return [], []
    if observation is None:
        from ai.observation_encoder import ObservationEncoder

        observation = ObservationEncoder().build(game)
    legal = tuple(observation.legal_action_mask.nonzero().flatten().tolist())
    if use_ai_policy:
        legal = ai_income_favour_indices(game, legal)
        legal = ai_exchange_loop_indices(game, ai_swap_office_indices(game, legal))
    groups = unmasked_action_groups(game, legal)
    with torch.inference_mode():
        scores = model.forward_q(observation.features.float().unsqueeze(0))[0].tolist()
    means = group_mean_scores(scores, groups)
    ranked = rank_group_positions(means, len(groups))
    return [(groups[position], means[position]) for position in ranked], scores
