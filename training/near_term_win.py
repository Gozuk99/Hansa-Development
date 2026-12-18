"""Standalone, fixed-seed proof of a two-paid-action win (issue #71)."""

from copy import deepcopy
from dataclasses import dataclass
from random import Random

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_info import Game
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from training.balanced_state_generator import (
    BalancedGenerationRequest,
    EndingCondition,
    _ensure_move_capacity,
    _ensure_move_origin_posts,
    generate_balanced_state,
)
from training.targeted_state_generator import StateGenerationError


@dataclass(frozen=True)
class NearTermWin:
    game: Game
    target_route_slot: int
    action_indices: tuple[int, ...]


def _play_witness(game, route_slot, origins, ending_condition):
    """Use only real legal actions on a copy; return the proof, not an objective."""
    clone = deepcopy(game)
    actor = clone.current_player
    actor.messages_enabled = False
    target = clone.selected_map.routes[route_slot]
    action_indices = []
    start_paid = actor.paid_actions_spent_this_turn

    def play(action):
        if action not in clone.get_legal_actions():
            return False
        action_indices.append(DEFAULT_ACTION_CODEC.encode(action))
        clone.apply_structured_action(action)
        return True

    for slot in origins:
        _, post = clone.post_context(slot)
        shape = PieceShape.MERCHANT if post.owner_piece_shape == "circle" else PieceShape.TRADER
        if not play(PostInteraction(slot, shape)):
            return None
    for slot, (_, post) in enumerate(clone._post_catalogue):
        if post not in target.posts:
            continue
        shape = PieceShape.MERCHANT if post.required_shape == "circle" else PieceShape.TRADER
        if not play(PostInteraction(slot, shape)):
            return None
    if (
        clone.game_end
        or actor.paid_actions_spent_this_turn - start_paid != 1
        or not play(RouteInteraction(route_slot, 0))
    ):
        return None
    if (
        not clone.game_end
        or actor.paid_actions_spent_this_turn - start_paid != 2
        or clone.current_full_cities_count >= clone.selected_map.max_full_cities
        or clone.end_the_game() != [actor]
    ):
        return None
    if ending_condition is EndingCondition.NEAR_BONUS_MARKERS:
        expected_end = clone.bonus_pool_exhausted_during_claim and all(
            player.score < 20 for player in clone.players
        )
    else:
        expected_end = (
            not clone.bonus_pool_exhausted_during_claim
            and actor.score >= 20
            and all(other.score < 20 for other in clone.players if other is not actor)
        )
    return tuple(action_indices) if expected_end else None


def generate_near_term_win(
    seed,
    *,
    capacity=4,
    player_count=3,
    max_attempts=60,
    ending_condition=EndingCondition.NEAR_SCORE,
):
    """Build a close Base-map witness with Income as a distractor."""
    ending_condition = EndingCondition(ending_condition)
    if ending_condition not in (EndingCondition.NEAR_SCORE, EndingCondition.NEAR_BONUS_MARKERS):
        raise ValueError("witness supports only score and bonus-marker endings")
    marker_finish = ending_condition is EndingCondition.NEAR_BONUS_MARKERS
    if capacity not in (2, 3, 4, 5) or max_attempts < 1:
        raise ValueError("capacity must be 2–5 and max_attempts must be positive")

    if player_count not in (3, 4, 5):
        raise ValueError("player_count must be 3–5")

    for attempt in range(max_attempts):
        attempt_seed = seed + attempt * 1_000_003
        try:
            generated = generate_balanced_state(
                BalancedGenerationRequest(
                    seed=attempt_seed,
                    map_num=1,
                    player_count=player_count,
                    ending_condition=ending_condition,
                    score_range=(17, 17) if marker_finish else (19, 19),
                    bonus_markers_remaining=0 if marker_finish else 3,
                    prepare_ending_condition=False,
                    development_range=(4, 6),
                ),
                max_attempts=3,
            )
        except StateGenerationError:
            continue
        game = generated.game
        actor = game.current_player
        if (
            game.turn_phase is not TurnPhase.ACTIONS
            or actor.actions_remaining != 2
            or not any(isinstance(action, IncomeInteraction) for action in game.get_legal_actions())
            or not _ensure_move_capacity(actor, capacity)
        ):
            continue

        rng = Random(attempt_seed)
        routes = [
            slot
            for slot, route in enumerate(game.selected_map.routes)
            if 2 <= len(route.posts) <= capacity
            and all(post.owner is None for post in route.posts)
            and (route.bonus_marker is not None) == marker_finish
            and not route.has_permanent_bm_type
            and actor in (controllers := [city.get_controller() for city in route.cities])
            and all(controller is None or controller is actor for controller in controllers)
        ]
        rng.shuffle(routes)
        for route_slot in routes:
            candidate = deepcopy(game)
            route = candidate.selected_map.routes[route_slot]
            origins = _ensure_move_origin_posts(
                candidate,
                candidate.current_player,
                rng,
                [post.required_shape or "square" for post in route.posts],
                excluded_route=route,
                target_region=route.region,
            )
            if origins is None or not any(
                isinstance(action, IncomeInteraction) for action in candidate.get_legal_actions()
            ):
                continue
            scores = candidate.projected_scores()
            if max(scores) - min(scores) > 3:
                continue
            if marker_finish:
                actor_seat = candidate.current_player_index
                rival_score = max(score for seat, score in enumerate(scores) if seat != actor_seat)
                if scores[actor_seat] > rival_score or any(
                    other.bonus_marker is not None
                    and other.is_controlled_by(candidate.current_player)
                    for other in candidate.selected_map.routes
                ):
                    continue
            slots = {post: index for index, (_, post) in enumerate(candidate._post_catalogue)}
            proof = _play_witness(
                candidate, route_slot, [slots[post] for post in origins], ending_condition
            )
            if proof is None:
                continue
            validate_game(candidate)
            validate_loaded_game(candidate)
            return NearTermWin(candidate, route_slot, proof)
    raise StateGenerationError(
        f"No two-paid-action {ending_condition.value} win for seed {seed} within {max_attempts} attempts"
    )
