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
    StartingPosition,
    _ensure_move_capacity,
    _ensure_move_origin_posts,
    _place_staged_piece,
    generate_balanced_state,
)
from training.targeted_state_generator import StateGenerationError
from training.upgrade_practice import ABILITIES, available_upgrade_claims


@dataclass(frozen=True)
class NearTermWin:
    game: Game
    target_route_slot: int
    action_indices: tuple[int, ...]


def _play_witness(game, route_slot, origins, ending_condition, *, claim_outcome=0):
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
        or not play(RouteInteraction(route_slot, claim_outcome))
    ):
        return None
    if (
        not clone.game_end
        or actor.paid_actions_spent_this_turn - start_paid != 2
        or clone.end_the_game() != [actor]
    ):
        return None
    cities_full = clone.current_full_cities_count >= clone.selected_map.max_full_cities
    marker_end = clone.bonus_pool_exhausted_during_claim
    score_end = any(player.score >= 20 for player in clone.players)
    if ending_condition is EndingCondition.NEAR_COMPLETED_CITIES:
        expected_end = cities_full and not marker_end and not score_end
    elif ending_condition is EndingCondition.NEAR_BONUS_MARKERS:
        expected_end = marker_end and not cities_full and not score_end
    else:
        expected_end = (
            not marker_end
            and not cities_full
            and actor.score >= 20
            and all(other.score < 20 for other in clone.players if other is not actor)
        )
    return tuple(action_indices) if expected_end else None


def _completed_city_targets(game, capacity):
    """The balanced generator already sets up an office claim one city short."""
    actor = game.current_player
    legal_actions = game.get_legal_actions()
    for slot, route in enumerate(game.selected_map.routes):
        if (
            not 2 <= len(route.posts) <= capacity
            or not route.is_controlled_by(actor)
            or any(post.owner_piece_shape != "square" for post in route.posts)
            or route.bonus_marker is not None
            or route.has_permanent_bm_type
        ):
            continue
        for endpoint, city in enumerate(route.cities, 1):
            vacancies = [office.shape for office in city.offices if office.controller is None]
            claim = RouteInteraction(slot, endpoint)
            if vacancies == ["square"] and claim in legal_actions:
                yield slot, endpoint


def _add_upgrade_distractor(game, target_slot, origins, ending_condition, claim_outcome, proof):
    """Stage one useful but nonterminal alternative without changing the proven win."""
    routes = [
        slot
        for slot, route in enumerate(game.selected_map.routes)
        if slot != target_slot
        and route.bonus_marker is None
        and not route.has_permanent_bm_type
        and all(not post.is_owned() for post in route.posts)
        and game.check_brown_blue_priv(route)
        and (
            ending_condition is not EndingCondition.NEAR_SCORE
            or all(city.get_controller() is None for city in route.cities)
        )
    ]
    Random(game.seed).shuffle(routes)
    original_scores = game.projected_scores()
    for slot in routes:
        if not any(
            ability in ABILITIES
            for city in game.selected_map.routes[slot].cities
            for ability in city.upgrade_city_type
        ):
            continue
        candidate = deepcopy(game)
        actor = candidate.current_player
        route = candidate.selected_map.routes[slot]
        if not all(
            _place_staged_piece(actor, post, post.required_shape or "square")
            for post in route.posts
        ):
            continue
        legal = candidate.get_legal_actions()
        if not any(isinstance(action, IncomeInteraction) for action in legal):
            continue
        upgrade_indices = [
            DEFAULT_ACTION_CODEC.encode(action)
            for action in legal
            if isinstance(action, RouteInteraction)
            and action.route_slot == slot
            and action.interaction_slot >= 3
        ]
        if not upgrade_indices or candidate.projected_scores() != original_scores:
            continue
        quiet = deepcopy(candidate)
        quiet.current_player.messages_enabled = False
        for upgrade in available_upgrade_claims(quiet, upgrade_indices):
            trial = deepcopy(quiet)
            player = trial.current_player
            before = player.paid_actions_spent_this_turn
            trial.apply_ai_action(upgrade["action_index"])
            if (
                trial.game_end
                or trial.game_end_pending_immediate_resolution
                or trial.current_player is not player
                or trial.turn_phase is not TurnPhase.ACTIONS
                or player.paid_actions_spent_this_turn - before != 1
            ):
                continue
            new_proof = _play_witness(
                candidate, target_slot, origins, ending_condition, claim_outcome=claim_outcome
            )
            if new_proof == proof:
                return candidate
    return None


def generate_near_term_win(
    seed,
    *,
    capacity=4,
    player_count=3,
    map_num=1,
    max_attempts=60,
    ending_condition=EndingCondition.NEAR_SCORE,
    include_upgrade_distractor=False,
):
    """Build a close two-action witness, optionally adding a legal upgrade alternative."""
    ending_condition = EndingCondition(ending_condition)
    marker_finish = ending_condition is EndingCondition.NEAR_BONUS_MARKERS
    city_finish = ending_condition is EndingCondition.NEAR_COMPLETED_CITIES
    if capacity not in (2, 3, 4, 5) or max_attempts < 1:
        raise ValueError("capacity must be 2–5 and max_attempts must be positive")

    if map_num not in (1, 2, 3):
        raise ValueError("map_num must be 1–3")
    if player_count not in (3, 4, 5):
        raise ValueError("player_count must be 3–5")

    if city_finish:
        score_range = (12, 17)
    elif marker_finish:
        score_range = (17, 17)
    else:
        score_range = (19, 19)

    for attempt in range(max_attempts):
        attempt_seed = seed + attempt * 1_000_003
        try:
            generated = generate_balanced_state(
                BalancedGenerationRequest(
                    seed=attempt_seed,
                    map_num=map_num,
                    player_count=player_count,
                    ending_condition=ending_condition,
                    score_range=score_range,
                    bonus_markers_remaining=0 if marker_finish else 3,
                    prepare_ending_condition=city_finish,
                    starting_position=(
                        StartingPosition.TWO_DECISIONS_BEFORE
                        if city_finish
                        else StartingPosition.ONE_ROUND_BEFORE
                    ),
                    development_range=(6, 12) if city_finish else (4, 6),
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
        routes = (
            list(_completed_city_targets(game, capacity))
            if city_finish
            else [
                (slot, 0)
                for slot, route in enumerate(game.selected_map.routes)
                if 2 <= len(route.posts) <= capacity
                and all(post.owner is None for post in route.posts)
                and (route.bonus_marker is not None) == marker_finish
                and not route.has_permanent_bm_type
                and actor in (controllers := [city.get_controller() for city in route.cities])
                and all(controller is None or controller is actor for controller in controllers)
            ]
        )
        rng.shuffle(routes)
        for route_slot, claim_outcome in routes:
            candidate = deepcopy(game)
            route = candidate.selected_map.routes[route_slot]
            if city_finish:
                # Put the prepared route's squares back in stock. A real Move must finish it.
                for post in route.posts:
                    post.owner = post.owner_piece_shape = None
                candidate.current_player.general_stock_squares += len(route.posts)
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
            if marker_finish or city_finish:
                actor_seat = candidate.current_player_index
                rival_score = max(score for seat, score in enumerate(scores) if seat != actor_seat)
                if scores[actor_seat] > rival_score:
                    continue
            if marker_finish and any(
                other.bonus_marker is not None and other.is_controlled_by(candidate.current_player)
                for other in candidate.selected_map.routes
            ):
                continue
            slots = {post: index for index, (_, post) in enumerate(candidate._post_catalogue)}
            origin_slots = [slots[post] for post in origins]
            proof = _play_witness(
                candidate,
                route_slot,
                origin_slots,
                ending_condition,
                claim_outcome=claim_outcome,
            )
            if proof is None:
                continue
            if include_upgrade_distractor:
                candidate = _add_upgrade_distractor(
                    candidate, route_slot, origin_slots, ending_condition, claim_outcome, proof
                )
                if candidate is None:
                    continue
            validate_game(candidate)
            validate_loaded_game(candidate)
            return NearTermWin(candidate, route_slot, proof)
    qualifier = " with an upgrade distractor" if include_upgrade_distractor else ""
    raise StateGenerationError(
        f"No two-paid-action {ending_condition.value} win{qualifier} for seed {seed} "
        f"within {max_attempts} attempts"
    )
