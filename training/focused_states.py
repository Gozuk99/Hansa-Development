"""Bounded, legal focused starting positions; never play a model or save a pool."""

from copy import deepcopy
from dataclasses import dataclass

from game.action_codec import DEFAULT_ACTION_CODEC
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import PieceShape, PostInteraction, RouteInteraction
from tools.check_move_claim_pairs import _regional_discovery, _verify_pair
from tools.generate_move_claim_early import generate_regional_case, regional_transitions
from training.balanced_state_generator import (
    BalancedGenerationRequest,
    EndingCondition,
    MoveContinuationScenario,
    generate_balanced_state,
)
from training.targeted_state_generator import StateGenerationError
from training.upgrade_practice import generate_early_upgrade_claim


@dataclass(frozen=True)
class FocusedStart:
    game: object
    stage: str
    label: str
    proof: tuple[int, ...]
    alternatives: tuple[int, ...]
    alternate_proof: tuple[int, ...] = ()


def _move_claim_start(slot, seed, profile):
    if profile is None or profile.name not in {"mid", "late", "end"}:
        raise ValueError("Focused Move requires an existing Mid/Late/End maturity profile")
    capacity = 3 + slot.occurrence % 2
    generated = generate_balanced_state(
        BalancedGenerationRequest(
            seed=seed,
            map_num=slot.map_num,
            player_count=slot.player_count,
            ending_condition=EndingCondition.NEAR_SCORE,
            score_range=profile.score_range,
            development_range=profile.development_range,
            bonus_markers_remaining=profile.bonus_markers_remaining,
            completed_cities_below_limit=profile.completed_cities_below_limit,
            starting_position=profile.starting_position,
            prepared_routes_one_short=True,
            round_range=profile.round_range,
            move_continuation_scenario=MoveContinuationScenario.MOVE_TO_CLAIM,
            move_capacity=capacity,
            move_held_piece_count=capacity,
        ),
        max_attempts=32,
    )
    game = generated.game
    trial = deepcopy(game)
    actor = trial.current_player
    route = trial.selected_map.routes[generated.move_target_route_index]
    if len(actor.holding_pieces) != actor.book or actor.book != capacity:
        raise StateGenerationError("Focused Move does not hold its full capacity")
    actions = []
    first_alternatives = ()
    while actor.holding_pieces:
        shape = PieceShape.MERCHANT if actor.holding_pieces[0][0] == "circle" else PieceShape.TRADER
        legal = tuple(trial.get_legal_actions())
        choices = [
            action
            for action in legal
            if isinstance(action, PostInteraction)
            and action.shape is shape
            and trial.post_context(action.post_slot)[0] is route
        ]
        if not choices:
            raise StateGenerationError("Focused Move cannot legally fill its target")
        if not actions:
            first_alternatives = tuple(
                DEFAULT_ACTION_CODEC.encode(action)
                for action in legal
                if isinstance(action, PostInteraction)
                and trial.post_context(action.post_slot)[0] is not route
            )
        action = choices[0]
        actions.append(DEFAULT_ACTION_CODEC.encode(action))
        trial.apply_structured_action(action)
    claims = [
        action
        for action in trial.get_legal_actions()
        if isinstance(action, RouteInteraction)
        and action.route_slot == generated.move_target_route_index
    ]
    if not claims or not first_alternatives:
        raise StateGenerationError("Focused Move needs a claim and an alternate destination")
    actions.append(DEFAULT_ACTION_CODEC.encode(claims[0]))
    return FocusedStart(
        game,
        profile.name,
        f"move_to_claim_book{capacity}",
        tuple(actions),
        first_alternatives,
    )


def generate_focused_start(slot, seed, *, move_profile=None):
    """Return one validated start and a useful witness, not a prescribed move."""
    if not slot.focused:
        raise ValueError("A normal slot does not request a focused start")
    if slot.family == "early_upgrade":
        result = generate_early_upgrade_claim(slot.map_num, slot.player_count, seed=seed)
        if result is None:
            raise StateGenerationError("No bounded early upgrade claim for this seed")
        claim, game = result
        start = FocusedStart(
            game,
            claim["stage"],
            f"upgrade_{claim['upgrade'].lower()}",
            (claim["action_index"],),
            (claim["alternate_action_index"],),
        )
    elif slot.family == "regional_move_to_claim":
        transitions = regional_transitions(slot.player_count)
        origin, target = transitions[slot.occurrence % len(transitions)]
        case = generate_regional_case(slot.player_count, seed, origin, target)
        if case is None:
            raise StateGenerationError("No bounded regional Move-to-Claim for this seed")
        game, pair = _verify_pair(case)
        _regional_discovery(game, pair, origin, target)
        start = FocusedStart(
            game,
            pair["phase"],
            f"regional_{origin.lower()}_to_{(target or 'England').lower()}",
            tuple(pair["move_and_claim"]),
            (),
            tuple(pair["other_move"]),
        )
    elif slot.family == "move_to_claim":
        start = _move_claim_start(slot, seed, move_profile)
    else:
        raise ValueError(f"Unknown focused family: {slot.family}")
    validate_loaded_game(start.game)
    if (start.game.map_num, len(start.game.players)) != (slot.map_num, slot.player_count):
        raise StateGenerationError("Focused generator changed its planned board or player count")
    return start
