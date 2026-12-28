"""Convert one verified, recorded interaction into a model-free policy example."""

from dataclasses import dataclass

from ai.observation_encoder import AIObservation, ObservationEncoder
from game.action_groups import unmasked_action_groups
from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_runner import legal_action_indices
from game.structured_actions import PostInteraction
from game.turn_state import TurnPhase


@dataclass(frozen=True)
class ArchiveExample:
    observation: AIObservation
    legal_groups: tuple[tuple[int, ...], ...]
    selected_group: int
    turn_number: int = 0
    family: str = ""


def archive_example(game, action_index, *, encoder=None, eligible_actions=None):
    """Read one pre-action board; caller owns provenance and human-winner filtering."""
    if game.game_end:
        raise ValueError("A finished game has no recorded decision to imitate")
    legal = legal_action_indices(game)
    if type(action_index) is not int or action_index not in legal:
        raise ValueError("The recorded interaction is not legal on this board")
    eligible = legal if eligible_actions is None else tuple(eligible_actions(game, legal))
    if action_index not in eligible:
        return None
    if not set(eligible) <= set(legal):
        raise ValueError("Policy includes an illegal interaction")
    groups = unmasked_action_groups(game, eligible)
    if any(not group for group in groups) or sorted(
        index for group in groups for index in group
    ) != sorted(eligible):
        raise ValueError("Semantic groups must cover every legal interaction exactly once")
    if len(groups) == 1:
        return None

    observation = (encoder if encoder is not None else ObservationEncoder()).build(game)
    mask_indices = tuple(observation.legal_action_mask.nonzero().flatten().tolist())
    if observation.observer_index != game.active_player or mask_indices != legal:
        raise ValueError("Observation does not match the acting seat and its legal interactions")
    group_index = next(i for i, group in enumerate(groups) if action_index in group)
    action = DEFAULT_ACTION_CODEC.decode(action_index)
    family = type(action).__name__
    if game.turn_phase is TurnPhase.ACTIONS and isinstance(action, PostInteraction):
        post = game.post_context(action.post_slot)[1]
        family = (
            "Place"
            if post.owner is None
            else "Move"
            if post.owner is game.current_player
            else "Displace"
        )
    return ArchiveExample(
        observation,
        groups,
        group_index,
        game.turn_number,
        f"{game.turn_phase.value}:{family}",
    )
