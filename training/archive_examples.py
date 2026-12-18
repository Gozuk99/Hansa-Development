"""Convert one verified, recorded interaction into a model-free policy example."""

from dataclasses import dataclass

from ai.observation_encoder import AIObservation, ObservationEncoder
from game.action_groups import unmasked_action_groups
from game.game_runner import legal_action_indices


@dataclass(frozen=True)
class ArchiveExample:
    observation: AIObservation
    legal_groups: tuple[tuple[int, ...], ...]
    selected_group: int


def archive_example(game, action_index, *, encoder=None):
    """Read one pre-action board; caller owns provenance and human-winner filtering."""
    if game.game_end:
        raise ValueError("A finished game has no recorded decision to imitate")
    legal = legal_action_indices(game)
    if type(action_index) is not int or action_index not in legal:
        raise ValueError("The recorded interaction is not legal on this board")
    groups = unmasked_action_groups(game, legal)
    if any(not group for group in groups) or sorted(
        index for group in groups for index in group
    ) != sorted(legal):
        raise ValueError("Semantic groups must cover every legal interaction exactly once")
    if len(groups) == 1:
        return None

    observation = (encoder if encoder is not None else ObservationEncoder()).build(game)
    mask_indices = tuple(observation.legal_action_mask.nonzero().flatten().tolist())
    if observation.observer_index != game.active_player or mask_indices != legal:
        raise ValueError("Observation does not match the acting seat and its legal interactions")
    group_index = next(i for i, group in enumerate(groups) if action_index in group)
    return ArchiveExample(observation, groups, group_index)
