"""Model-only Britannia three-player alignment (engine indices stay native).

The larger Britannia board is the canonical catalogue. The one exclusive
three-player route uses otherwise vacant route slot 2 and post slots 0–3.
Padding indices map bijectively onto the remaining vacant canonical slots.
Dynamic city-pair (Swap Office) actions are deliberately left native.
"""

import torch
from torch import nn

from ai.observation_encoder import ObservationEncoder as Encoder
from game.action_schema import ACTION_SPACE_SIZE, POST, ROUTE
from map_data.constants import MAX_POSTS, MAX_ROUTES


LEGACY_MODEL_LAYOUT_VERSION = 1
MODEL_LAYOUT_VERSION = 2


def model_layout_version(metadata, artifact="Model checkpoint"):
    """Missing metadata identifies the historical native layout."""
    version = metadata.get("model_layout_version", LEGACY_MODEL_LAYOUT_VERSION)
    if type(version) is not int or version not in (
        LEGACY_MODEL_LAYOUT_VERSION,
        MODEL_LAYOUT_VERSION,
    ):
        raise ValueError(f"{artifact} uses an unsupported model layout: {version!r}")
    return version


def activate_training_model_layout(model):
    """Opt old weights into layout 2 only at an explicit training entry point."""
    if getattr(model, "model_layout_version", None) == LEGACY_MODEL_LAYOUT_VERSION:
        model.model_layout_version = MODEL_LAYOUT_VERSION
        print(
            "Training model layout upgraded: Britannia stable slots; turn/round inputs disabled. "
            "Existing weights and optimizer state retained."
        )


# Native -> canonical. The unused slots at the tails are also permuted;
# no action number is lost, duplicated, or made legal by this adapter.
CITY_SLOTS = tuple(range(4, 30)) + (0, 1, 2, 3)
ROUTE_SLOTS = (5, 2, *range(6, 13), *range(14, 40), 0, 1, 3, 4, 13)
POST_SLOTS = (
    *range(11, 14),
    *range(4),
    *range(14, 35),
    *range(38, 121),
    *range(4, 11),
    *range(35, 38),
)


def _observation_indices():
    """Canonical gather indices for each fixed-width slot family."""
    indices = list(range(Encoder.FEATURE_SIZE))

    def remap(start, width, mapping):
        assert sorted(mapping) == list(range(len(mapping)))
        for native, canonical in enumerate(mapping):
            begin = start + canonical * width
            source = start + native * width
            indices[begin : begin + width] = range(source, source + width)

    city_start = Encoder.GAME_SIZE + Encoder.MAX_PLAYERS * Encoder.PLAYER_SIZE
    route_start = city_start + Encoder.MAX_CITIES * Encoder.CITY_SIZE
    remap(city_start, Encoder.CITY_SIZE, CITY_SLOTS)
    remap(route_start, Encoder.ROUTE_SIZE, ROUTE_SLOTS)
    remap(Encoder.MOVE_SNAPSHOT_START, Encoder.MAX_POSTS_PER_ROUTE * 2, ROUTE_SLOTS)
    remap(Encoder.ROUTE_REWARD_HISTORY_START, 2, ROUTE_SLOTS)
    remap(Encoder.ROUTE_FACTS_START, 3, ROUTE_SLOTS)
    return indices


def _action_indices():
    """Gather canonical scores back in native engine/action-target order."""
    indices = list(range(ACTION_SPACE_SIZE))
    for offset in (POST.start, POST.start + MAX_POSTS):
        for native, canonical in enumerate(POST_SLOTS):
            indices[offset + native] = offset + canonical
    for offset, width in (
        (ROUTE.start, 1),
        (ROUTE.start + MAX_ROUTES, 2),
        (ROUTE.start + MAX_ROUTES * 3, 4),
    ):
        for native, canonical in enumerate(ROUTE_SLOTS):
            begin = offset + native * width
            source = offset + canonical * width
            indices[begin : begin + width] = range(source, source + width)
    assert sorted(indices) == list(range(ACTION_SPACE_SIZE))
    return indices


class BritanniaSlotAlignment(nn.Module):
    """Align Britannia 3-player slots and suppress absolute time for all boards.

    Nonpersistent buffers follow the module's device without changing checkpoint
    tensor names or optimizer parameter ordering.
    """

    def __init__(self):
        super().__init__()
        city_start = Encoder.GAME_SIZE + Encoder.MAX_PLAYERS * Encoder.PLAYER_SIZE
        route_start = city_start + Encoder.MAX_CITIES * Encoder.CITY_SIZE
        endpoints = [
            route_start + route * Encoder.ROUTE_SIZE + endpoint
            for route in range(Encoder.MAX_ROUTES)
            for endpoint in (1, 2)
        ]
        workflow_start = Encoder.MOVE_SNAPSHOT_START - Encoder.WORKFLOW_SIZE
        self.displacement_route_column = workflow_start + Encoder.MAX_HELD_PIECES * 3 + 6
        self.register_buffer(
            "observation_indices", torch.tensor(_observation_indices()), persistent=False
        )
        self.register_buffer("action_indices", torch.tensor(_action_indices()), persistent=False)
        self.register_buffer("endpoint_columns", torch.tensor(endpoints), persistent=False)
        self.register_buffer(
            "route_ids", torch.tensor([0, *(slot + 1 for slot in ROUTE_SLOTS)]), persistent=False
        )

    def encode(self, observation):
        affected = (observation[..., 0] == 3) & (observation[..., 1] == 3)
        canonical = observation.index_select(-1, self.observation_indices)
        endpoints = canonical.index_select(-1, self.endpoint_columns)
        canonical.index_copy_(
            -1, self.endpoint_columns, torch.where(endpoints == 0, endpoints, endpoints + 4)
        )
        # The original displacement route is a one-based native route ID,
        # unlike the route rows which were moved by the gather above.
        route = canonical[..., self.displacement_route_column]
        canonical[..., self.displacement_route_column] = self.route_ids[
            route.long().clamp(0, Encoder.MAX_ROUTES)
        ].to(route.dtype)
        aligned = torch.where(affected.unsqueeze(-1), canonical, observation)
        # Synthetic starting positions make absolute game-time counters
        # misleading. Keep raw counters in engine observations/records, but
        # never expose them to layout-2 models.
        aligned[..., 2:4] = 0
        return aligned, affected

    def native_scores(self, scores, affected):
        return torch.where(
            affected.unsqueeze(-1), scores.index_select(-1, self.action_indices), scores
        )
