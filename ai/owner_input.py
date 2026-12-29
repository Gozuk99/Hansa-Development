"""Optional categorical owner encoding; the engine observation remains unchanged."""

import hashlib

import torch
from torch import nn

from ai.hidden_width import validate as validate_hidden_width, widths as hidden_widths
from ai.observation_schema import OBSERVATION_SIZE, OBSERVATION_SCHEMA_VERSION
from ai.slot_alignment import MODEL_LAYOUT_VERSION

SCALAR = 1
EXPANDED = 2


def _columns():
    # Exact v6 relative-owner slots validated by the controlled encoding pilot.
    result = [4, *range(19, 24)]
    for i in range(30):
        start = 305 + i * 78
        result.extend(start + j for j in range(4, 8))
        result.extend(start + 13 + 7 * j for j in range(10))
    for i in range(40):
        start = 2645 + i * 38
        result.extend(start + j for j in range(8, 18))
        result.extend(start + 20 + 4 * j for j in range(5))
    result.extend(4165 + 8 + 3 * i for i in range(4))
    result.extend(4198 + 1 + 3 * i for i in range(5))
    result.append(4198 + 23)
    result.extend(4198 + 28 + 3 * i for i in range(5))
    result.extend(range(4241, 4641, 2))
    assert OBSERVATION_SCHEMA_VERSION == 6 and len(result) == len(set(result)) == 1241
    return tuple(result)


OWNER_COLUMNS = _columns()
# Layout 2 always masks elapsed turn and round to zero. Omit those two
# dead columns only from the expanded internal representation.
ORDINARY_COLUMNS = tuple(sorted(set(range(OBSERVATION_SIZE)) - set(OWNER_COLUMNS) - {2, 3}))
EXPANDED_WIDTH = len(ORDINARY_COLUMNS) + 5 * len(OWNER_COLUMNS)
assert EXPANDED_WIDTH == 9831
FINGERPRINT = hashlib.sha256(
    repr((ORDINARY_COLUMNS, OWNER_COLUMNS, (1, 2, 3, 4, 5))).encode()
).hexdigest()


def metadata(version):
    if version == SCALAR:
        # Keep every existing scalar artifact byte-contract compatible.
        return {}
    if version != EXPANDED:
        raise ValueError("Unsupported owner input encoding")
    return {
        "owner_input_version": EXPANDED,
        "owner_input_width": EXPANDED_WIDTH,
        "owner_input_fingerprint": FINGERPRINT,
    }


def validate(checkpoint, artifact="Model checkpoint", *, require_weight=True):
    keys = ("owner_input_version", "owner_input_width", "owner_input_fingerprint")
    values = {key: checkpoint[key] for key in keys if key in checkpoint}
    if not values:
        version, width = SCALAR, checkpoint.get("observation_size")
    elif values == metadata(EXPANDED) and type(values["owner_input_version"]) is int:
        version, width = EXPANDED, EXPANDED_WIDTH
        if (
            checkpoint.get("observation_schema_version") != OBSERVATION_SCHEMA_VERSION
            or checkpoint.get("observation_size") != OBSERVATION_SIZE
            or checkpoint.get("model_layout_version") != MODEL_LAYOUT_VERSION
        ):
            raise ValueError(f"{artifact} expanded owners require aligned v6 observations")
    else:
        raise ValueError(f"{artifact} has an unsupported or incomplete owner input encoding")
    hidden_version = validate_hidden_width(checkpoint, artifact)
    first_hidden_width = hidden_widths(hidden_version)[0]
    state_dict = checkpoint.get("state_dict")
    weight = state_dict.get("layer1.weight") if isinstance(state_dict, dict) else None
    if isinstance(weight, torch.Tensor) and weight.ndim == 2 and weight.shape[1] != width:
        raise ValueError(f"{artifact} observation metadata does not match its input-layer width")
    if (require_weight or version == EXPANDED) and (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.shape != (first_hidden_width, width)
    ):
        raise ValueError(f"{artifact} observation metadata does not match its input-layer width")
    return version


class ExpandedOwners(nn.Module):
    """One flag for each relative owner, all zero when empty; shapes stay scalar."""

    def __init__(self):
        super().__init__()
        self.register_buffer("owner_columns", torch.tensor(OWNER_COLUMNS), persistent=False)
        self.register_buffer("ordinary_columns", torch.tensor(ORDINARY_COLUMNS), persistent=False)
        self.register_buffer("owner_values", torch.arange(1, 6), persistent=False)

    def forward(self, observation):
        values = observation.index_select(-1, self.owner_columns)
        flags = (values.unsqueeze(-1) == self.owner_values).flatten(-2).to(observation.dtype)
        return torch.cat((observation.index_select(-1, self.ordinary_columns), flags), dim=-1)

    def expand_weight(self, weight):
        ordinary = weight.index_select(-1, self.ordinary_columns)
        owners = weight.index_select(-1, self.owner_columns)
        flags = (owners.unsqueeze(-1) * self.owner_values).flatten(-2)
        return torch.cat((ordinary, flags), dim=-1)
