"""Copy a trusted version-5 Hansa model or training checkpoint to version 6."""

import argparse
import os
from pathlib import Path
import pickle
import sys
from tempfile import NamedTemporaryFile

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.ai_model import MODEL_CHECKPOINT_FORMAT, MODEL_CHECKPOINT_VERSION  # noqa: E402
from ai.observation_schema import (  # noqa: E402
    LEGACY_OBSERVATION_SCHEMA_V5_FINGERPRINT,
    LEGACY_OBSERVATION_SIZE_V5,
    OBSERVATION_SIZE,
    observation_schema_metadata,
)
from game.action_schema import ACTION_SPACE_SIZE, validate_action_schema_metadata  # noqa: E402
from training.self_play import (  # noqa: E402
    TRAINING_CHECKPOINT_FORMAT,
    TRAINING_CHECKPOINT_VERSION,
)


# Version-3 HansaNN tensor shapes and Adam group order. The offline tool does
# not instantiate a network or auto-select a GPU to inspect a copy.
_MODEL_SHAPES = {
    "layer1.weight": (2048, LEGACY_OBSERVATION_SIZE_V5),
    "layer1.bias": (2048,),
    "layer2.weight": (1024, 2048),
    "layer2.bias": (1024,),
    "layer3.weight": (ACTION_SPACE_SIZE, 1024),
    "layer3.bias": (ACTION_SPACE_SIZE,),
    "shared_layer3.weight": (1024, 1024),
    "shared_layer3.bias": (1024,),
    "policy_head.weight": (ACTION_SPACE_SIZE, 1024),
    "policy_head.bias": (ACTION_SPACE_SIZE,),
}
_GROUP_NAMES = (tuple(_MODEL_SHAPES)[:-2], tuple(_MODEL_SHAPES)[-2:])


def _validate_tensor(value, shape, name):
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != shape
        or value.layout != torch.strided
        or value.dtype != torch.float32
    ):
        raise ValueError(f"Invalid tensor shape or type for {name}")


def _migrate_optimizer(optimizer):
    groups = optimizer["param_groups"]
    if len(groups) != len(_GROUP_NAMES):
        raise ValueError("Expected the Q/trunk and policy Adam groups")
    name_by_id = {}
    amsgrad_by_id = {}
    first_id = groups[0]["params"][0]
    for group, names in zip(groups, _GROUP_NAMES, strict=True):
        for parameter_id, name in zip(group["params"], names, strict=True):
            if type(parameter_id) is not int or parameter_id in name_by_id:
                raise ValueError("Invalid or duplicate Adam parameter ID")
            name_by_id[parameter_id] = name
            amsgrad_by_id[parameter_id] = bool(group.get("amsgrad"))
    entries = dict(optimizer["state"])
    for parameter_id, values in entries.items():
        if type(parameter_id) is not int or parameter_id not in name_by_id:
            raise ValueError("Adam state refers to an unknown parameter")
        name = name_by_id[parameter_id]
        moments = {"exp_avg", "exp_avg_sq"}
        if amsgrad_by_id[parameter_id]:
            moments.add("max_exp_avg_sq")
        if set(values) != moments | {"step"}:
            raise ValueError(f"Incomplete or unexpected Adam moments for {name}")
        step = values["step"]
        if (
            not isinstance(step, torch.Tensor)
            or step.ndim != 0
            or not step.is_floating_point()
            or not torch.isfinite(step)
            or step < 0
            or step != step.floor()
        ):
            raise ValueError(f"Invalid Adam step for {name}")
        for moment in moments:
            _validate_tensor(values[moment], _MODEL_SHAPES[name], f"{name} Adam {moment}")
        if parameter_id == first_id:
            entries[parameter_id] = {
                key: _expand(value) if key in moments else value for key, value in values.items()
            }
    return {**optimizer, "state": entries}


def _expand(value):
    if not isinstance(value, torch.Tensor) or value.shape != (2048, LEGACY_OBSERVATION_SIZE_V5):
        raise ValueError("Expected a version-5 input-layer tensor")
    expanded = value.new_zeros((value.shape[0], OBSERVATION_SIZE))
    expanded[:, :LEGACY_OBSERVATION_SIZE_V5].copy_(value)
    return expanded


def migrate_payload(checkpoint):
    """Preserve all fields except the input layer, its moments, and observation metadata."""
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a Hansa checkpoint dictionary")
    if (
        checkpoint.get("observation_schema_version") != 5
        or checkpoint.get("observation_size") != LEGACY_OBSERVATION_SIZE_V5
        or checkpoint.get("observation_schema_fingerprint")
        != LEGACY_OBSERVATION_SCHEMA_V5_FINGERPRINT
        or checkpoint.get("model_checkpoint_format") != MODEL_CHECKPOINT_FORMAT
        or checkpoint.get("model_checkpoint_version") != MODEL_CHECKPOINT_VERSION
    ):
        raise ValueError("Expected a current-format Hansa version-5 model or training checkpoint")
    validate_action_schema_metadata(checkpoint, "Source checkpoint")
    converted = dict(checkpoint)
    state = dict(checkpoint["state_dict"])
    if set(state) != set(_MODEL_SHAPES):
        raise ValueError("Missing or unexpected model tensors")
    for name, shape in _MODEL_SHAPES.items():
        _validate_tensor(state[name], shape, name)
    state["layer1.weight"] = _expand(state["layer1.weight"])
    converted["state_dict"] = state

    if "training_checkpoint_format" in checkpoint or "optimizer_state_dict" in checkpoint:
        if (
            checkpoint.get("training_checkpoint_format") != TRAINING_CHECKPOINT_FORMAT
            or checkpoint.get("training_checkpoint_version") != TRAINING_CHECKPOINT_VERSION
        ):
            raise ValueError("Expected the current Hansa training checkpoint format")
        converted["optimizer_state_dict"] = _migrate_optimizer(checkpoint["optimizer_state_dict"])
    converted.update(observation_schema_metadata())
    return converted


def migrate_file(source, destination):
    """Write one new copy, refusing to replace any existing path."""
    if os.path.lexists(destination):
        raise FileExistsError(f"Destination already exists: {destination}")
    try:
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    except EOFError as error:
        raise ValueError("The source checkpoint is empty or truncated.") from error
    converted = migrate_payload(checkpoint)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
            temporary = Path(output.name)
            torch.save(converted, output)
        # Same-directory hard link publishes the complete file without replacing anything.
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="trusted version-5 model or training checkpoint")
    parser.add_argument(
        "destination", type=Path, help="new path; existing files are never replaced"
    )
    args = parser.parse_args(argv)
    try:
        migrate_file(args.source, args.destination)
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        IndexError,
        pickle.UnpicklingError,
    ) as error:
        parser.exit(1, f"Migration failed: {error}\n")
    print(f"Saved version-6 copy to {args.destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
