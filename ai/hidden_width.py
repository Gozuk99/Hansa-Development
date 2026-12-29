"""Optional wider hidden trunk; absent metadata preserves historical narrow checkpoints."""

import torch

NARROW = 0
WIDE = 1
NARROW_WIDTHS = (2048, 1024, 1024)
WIDE_WIDTHS = (6144, 3072, 1536)
KEY = "hidden_width_version"
WIDTHS_KEY = "hidden_widths"


def widths(version):
    if version == NARROW:
        return NARROW_WIDTHS
    if version == WIDE:
        return WIDE_WIDTHS
    raise ValueError("Unsupported hidden width version")


def metadata(version):
    if version == NARROW:
        return {}
    return {KEY: WIDE, WIDTHS_KEY: list(widths(version))}


def version(checkpoint, artifact="Model checkpoint"):
    present = {key: checkpoint[key] for key in (KEY, WIDTHS_KEY) if key in checkpoint}
    if not present:
        return NARROW
    if present != metadata(WIDE) or type(present[KEY]) is not int:
        raise ValueError(f"{artifact} has unsupported or incomplete hidden width metadata")
    return WIDE


def validate(checkpoint, artifact="Model checkpoint"):
    kind = version(checkpoint, artifact)
    if kind == NARROW:
        return kind
    if (
        checkpoint.get("owner_input_version") != 2
        or checkpoint.get("post_symmetry_version", 0) != 0
    ):
        raise ValueError(f"{artifact} wide model requires expanded native-post observations")
    a, b, c = WIDE_WIDTHS
    shape_by_name = {
        "layer1.weight": (a, 9831),
        "layer1.bias": (a,),
        "layer2.weight": (b, a),
        "layer2.bias": (b,),
        "shared_layer3.weight": (c, b),
        "shared_layer3.bias": (c,),
        "layer3.weight": (768, c),
        "layer3.bias": (768,),
        "policy_head.weight": (768, c),
        "policy_head.bias": (768,),
    }
    state = checkpoint.get("state_dict")
    for name, shape in shape_by_name.items():
        tensor = state.get(name) if isinstance(state, dict) else None
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise ValueError(f"{artifact} hidden width metadata does not match {name}")
    return kind
