"""Shared inference model for Hansa Teutonica."""

from pathlib import Path
import tempfile
from typing import NamedTuple
import warnings

import torch
import torch.nn as nn

from ai.current_model import WIDE_PLAYABLE_PATH
from ai.hidden_width import (
    NARROW,
    WIDE,
    metadata as hidden_width_metadata,
    validate as validate_hidden_width,
    widths as hidden_widths,
)

from ai.observation_schema import (
    LEGACY_OBSERVATION_SIZE,
    LEGACY_OBSERVATION_SIZE_V3,
    LEGACY_OBSERVATION_SIZE_V4,
    LEGACY_OBSERVATION_SIZE_V5,
    OBSERVATION_SIZE,
    observation_schema_metadata,
    validate_model_observation_schema_metadata,
)
from ai.owner_input import (
    SCALAR,
    EXPANDED,
    EXPANDED_WIDTH,
    ExpandedOwners,
    metadata as owner_metadata,
    validate as validate_owner_input,
)
from ai.post_symmetry import (
    CANONICAL_POSTS,
    NATIVE_POSTS,
    PostSymmetry,
    metadata as post_symmetry_metadata,
    validate as validate_post_symmetry,
)
from ai.slot_alignment import (
    LEGACY_MODEL_LAYOUT_VERSION,
    MODEL_LAYOUT_VERSION,
    BritanniaSlotAlignment,
    model_layout_version,
)
from game.action_schema import (
    ACTION_SPACE_SIZE,
    action_schema_metadata,
    validate_action_schema_metadata,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SHARED_MODEL_FILE = "hansa_nn_model.pth"
MODEL_INITIALIZATION_SEED = 124
MODEL_CHECKPOINT_FORMAT = "hansa-dual-head-model"
MODEL_CHECKPOINT_VERSION = 3
LEGACY_MODEL_CHECKPOINT_VERSION = 2


class HansaNNOutput(NamedTuple):
    """The independently interpreted outputs of the shared representation."""

    q_values: torch.Tensor
    policy_logits: torch.Tensor


class HansaNN(nn.Module):
    """Shared trunk with Q-value and shadow policy heads for every AI seat."""

    def __init__(self, model_file=None, *, owner_input_version=SCALAR, hidden_width_version=NARROW):
        super().__init__()
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(MODEL_INITIALIZATION_SEED)
            self.layer1 = nn.Linear(OBSERVATION_SIZE, 2048).to(device)
            self.layer2 = nn.Linear(2048, 1024).to(device)
            self.layer3 = nn.Linear(1024, ACTION_SPACE_SIZE).to(device)
            self.policy_head = nn.Linear(1024, ACTION_SPACE_SIZE).to(device)
            self.shared_layer3 = nn.Linear(1024, 1024).to(device)
            nn.init.eye_(self.shared_layer3.weight)
            nn.init.zeros_(self.shared_layer3.bias)
        self.slot_alignment = BritanniaSlotAlignment().to(device)
        self.post_symmetry = PostSymmetry().to(device)
        self.post_symmetry_version = NATIVE_POSTS
        self.model_layout_version = MODEL_LAYOUT_VERSION
        self.owner_input_version = SCALAR
        self.hidden_width_version = NARROW
        self._configure_owner_input(owner_input_version)
        self._configure_hidden_width(hidden_width_version)
        self.relu = nn.ReLU()
        self.migrated_observation_schema = False
        self.migrated_policy_head = False
        self.migrated_shared_layer = False

        if model_file:
            path = Path(model_file)
            if path.is_file():
                self.load_model(model_file)
            elif path.resolve() == WIDE_PLAYABLE_PATH.resolve():
                raise ValueError(
                    f"Missing current wide model: {path}. Restore the verified playable model."
                )
        self.eval()

    def _configure_owner_input(self, version):
        if version == self.owner_input_version:
            return
        if version not in (SCALAR, EXPANDED):
            raise ValueError("Unsupported owner input encoding")
        self.owner_input_version = version
        width = EXPANDED_WIDTH if version == EXPANDED else OBSERVATION_SIZE
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            self.layer1 = nn.Linear(width, hidden_widths(self.hidden_width_version)[0]).to(device)
        self.expanded_owners = ExpandedOwners().to(device) if version == EXPANDED else None

    def _configure_hidden_width(self, version):
        if version == self.hidden_width_version:
            return
        if version == WIDE and (
            self.owner_input_version != EXPANDED or self.post_symmetry_version != NATIVE_POSTS
        ):
            raise ValueError("Wide model requires expanded native-post owner input")
        a, b, c = hidden_widths(version)
        width = self.layer1.in_features
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(492355)
            self.layer1 = nn.Linear(width, a).to(device)
            self.layer2 = nn.Linear(a, b).to(device)
            self.layer3 = nn.Linear(c, ACTION_SPACE_SIZE).to(device)
            self.policy_head = nn.Linear(c, ACTION_SPACE_SIZE).to(device)
            self.shared_layer3 = nn.Linear(b, c).to(device)
        self.hidden_width_version = version

    def widen_hidden(self):
        """Retain original network exactly; new hidden neurons are initially isolated."""
        if self.hidden_width_version != NARROW or self.owner_input_version != EXPANDED:
            raise ValueError("Only a narrow expanded-owner model can widen")
        previous = {
            name: layer
            for name, layer in (
                ("layer1", self.layer1),
                ("layer2", self.layer2),
                ("shared_layer3", self.shared_layer3),
                ("layer3", self.layer3),
                ("policy_head", self.policy_head),
            )
        }
        self._configure_hidden_width(WIDE)
        with torch.no_grad():
            for name, source in previous.items():
                target = getattr(self, name)
                # Preserve raw old features and every old-to-old weight.
                # Added neurons receive random inputs but cannot alter old
                # units or either head until learning changes these zeros.
                target.weight[: source.out_features].zero_()
                target.weight[: source.out_features, : source.in_features].copy_(source.weight)
                target.bias[: source.out_features].copy_(source.bias)

    def expand_owner_input(self):
        """Preserve initial predictions while making owner columns independent."""
        if self.owner_input_version != SCALAR or self.model_layout_version != MODEL_LAYOUT_VERSION:
            raise ValueError("Only aligned scalar models can migrate to expanded owners")
        old_layer = self.layer1
        self._configure_owner_input(EXPANDED)
        with torch.no_grad():
            self.layer1.weight.copy_(self.expanded_owners.expand_weight(old_layer.weight))
            self.layer1.bias.copy_(old_layer.bias)

    def _shared_features(self, observation):
        if observation.shape[-1] != OBSERVATION_SIZE:
            raise ValueError(
                f"HansaNN expected {OBSERVATION_SIZE} observation values, "
                f"received {observation.shape[-1]}"
            )
        observation = observation.to(device)
        if self.owner_input_version == EXPANDED:
            observation = self.expanded_owners(observation)
        features = self.relu(self.layer1(observation))
        features = self.relu(self.layer2(features))
        return self.relu(self.shared_layer3(features))

    def _aligned_observation(self, observation):
        if observation.shape[-1] != OBSERVATION_SIZE:
            raise ValueError(
                f"HansaNN expected {OBSERVATION_SIZE} observation values, "
                f"received {observation.shape[-1]}"
            )
        if self.model_layout_version == LEGACY_MODEL_LAYOUT_VERSION:
            return observation, None
        return self.slot_alignment.encode(observation.to(device))

    def enable_post_symmetry(self):
        """Explicitly opt an aligned model into canonical post inputs."""
        if self.hidden_width_version != NARROW:
            raise ValueError("Wide model requires native posts")
        if self.model_layout_version != MODEL_LAYOUT_VERSION:
            raise ValueError("Post symmetry requires the aligned model layout")
        self.post_symmetry_version = CANONICAL_POSTS

    def _model_observation(self, observation):
        mapping = None
        if self.post_symmetry_version == CANONICAL_POSTS:
            observation, mapping = self.post_symmetry.encode(observation.to(device))
        aligned, affected = self._aligned_observation(observation)
        return aligned, affected, mapping

    def _native_scores(self, scores, affected, mapping=None):
        if affected is not None:
            scores = self.slot_alignment.native_scores(scores, affected)
        if mapping is not None:
            scores = self.post_symmetry.native_scores(scores, mapping)
        return scores

    def forward(self, observation):
        observation, affected, mapping = self._model_observation(observation)
        features = self._shared_features(observation)
        return HansaNNOutput(
            q_values=self._native_scores(self.layer3(features), affected, mapping),
            policy_logits=self._native_scores(
                self.policy_head(features.detach()), affected, mapping
            ),
        )

    def forward_q(self, observation):
        """Run the shared representation and Q head without the shadow policy head."""
        observation, affected, mapping = self._model_observation(observation)
        return self._native_scores(
            self.layer3(self._shared_features(observation)), affected, mapping
        )

    def _load_checkpoint_state(self, checkpoint, artifact):
        self.model_layout_version = model_layout_version(checkpoint, artifact)
        self.post_symmetry_version = validate_post_symmetry(checkpoint, artifact)
        self._configure_owner_input(validate_owner_input(checkpoint, artifact))
        self._configure_hidden_width(validate_hidden_width(checkpoint, artifact))
        state_dict = checkpoint["state_dict"]
        legacy_layer1 = state_dict.get("layer1.weight")
        if (
            legacy_layer1 is not None
            and legacy_layer1.shape[0] == self.layer1.out_features
            and (
                legacy_layer1.shape[1]
                in (
                    LEGACY_OBSERVATION_SIZE,
                    LEGACY_OBSERVATION_SIZE_V3,
                    LEGACY_OBSERVATION_SIZE_V4,
                    LEGACY_OBSERVATION_SIZE_V5,
                )
            )
        ):
            migrated = dict(state_dict)
            expanded = torch.zeros_like(self.layer1.weight)
            expanded[:, : legacy_layer1.shape[1]].copy_(legacy_layer1)
            migrated["layer1.weight"] = expanded
            state_dict = migrated
            self.migrated_observation_schema = True
        shared_keys = {"shared_layer3.weight", "shared_layer3.bias"}
        missing_shared = shared_keys.difference(state_dict)
        if missing_shared and missing_shared != shared_keys:
            raise ValueError(f"{artifact} contains an incomplete shared layer")
        if missing_shared:
            migrated = dict(state_dict)
            current = self.state_dict()
            for key in shared_keys:
                migrated[key] = current[key]
            state_dict = migrated
            self.migrated_shared_layer = True
        policy_keys = {"policy_head.weight", "policy_head.bias"}
        missing_policy = policy_keys.difference(state_dict)
        if missing_policy and missing_policy != policy_keys:
            raise ValueError(f"{artifact} contains an incomplete policy head")
        if missing_policy:
            migrated = dict(state_dict)
            current = self.state_dict()
            for key in policy_keys:
                migrated[key] = torch.zeros_like(current[key])
            state_dict = migrated
            self.migrated_policy_head = True
            warnings.warn(
                f"{artifact} was migrated from Q-only schema; initialized a new policy head",
                RuntimeWarning,
                stacklevel=2,
            )
        self.load_state_dict(state_dict)

    def load_model(self, model_file) -> None:
        checkpoint = torch.load(model_file, map_location=device, weights_only=True)
        if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
            raise ValueError(f"Model checkpoint {model_file} is missing its state_dict")
        validate_action_schema_metadata(checkpoint, f"Model checkpoint {model_file}")
        self.migrated_observation_schema = validate_model_observation_schema_metadata(
            checkpoint, f"Model checkpoint {model_file}"
        )
        checkpoint_version = checkpoint.get("model_checkpoint_version")
        if checkpoint_version not in (
            None,
            LEGACY_MODEL_CHECKPOINT_VERSION,
            MODEL_CHECKPOINT_VERSION,
        ):
            raise ValueError(
                f"Model checkpoint {model_file} uses incompatible model schema "
                f"version {checkpoint_version}"
            )
        if (
            checkpoint_version in (LEGACY_MODEL_CHECKPOINT_VERSION, MODEL_CHECKPOINT_VERSION)
            and checkpoint.get("model_checkpoint_format") != MODEL_CHECKPOINT_FORMAT
        ):
            raise ValueError(f"Model checkpoint {model_file} has an incompatible model format")
        if (
            isinstance(model_file, (str, Path))
            and Path(model_file).resolve() == WIDE_PLAYABLE_PATH.resolve()
        ):
            if validate_hidden_width(checkpoint, "Current playable model") != WIDE:
                raise ValueError(
                    "Current playable path must contain the wider model; restore the verified wide checkpoint."
                )
        self._load_checkpoint_state(checkpoint, f"Model checkpoint {model_file}")

    def save_model(self, model_file=SHARED_MODEL_FILE) -> Path:
        model_path = Path(model_file)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=model_path.parent, delete=False) as output:
                temporary = Path(output.name)
            torch.save(
                {
                    "model_checkpoint_format": MODEL_CHECKPOINT_FORMAT,
                    "model_checkpoint_version": MODEL_CHECKPOINT_VERSION,
                    "state_dict": self.state_dict(),
                    "model_layout_version": self.model_layout_version,
                    **post_symmetry_metadata(self.post_symmetry_version),
                    **owner_metadata(self.owner_input_version),
                    **hidden_width_metadata(self.hidden_width_version),
                    **action_schema_metadata(),
                    **observation_schema_metadata(),
                },
                temporary,
            )
            temporary.replace(model_path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        return model_path
