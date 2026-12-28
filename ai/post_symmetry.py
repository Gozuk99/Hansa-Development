"""Model-only canonicalization of interchangeable non-maritime post slots.

The engine, saves, HTN traces, masks and labels keep native physical indices.
Sort live occupancy and its pre-Move snapshot together; restore scores to
native actions before any policy or training code sees them.
"""

from typing import NamedTuple

import torch
from torch import nn

from ai.observation_encoder import ObservationEncoder as Encoder
from ai.observation_schema import validate_observation_schema_metadata
from ai.slot_alignment import MODEL_LAYOUT_VERSION, model_layout_version
from game.action_schema import POST
from map_data.constants import MAX_POSTS, MAX_ROUTES


NATIVE_POSTS = 0
CANONICAL_POSTS = 1
METADATA_KEY = "post_symmetry_version"


def post_symmetry_version(metadata, artifact="Model checkpoint"):
    version = metadata.get(METADATA_KEY, NATIVE_POSTS)
    if type(version) is not int or version not in (NATIVE_POSTS, CANONICAL_POSTS):
        raise ValueError(f"{artifact} has an unsupported post symmetry version")
    return version


def metadata(version):
    return {METADATA_KEY: post_symmetry_version({METADATA_KEY: version})}


def validate(checkpoint, artifact="Model checkpoint"):
    version = post_symmetry_version(checkpoint, artifact)
    if version == CANONICAL_POSTS:
        validate_observation_schema_metadata(checkpoint, artifact)
        if model_layout_version(checkpoint, artifact) != MODEL_LAYOUT_VERSION:
            raise ValueError(f"{artifact} canonical posts require the aligned model layout")
    return version


class PostScoreMap(NamedTuple):
    """First canonical slot and multiplicity of each native post's tie group."""

    first: torch.Tensor
    count: torch.Tensor


class PostSymmetry(nn.Module):
    """Canonically order interchangeable posts and their score tie groups."""

    def __init__(self):
        super().__init__()
        self.route_start = (
            Encoder.GAME_SIZE
            + Encoder.MAX_PLAYERS * Encoder.PLAYER_SIZE
            + Encoder.MAX_CITIES * Encoder.CITY_SIZE
        )
        self.route_stop = self.route_start + MAX_ROUTES * Encoder.ROUTE_SIZE
        workflow_start = Encoder.MOVE_SNAPSHOT_START - Encoder.WORKFLOW_SIZE
        self.workflow_column = workflow_start + 22
        self.pending_start = workflow_start + 27
        self.pending_stop = self.pending_start + Encoder.MAX_HELD_PIECES * 3
        self.register_buffer(
            "local_posts", torch.arange(Encoder.MAX_POSTS_PER_ROUTE), persistent=False
        )
        self.register_buffer("flat_posts", torch.arange(MAX_POSTS + 1), persistent=False)
        self.register_buffer(
            "tie_before",
            self.local_posts.unsqueeze(-1) > self.local_posts.unsqueeze(-2),
            persistent=False,
        )

    def encode(self, observation):
        leading = observation.shape[:-1]
        route_rows = observation[..., self.route_start : self.route_stop].reshape(
            *leading, MAX_ROUTES, Encoder.ROUTE_SIZE
        )
        posts = route_rows[..., 18:].reshape(*leading, MAX_ROUTES, Encoder.MAX_POSTS_PER_ROUTE, 4)
        snapshot = observation[..., Encoder.MOVE_SNAPSHOT_START : Encoder.PAID_ACTION_HISTORY_START]
        snapshot = snapshot.reshape(*leading, MAX_ROUTES, Encoder.MAX_POSTS_PER_ROUTE, 2)

        exists = posts[..., 0] == 1
        # All posts on a route share region. Never sort a maritime or
        # otherwise shape-constrained route, even among its unrestricted posts.
        interchangeable = (route_rows[..., 5] == 0) & (posts[..., 1] == 0).all(-1)
        eligible = interchangeable.unsqueeze(-1) & exists
        live_pieces = posts[..., 2:].long()
        prior_pieces = snapshot.long()
        live_owner = live_pieces[..., 0]
        prior_owner = prior_pieces[..., 0]
        # Occupied first, empty last; the relative seat code is a stable
        # ordering convention, not a value or desirability assignment.
        live_owner = torch.where(live_owner == 0, 6, live_owner)
        prior_owner = torch.where(prior_owner == 0, 6, prior_owner)
        keys = ((live_owner * 3 + live_pieces[..., 1]) * 7 + prior_owner) * 3 + prior_pieces[..., 1]
        # Padding and unsorted routes are unique, preserving native order.
        keys = torch.where(eligible, keys, 1000 + self.local_posts)
        # Only five positions are possible. Pairwise ranks yield both the
        # stable permutation and tied group boundaries in one small tensor,
        # avoiding two sorts and a later reduction of the inverse.
        left, right = keys.unsqueeze(-1), keys.unsqueeze(-2)
        same = left == right
        first_local = (left > right).sum(-1)
        count_local = same.sum(-1)
        inverse = first_local + (same & self.tie_before).sum(-1)
        order = torch.empty_like(inverse).scatter_(-1, inverse, self.local_posts.expand_as(inverse))
        sorted_posts = posts.gather(-2, order.unsqueeze(-1).expand(*order.shape, 4))
        sorted_snapshot = snapshot.gather(-2, order.unsqueeze(-1).expand(*order.shape, 2))

        result = observation.clone()
        result_routes = result[..., self.route_start : self.route_stop].reshape(
            *leading, MAX_ROUTES, Encoder.ROUTE_SIZE
        )
        result_routes[..., 18:] = sorted_posts.flatten(-2)
        result[..., Encoder.MOVE_SNAPSHOT_START : Encoder.PAID_ACTION_HISTORY_START] = (
            sorted_snapshot.flatten(-3)
        )

        # Place2TradesmenFromRoute chooses a shape composition by count,
        # not the ordering of its pending pool. Selecting then creates the
        # ordered held pieces, which must remain untouched.
        pending = observation[..., self.pending_start : self.pending_stop].reshape(
            *leading, Encoder.MAX_HELD_PIECES, 3
        )
        pending_int = pending.long()
        pending_key = pending_int[..., 0] * 18 + pending_int[..., 1] * 3 + pending_int[..., 2]
        pending_key = torch.where(pending[..., 0] == 0, 1000 + self.local_posts, pending_key)
        pending_order = pending_key.argsort(dim=-1, stable=True)
        result[..., self.pending_start : self.pending_stop] = pending.gather(
            -2, pending_order.unsqueeze(-1).expand(*pending_order.shape, 3)
        ).flatten(-2)

        # Equal observable post tuples have no distinct semantic identity.
        # The tied canonical slots form one contiguous group. Use their mean
        # score when decoding either piece-shape action for any tied member.
        route_lengths = exists.sum(-1)
        starts = (route_lengths.cumsum(-1) - route_lengths).unsqueeze(-1)
        native_flat = starts + self.local_posts
        first_flat = starts + first_local
        # Every padding cell writes the same harmless sentinel; discard it.
        scatter_at = torch.where(exists, native_flat, MAX_POSTS).flatten(-2)
        first_values = torch.where(exists, first_flat, MAX_POSTS).flatten(-2)
        count_values = torch.where(exists, count_local, 1).flatten(-2)
        flat = self.flat_posts.expand(*leading, MAX_POSTS + 1)
        first = flat.clone().scatter_(-1, scatter_at, first_values)[..., :MAX_POSTS]
        count = torch.ones_like(flat).scatter_(-1, scatter_at, count_values)[..., :MAX_POSTS]

        # Promo Block/Tribute uses the first post as a route-level selector,
        # not a physical placement. Keep that output catalogue native.
        workflow = observation[..., self.workflow_column]
        route_selector = (workflow == 7) | (workflow == 8)
        first = torch.where(route_selector.unsqueeze(-1), flat[..., :MAX_POSTS], first)
        count = torch.where(route_selector.unsqueeze(-1), torch.ones_like(count), count)
        return result, PostScoreMap(first, count)

    def native_scores(self, scores, mapping):
        first, count = mapping
        leading = scores.shape[:-1]
        native_post_values = scores[..., POST.start : POST.start + 2 * MAX_POSTS].reshape(
            *leading, 2, MAX_POSTS
        )
        members = (first.unsqueeze(-1) + self.local_posts).clamp(max=MAX_POSTS - 1)
        valid = self.local_posts < count.unsqueeze(-1)
        values = native_post_values.gather(
            -1,
            members.flatten(-2)
            .unsqueeze(-2)
            .expand(*leading, 2, MAX_POSTS * len(self.local_posts)),
        ).reshape(*leading, 2, MAX_POSTS, len(self.local_posts))
        means = torch.where(valid.unsqueeze(-3), values, 0).sum(-1) / count.unsqueeze(-2)
        # Preserve each unique action bit-for-bit rather than summing a
        # one-member group; all route and other output families stay untouched.
        unique = native_post_values.gather(-1, first.unsqueeze(-2).expand(*leading, 2, MAX_POSTS))
        post_scores = torch.where(count.unsqueeze(-2) == 1, unique, means)
        return torch.cat(
            (post_scores.flatten(-2), scores[..., POST.start + 2 * MAX_POSTS :]), dim=-1
        )
