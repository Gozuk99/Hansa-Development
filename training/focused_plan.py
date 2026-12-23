"""Deterministic, batch-balanced on-demand focused training schedule."""

from dataclasses import dataclass
from random import Random

from training.training_balance import CONFIGURATIONS, configuration_at

LEGACY_FOCUSED_PROFILE = "generated_focus_v2"
FOCUSED_PROFILE = "generated_focus_v3"
FOCUSED_BATCH_SIZE = 500
FOCUSED_SEED_BASE = 1_000_000_000_000
# The existing balanced generator may allow 10,000 attempts of +1,000,003.
# Reserve that entire range for every normal/focused slot and outer retry.
FOCUSED_SEED_WINDOW = 10_000_030_000
# Recovery windows are separate from all supported original focused seeds and
# the small seeds used by ordinary training/evaluation. Keep them signed-64-bit.
FOCUSED_RECOVERY_SEED_BASE = 1 << 61
FOCUSED_RECOVERY_SEED_LIMIT = 1 << 63


@dataclass(frozen=True)
class FocusedSlot:
    index: int
    focused: bool
    map_num: int
    player_count: int
    family: str
    occurrence: int


def focused_slot(seed, completed_since_origin, *, profile=FOCUSED_PROFILE):
    """One normal and one focus slot per pair; both use full nine-cell rotations."""
    if type(completed_since_origin) is not int or completed_since_origin < 0:
        raise ValueError("Focused curriculum cursor must be a nonnegative integer")
    index, focused = divmod(completed_since_origin, 2)
    arm_size = FOCUSED_BATCH_SIZE // 2
    batch, within = divmod(index, arm_size)
    cell_count = len(CONFIGURATIONS)
    blocks_per_batch = (arm_size + cell_count - 1) // cell_count
    rotation_index = batch * blocks_per_batch * cell_count + within
    board, seats = configuration_at(seed + (49_079 if focused else 0), rotation_index)
    if not focused:
        return FocusedSlot(index, False, board, seats, "normal", 0)
    families = ("early_upgrade", "move_to_claim", "network_keys")
    if board == 3:
        families += ("regional_move_to_claim",)
    if profile == FOCUSED_PROFILE:
        families += ("merchant_office",)
    elif profile != LEGACY_FOCUSED_PROFILE:
        raise ValueError("Unknown focused schedule profile")
    block = rotation_index // cell_count
    # Every cell gets every supported focus once per cycle, with seed-varied order.
    cycle, offset = divmod(block, len(families))
    shuffled = list(families)
    Random(seed + board * 101 + seats * 10_007 + cycle * 1_000_003).shuffle(shuffled)
    return FocusedSlot(index, True, board, seats, shuffled[offset], cycle)


def focused_seed(generation_number, retry, retry_limit):
    """Separate deterministic setup seed windows; retries never reuse a slot window."""
    if (
        type(generation_number) is not int
        or generation_number < 0
        or type(retry_limit) is not int
        or retry_limit < 0
        or type(retry) is not int
        or not 0 <= retry <= retry_limit
    ):
        raise ValueError("Invalid focused generation/retry cursor")
    seed = FOCUSED_SEED_BASE + (generation_number * (retry_limit + 1) + retry) * FOCUSED_SEED_WINDOW
    if seed + FOCUSED_SEED_WINDOW > FOCUSED_RECOVERY_SEED_BASE:
        raise ValueError("Focused generation exceeded its original seed namespace")
    return seed


def focused_recovery_seed(generation_number, retry, retry_limit):
    """Two extra independent seed-window groups without moving the lesson cursor."""
    if (
        type(generation_number) is not int
        or generation_number < 0
        or type(retry_limit) is not int
        or retry_limit < 0
        or type(retry) is not int
        or not retry_limit < retry < 3 * (retry_limit + 1)
    ):
        raise ValueError("Invalid focused recovery cursor")
    # Also validate that the original generation still fits its namespace.
    focused_seed(generation_number, retry_limit, retry_limit)
    group_size = retry_limit + 1
    index = generation_number * 2 * group_size + retry - group_size
    seed = FOCUSED_RECOVERY_SEED_BASE + index * FOCUSED_SEED_WINDOW
    if seed + FOCUSED_SEED_WINDOW > FOCUSED_RECOVERY_SEED_LIMIT:
        raise ValueError("Focused generation exceeded its recovery seed namespace")
    return seed


def focused_resume_origin(saved, generation_number, holdout_id, policy):
    """Prevent a partial, changed-policy, or changed-holdout focused resume."""
    if type(generation_number) is not int or generation_number < 0:
        raise ValueError("Focused curriculum generation cursor is invalid")
    keys = {
        "focused_profile",
        "focused_origin_generation",
        "focused_holdout_id",
        "focused_policy",
    }
    present = keys & saved.keys()
    if not present:
        return generation_number
    if present != keys:
        raise ValueError("Focused checkpoint profile metadata is incomplete")
    origin = saved["focused_origin_generation"]
    if (
        type(origin) is not int
        or not 0 <= origin <= generation_number
        or (generation_number - origin) % FOCUSED_BATCH_SIZE
    ):
        raise ValueError("Focused checkpoint must resume at a complete profile batch")
    if (
        saved["focused_profile"] not in (LEGACY_FOCUSED_PROFILE, FOCUSED_PROFILE)
        or saved["focused_holdout_id"] != holdout_id
        or saved["focused_policy"] != policy
    ):
        raise ValueError("Focused curriculum profile, policy or holdout changed")
    return origin
