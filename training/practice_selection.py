"""Find active saved positions by folder and by their recorded game settings."""

import re
from itertools import islice
from pathlib import Path
from random import Random

from training.practice_positions import (
    PRACTICE_ROOT,
    PRACTICE_STAGES,
    RetiredPracticePositionError,
    load_practice_position,
    message_neutral_position_key,
    practice_position_metadata,
)

PRACTICE_POOLS = ("manual", "close_calls", "upgrade_claims", "move_claims", "all")
PRACTICE_SETTINGS = ("tiles", "promo_markers", "mission_cards")
_MAX_VERIFICATIONS = 1000
_MANAGED_NAME = re.compile(r"(fresh|early|mid|late|end)-[0-9a-f]{64}\.hansa")


def _candidate_paths(root, sources, maps, counts, stage):
    for source in sources:
        for map_id in maps:
            for count in counts:
                folder = root / source / f"map{map_id}" / f"{count}p"
                if any(parent.is_symlink() for parent in (folder, *folder.parents)):
                    raise ValueError("Practice paths must not contain symbolic links")
                if not folder.is_dir():
                    continue
                for path in sorted(folder.iterdir()):
                    name = _MANAGED_NAME.fullmatch(path.name)
                    if name and (stage is None or stage == name[1]):
                        yield (map_id, count), name[1], path


def _round_robin(streams):
    streams = list(streams)
    while streams:
        active = []
        for stream in streams:
            value = next(stream, None)
            if value is not None:
                yield value
                active.append(stream)
        streams = active


def _balanced_path_groups(candidates, seed):
    """Rotate board variants first, then saved stage labels, with seeded order."""
    groups = {}
    for board, stage, path in candidates:
        groups.setdefault(board, {}).setdefault(stage, []).append(path)
    rng = Random(seed)
    boards = sorted(groups)
    rng.shuffle(boards)
    for board in boards:
        phases = groups[board]
        stages = sorted(phases)
        rng.shuffle(stages)
        for stage in stages:
            rng.shuffle(phases[stage])
        yield _round_robin([iter(phases[stage]) for stage in stages])


def select_practice_positions(
    *,
    pool,
    map_num=None,
    players=None,
    stage=None,
    settings=None,
    limit=10,
    root=None,
    selection_seed=None,
):
    """Return verified and distinct (path, game) pairs from the managed folders."""
    if pool not in PRACTICE_POOLS:
        raise ValueError(f"Choose a practice pool: {', '.join(PRACTICE_POOLS)}")
    if map_num is not None and map_num not in (1, 2, 3):
        raise ValueError("Practice map must be 1, 2, or 3")
    if players is not None and players not in (3, 4, 5):
        raise ValueError("Practice player count must be 3, 4, or 5")
    if stage is not None and stage not in PRACTICE_STAGES:
        raise ValueError("Choose fresh, early, mid, late, or end for the practice stage")
    if type(limit) is not int or limit < 1:
        raise ValueError("Practice selection limit must be a positive integer")
    settings = settings or {}
    if any(
        key not in PRACTICE_SETTINGS or type(value) is not bool for key, value in settings.items()
    ):
        raise ValueError("Filter tiles, promo_markers, or mission_cards with true or false")

    if selection_seed is not None and (
        type(selection_seed) is not int
        or map_num is not None
        or players is not None
        or stage is not None
        or settings
    ):
        raise ValueError("Seeded practice selection requires an unfiltered pool and integer seed")

    root = Path(PRACTICE_ROOT if root is None else root)
    sources = ("manual", "close_calls") if pool == "all" else (pool,)
    maps = (1, 2, 3) if map_num is None else (map_num,)
    counts = (3, 4, 5) if players is None else (players,)
    seen = set()
    verified_count = 0
    candidates = _candidate_paths(root, sources, maps, counts, stage)

    def verified(paths):
        nonlocal verified_count
        for path in paths:
            metadata = practice_position_metadata(path, root=root)
            if any(metadata["settings"].get(key) is not value for key, value in settings.items()):
                continue
            if verified_count >= _MAX_VERIFICATIONS:
                raise ValueError("Choose narrower filters to verify distinct practice positions")
            verified_count += 1
            try:
                game, checked = load_practice_position(path, root=root)
            except RetiredPracticePositionError:
                continue  # An older stage alias of a resolved close call.
            if checked != metadata:
                raise ValueError(f"{path.name}: practice metadata changed during selection")
            key = message_neutral_position_key(game)
            if key in seen:
                continue
            seen.add(key)
            yield path, game

    if selection_seed is None:
        stream = verified(path for _, _, path in candidates)
    else:
        groups = _balanced_path_groups(candidates, selection_seed)
        stream = _round_robin(verified(paths) for paths in groups)
    return list(islice(stream, limit))


def select_practice_paths(**filters):
    """Return the paths of the same verified selection."""
    return [path for path, _ in select_practice_positions(**filters)]
