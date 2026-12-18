"""Find active saved positions by folder and by their recorded game settings."""

from pathlib import Path
import re

from training.practice_positions import PRACTICE_ROOT, PRACTICE_STAGES, practice_position_metadata

PRACTICE_POOLS = ("manual", "close_calls", "all")
PRACTICE_SETTINGS = ("tiles", "promo_markers", "mission_cards")
_MANAGED_NAME = re.compile(r"(fresh|early|mid|late|end)-[0-9a-f]{64}\.hansa")


def select_practice_paths(
    *, pool, map_num=None, players=None, stage=None, settings=None, limit=10, root=None
):
    """Index only the managed hierarchy. The caller still validates the snapshots."""
    if pool not in PRACTICE_POOLS:
        raise ValueError("Choose manual, close_calls, or all for the practice pool")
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

    root = Path(PRACTICE_ROOT if root is None else root)
    sources = PRACTICE_POOLS[:2] if pool == "all" else (pool,)
    maps = (1, 2, 3) if map_num is None else (map_num,)
    counts = (3, 4, 5) if players is None else (players,)
    seen = set()
    matches = []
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
                    if not name or (stage is not None and stage != name[1]):
                        continue
                    metadata = practice_position_metadata(path, root=root)
                    if any(
                        metadata["settings"].get(key) is not value
                        for key, value in settings.items()
                    ):
                        continue
                    digest = metadata["payload_sha256"]
                    if digest in seen:
                        continue
                    seen.add(digest)
                    matches.append(path)
                    if len(matches) == limit:
                        return matches
    return matches
