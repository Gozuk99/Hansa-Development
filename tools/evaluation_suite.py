"""Lightweight evaluation identity and protocol shared by writer and reports."""

import hashlib
import json
from pathlib import Path


ACTIVE_EVALUATION_SETS = frozenset(("mid_late_end", "fresh"))
EVALUATION_STRATA = tuple((board, seats) for board in (1, 2, 3) for seats in (3, 4, 5))
HISTORICAL_EVALUATION_RULES_PROTOCOL = "legacy-v0"
PREVIOUS_EVALUATION_RULES_PROTOCOL = "explicit-bonus-end-turn+britannia-v1"
GREEN_CITY_TRIBUTE_EVALUATION_RULES_PROTOCOL = (
    "explicit-bonus-end-turn+britannia-v1+green-city-tribute-v1"
)
# Same engine rules, new selection-ticket protocol. Do not reuse old lineage
# evaluation games under a changed policy.
EXACT_PICKUP_EVALUATION_RULES_PROTOCOL = (
    GREEN_CITY_TRIBUTE_EVALUATION_RULES_PROTOCOL + "+exact-pickup-aliases-v1"
)
CURRENT_EVALUATION_RULES_PROTOCOL = (
    EXACT_PICKUP_EVALUATION_RULES_PROTOCOL + "+green-city-cap10-v2+city-swap-slots-v3"
)


def evaluation_rules_protocol(record):
    """Missing provenance identifies only the historical protocol."""
    if not isinstance(record, dict):
        raise ValueError("Invalid evaluation rules protocol record")
    protocol = record.get("evaluation_rules_protocol", HISTORICAL_EVALUATION_RULES_PROTOCOL)
    if protocol not in (
        HISTORICAL_EVALUATION_RULES_PROTOCOL,
        PREVIOUS_EVALUATION_RULES_PROTOCOL,
        GREEN_CITY_TRIBUTE_EVALUATION_RULES_PROTOCOL,
        EXACT_PICKUP_EVALUATION_RULES_PROTOCOL,
        CURRENT_EVALUATION_RULES_PROTOCOL,
    ):
        raise ValueError("Unknown evaluation rules protocol")
    return protocol


def active_evaluation_entries(entries):
    """Keep current evaluation sets in manifest order, including legacy entries."""
    return [
        entry
        for entry in entries
        if entry.get("evaluation_set", "mid_late_end") in ACTIVE_EVALUATION_SETS
    ]


def suite_fingerprint(directory, entries):
    """Hash the selected manifest and its artifacts in lineage's recorded order."""
    root = Path(directory).resolve()
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode("utf-8"))
    save_hashes = set()
    for entry in entries:
        for field in ("save_file", "metadata_file"):
            path = (root / entry[field]).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Fixture path is outside the suite: {entry[field]}")
            with path.open("rb") as source:
                artifact_hash = hashlib.file_digest(source, "sha256").digest()
            digest.update(artifact_hash)
            if field == "save_file":
                save_hashes.add(artifact_hash)
    return digest.hexdigest(), save_hashes


ACTION_SEED_OFFSET = 1_000_000_007
EVALUATION_RETRY_LIMIT = 2


def lineage_action_seed(state_seed, retry_count):
    return int(state_seed) + ACTION_SEED_OFFSET + retry_count


def mirrored_seat_ownership(player_count, current_name="current", archived_name="archive"):
    first = tuple(
        current_name if index % 2 == 0 else archived_name for index in range(player_count)
    )
    second = tuple(archived_name if owner == current_name else current_name for owner in first)
    return first, second


def matches_lineage_mirrors(rows, fixture, current, archive):
    """Check saved mirrors against the same configuration and seeds the writer uses."""
    try:
        planned = set(mirrored_seat_ownership(fixture["player_count"], current, archive))
        decoded = [json.loads(row["seat_ownership"]) for row in rows]
        if not all(isinstance(owners, list) for owners in decoded):
            return False
        ownership = {tuple(owners) for owners in decoded}
        retries = {int(row["retry_count"]) for row in rows}
        return (
            current != archive
            and 1 <= len(rows) == len(ownership) <= 2
            and ownership <= planned
            and len(retries) == 1
            and all(0 <= retry <= EVALUATION_RETRY_LIMIT for retry in retries)
            and all(
                int(row["state_seed"]) == fixture["seed"]
                and int(row["map"]) == fixture["map_num"]
                and int(row["player_count"]) == fixture["player_count"]
                and row["evaluation_set"] == fixture.get("evaluation_set", "mid_late_end")
                and (row["scenario"] or "") == (fixture.get("scenario") or "")
                and int(row["action_seed"])
                == lineage_action_seed(fixture["seed"], int(row["retry_count"]))
                for row in rows
            )
        )
    except (TypeError, KeyError, ValueError):
        return False
