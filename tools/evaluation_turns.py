"""Optional, run-bound turn receipts for frozen lineage pairs (not training CSV rows)."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _row_digest(row):
    # csv.DictWriter converts values to strings and writes None as an empty cell.
    return _digest({key: "" if value is None else str(value) for key, value in row.items()})


def _pair_digests(rows):
    hashes = tuple(_row_digest(row) for row in rows)
    if len(hashes) != 2 or len(set(hashes)) != 2:
        raise ValueError("Turn receipt requires two distinct mirror rows")
    return hashes, _digest(sorted(hashes))


def _turn_values(value):
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 3
        or type(value[0]) is not int
        or type(value[1]) is not int
        or type(value[2]) is not bool
        or not 1 <= value[0] <= value[1]
    ):
        raise ValueError("Invalid evaluation turn receipt")
    return tuple(value)


@dataclass(frozen=True)
class TurnRecords:
    directory: Path
    run_sha256: str | None

    @classmethod
    def from_run(cls, directory, *, create=False):
        records = directory / "turn_records"
        nonce_path = directory / "turn_receipt_run_nonce"
        if create and not nonce_path.exists():
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=directory, delete=False
                ) as nonce:
                    temporary = Path(nonce.name)
                    nonce.write(uuid4().hex + "\n")
                # Publish only a complete nonce, and never replace an existing one.
                try:
                    os.link(temporary, nonce_path)
                except FileExistsError:
                    pass
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        try:
            nonce = nonce_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return cls(records, None)  # Older runs cannot have verified turn receipts.
        if len(nonce) != 32 or any(char not in "0123456789abcdef" for char in nonce):
            raise ValueError("Invalid evaluation turn run nonce")
        # Both files already exist before evaluating the first pair and are
        # checked, not rewritten, on resume.
        identity = _digest(
            {
                "nonce": nonce,
                **{
                    name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                    for name in ("run_config.json", "model_discovery.csv")
                },
            }
        )
        return cls(records, identity)

    def write_pair(self, rows, trajectories):
        hashes, pair = _pair_digests(rows)
        destination = self.directory / f"{pair}.json"
        # The exact same result can be collected again after a crash between
        # the receipt and CSV writes. Never leave an old receipt available
        # for a replacement pair whose telemetry is missing or cannot be saved.
        try:
            destination.unlink(missing_ok=True)
        except OSError as error:
            raise RuntimeError("Cannot invalidate prior evaluation turn receipt") from error
        if trajectories is None or self.run_sha256 is None:
            return
        if len(trajectories) != 2:
            raise ValueError("Turn receipt requires two trajectories")
        mirrors = {}
        for fingerprint, trajectory in zip(hashes, trajectories, strict=True):
            turns = getattr(trajectory, "turn_numbers", None)
            if turns is None:
                return
            mirrors[fingerprint] = _turn_values(
                (*turns, getattr(trajectory, "terminal_turn", None))
            )
        record = {"version": 1, "run_sha256": self.run_sha256, "mirrors": mirrors}
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.directory, delete=False
            ) as target:
                temporary = Path(target.name)
                target.write(json.dumps(record, sort_keys=True) + "\n")
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def read_pair(self, rows):
        if self.run_sha256 is None:
            return None
        hashes, pair = _pair_digests(rows)
        try:
            record = json.loads((self.directory / f"{pair}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        if (
            not isinstance(record, dict)
            or type(record.get("version")) is not int
            or record["version"] != 1
            or record.get("run_sha256") != self.run_sha256
            or not isinstance(record.get("mirrors"), dict)
            or set(record["mirrors"]) != set(hashes)
        ):
            raise ValueError("Evaluation turn receipt does not match the run and mirror rows")
        result = tuple(_turn_values(record["mirrors"][fingerprint]) for fingerprint in hashes)
        if result[0][0] != result[1][0]:
            raise ValueError("Mirrors must start at the same turn")
        for row, (start, end, terminal) in zip(rows, result, strict=True):
            reason = row["completion_reason"]
            conditions = reason.split("+")
            completed = reason == "normal" or (
                len(conditions) == len(set(conditions))
                and {"20_points", "bonus_markers_exhausted", "full_cities"}.issuperset(conditions)
            )
            count = int(row["action_count"])
            if terminal != (completed and count > 0):
                raise ValueError("Evaluation terminal turn does not match completion status")
            if end - start + terminal > count:
                raise ValueError("Evaluation turns exceed recorded interactions")
        return result
