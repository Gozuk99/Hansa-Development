"""Preview or retire solved, AI-found training positions against two model files."""

import argparse
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notation.review import ranked_action_values  # noqa: E402
from training.practice_positions import (  # noqa: E402
    load_practice_position,
    retire_practice_position,
)


def _load_model(path):
    from ai.ai_model import HansaNN

    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        model = HansaNN()
        model.load_model(source)
        model.eval()
    return model, digest


def _best_group(game, model):
    ranked, raw_q = ranked_action_values(game, model)
    if len(ranked) < 2 or not all(
        math.isfinite(score) and all(math.isfinite(raw_q[i]) for i in group)
        for group, score in ranked
    ):
        return None, None
    group = sorted(ranked[0][0])
    gap = ranked[0][1] - ranked[1][1]
    return (group, gap) if math.isfinite(gap) else (None, None)


def inspect_positions(paths, model_inputs, *, margin, apply=False):
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("Choose a finite, positive raw Q margin")
    if not paths:
        raise ValueError("Choose at least one active close-call position")
    if len(model_inputs) != 2 or model_inputs[0][1] == model_inputs[1][1]:
        raise ValueError("Supply two models with distinct file hashes")
    models, digests = zip(*model_inputs)

    validated = []
    seen = set()
    for path in paths:
        game, metadata = load_practice_position(path)
        if metadata["source"] != "close_calls":
            raise ValueError("Only active AI-found close-call practice positions can be retired")
        resolved = path.resolve()
        if resolved not in seen:
            validated.append((path, game, metadata["payload_sha256"]))
            seen.add(resolved)

    rows = []
    for path, game, digest in validated:
        scores = [_best_group(game, model) for model in models]
        (first_group, first_gap), (second_group, second_gap) = scores
        eligible = (
            first_group is not None
            and first_group == second_group
            and min(first_gap, second_gap) >= margin
        )
        rows.append(
            {
                "path": str(path),
                "payload_sha256": digest,
                "best_action_groups": [first_group, second_group],
                "raw_top_two_q_gaps": [first_gap, second_gap],
                "status": "eligible" if eligible else "keep",
            }
        )

    if apply:
        for (path, _game, digest), row in zip(validated, rows):
            if row["status"] != "eligible":
                continue
            try:
                _, current = load_practice_position(path)
                if current["source"] != "close_calls" or current["payload_sha256"] != digest:
                    raise ValueError("Position changed since it was scored")
                row["retired_path"] = str(retire_practice_position(path))
                row["status"] = "retired"
            except (OSError, ValueError, RuntimeError) as error:
                row["status"] = "not_retired"
                row["error"] = str(error)
    return {"model_sha256": list(digests), "minimum_raw_q_gap": margin, "positions": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("positions", nargs="+", type=Path)
    parser.add_argument("--models", nargs=2, required=True, type=Path)
    parser.add_argument("--min-gap", required=True, type=float)
    parser.add_argument("--apply", action="store_true", help="Retire eligible positions")
    args = parser.parse_args(argv)
    try:
        report = inspect_positions(
            args.positions,
            [_load_model(path) for path in args.models],
            margin=args.min_gap,
            apply=args.apply,
        )
    except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
        parser.exit(1, f"Retirement check stopped: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(any(row["status"] == "not_retired" for row in report["positions"]))


if __name__ == "__main__":
    raise SystemExit(main())
