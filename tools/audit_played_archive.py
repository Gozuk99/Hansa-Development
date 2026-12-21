"""Count eligible human-winner decisions in explicitly selected local played games.

Readiness only: no model, training or examples file. The original standard export
must be reproduced exactly. Whitespace edits and exports from a different
formatter are not silently normalized; distinct exact traces are kept distinct.
Always supply any separately reserved evaluation suites with --held-out-suite.
"""

import argparse
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.action_groups import unmasked_action_groups  # noqa: E402
from game.action_schema import TILE_TYPES, validate_action_schema_metadata  # noqa: E402
from game.game_runner import ReplayRecord, create_headless_game, legal_action_indices  # noqa: E402
from game.invariants import validate_game  # noqa: E402
from notation.export_base import _public_outcome, export_base_game  # noqa: E402
from notation.export_favours import set_initial_favours  # noqa: E402
from notation.htn import parse  # noqa: E402
from notation.recorded_action import (  # noqa: E402
    apply_recorded_action,
    is_recorded_green_city_skip,
    valid_recorded_action,
)
from notation.replay import replay  # noqa: E402
from training.practice_overlap import verify_practice_disjoint  # noqa: E402
from training.practice_positions import PRACTICE_ROOT  # noqa: E402

MAX_GAMES = 20
MAX_INTERACTIONS = 20_000
MAX_IN_MEMORY_EXAMPLES = 2_000


def _read_archive(path, root):
    path = Path(path).absolute()
    root = Path(root).absolute() / "played_games"
    sidecar = path.with_suffix(".json")
    if (
        path.suffix != ".htn"
        or not path.is_relative_to(root)
        or ".." in path.relative_to(root).parts
        or any(part.is_symlink() for part in (path, sidecar, *path.parents))
    ):
        raise ValueError("Choose an unlinked HTN inside the local played_games archive")
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") not in (
        "hansa-played-game-v1",
        "hansa-played-game-v2",
    ):
        raise ValueError("Unsupported played-game provenance")
    validate_action_schema_metadata(data, "Played game")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    board, count, seed = data["map_num"], data["player_count"], data["setup_seed"]
    trace, humans = data["action_trace"], data["human_seats"]
    allow_exact = data["format"] == "hansa-played-game-v2"
    if isinstance(trace, list) and len(trace) > MAX_INTERACTIONS:
        raise ValueError(f"Played games are limited to {MAX_INTERACTIONS:,} interactions")
    if (
        type(board) is not int
        or board not in (1, 2, 3)
        or type(count) is not int
        or count not in (3, 4, 5)
        or type(seed) is not int
        or not isinstance(trace, list)
        or not trace
        or any(not valid_recorded_action(action, allow_exact=allow_exact) for action in trace)
        or not isinstance(humans, list)
        or not humans
        or any(type(seat) is not int or not 1 <= seat <= count for seat in humans)
        or humans != sorted(set(humans))
    ):
        raise ValueError("Invalid board, action trace or human seat provenance")
    explicit_end = data.get("explicit_bonus_end_turn", False)
    britannia_version = data.get("britannia_rules_version", 0)
    if type(britannia_version) is not int or britannia_version not in (0, 1):
        raise ValueError("Invalid recorded Britannia rules version")
    if type(explicit_end) is not bool:
        raise ValueError("Invalid recorded bonus end-turn mode")
    identity_parts = [digest, seed, trace]
    if explicit_end or britannia_version:
        identity_parts.append(
            {
                "explicit_bonus_end_turn": explicit_end,
                "britannia_rules_version": britannia_version,
            }
        )
    identity = sha256(json.dumps(identity_parts, separators=(",", ":")).encode("utf-8")).hexdigest()
    if (
        data["htn_sha256"] != digest
        or data["archive_id"] != identity
        or path.relative_to(root).parts != (f"map{board}", f"{count}p", f"{identity}.htn")
    ):
        raise ValueError("The HTN, sidecar and archive identity do not match")
    text = raw.decode("utf-8")
    parsed = parse(text)
    module = parsed.headers.get("Modules")
    if (
        parsed.profile is not None
        or module not in ("-", "EF")
        or parsed.headers.get("StartSeat", "1") != "1"
    ):
        raise ValueError("Only standard games, optionally with Emperor's Favour, are supported")
    tiles = data["initial_favours"]
    if module == "EF":
        if (
            not isinstance(tiles, list)
            or len(tiles) != count
            or any(tile not in TILE_TYPES for tile in tiles)
            or len(set(tiles)) != count
        ):
            raise ValueError("Invalid recorded Emperor's Favour display")
        tiles = tuple(tiles)
    elif tiles is not None:
        raise ValueError("A standard game without Emperor's Favour cannot have a Favour display")
    record = ReplayRecord(
        board,
        count,
        seed,
        tuple(trace),
        use_emperors_favour=module == "EF",
        explicit_bonus_end_turn=explicit_end,
        britannia_rules_version=britannia_version,
    )
    return identity, text, parsed, record, set(humans), tiles


def _verified_decisions(text, parsed, record, tiles, *, humans=(), capture_example=None):
    # Re-encoding binds the actual transcript, not just an accidentally matching final score.
    if export_base_game(record, initial_favours=tiles) != text:
        raise ValueError("The exact action trace does not reproduce this HTN export")
    portable = replay(
        parsed,
        explicit_bonus_end_turn=record.explicit_bonus_end_turn,
        britannia_rules_version=record.britannia_rules_version,
    )
    game = create_headless_game(
        record.map_num,
        record.num_players,
        record.seed,
        use_emperors_favour=record.use_emperors_favour,
        explicit_bonus_end_turn=record.explicit_bonus_end_turn,
        britannia_rules_version=record.britannia_rules_version,
    )
    if tiles is not None:
        set_initial_favours(game, tiles)

    def outcome(final):
        return (
            tuple(player.final_score for player in final.players),
            {portable.seat(final.players.index(player)) for player in final.end_the_game()},
        )

    if not portable.game.game_end:
        raise ValueError("HTN does not verify a normal game ending")
    portable_outcome = outcome(portable.game)
    selected_seats = set(humans) & portable_outcome[1]
    decisions = []
    for index in record.action_trace:
        if is_recorded_green_city_skip(game, index):
            # The desktop-only Skip has no corresponding model training choice.
            apply_recorded_action(game, index)
            validate_game(game)
            continue
        if type(index) is not int:
            # An exact human Income choice has no AI label. Keep its board changes.
            if portable.seat(game.active_player) not in humans:
                raise ValueError("Exact Income must be recorded for a human seat")
            apply_recorded_action(game, index)
            validate_game(game)
            continue
        legal = legal_action_indices(game)
        if game.game_end or index not in legal:
            raise ValueError("The exact action trace contains an illegal or postgame interaction")
        seat = portable.seat(game.active_player)
        if capture_example is None:
            groups = unmasked_action_groups(game, legal)
            if len(groups) > 1:
                group = next(group for group in groups if index in group)
                decisions.append((seat, game.turn_phase.value, group))
        elif seat in selected_seats:
            example = capture_example(game, index)
            if example is not None:
                decisions.append(example)
        game.apply_ai_action(index)
        validate_game(game)

    if (
        not game.game_end
        or _public_outcome(game) != _public_outcome(portable.game)
        or outcome(game) != portable_outcome
    ):
        raise ValueError("HTN and exact trace do not verify the same normal game ending")
    scores, winners = outcome(game)
    return decisions, scores, winners


def _verified_inputs(paths, root, additional_suites):
    if not 1 <= len(paths) <= MAX_GAMES:
        raise ValueError(f"Choose between 1 and {MAX_GAMES} archived games")
    records = {}
    for path in paths:
        record = _read_archive(path, root)
        if record[0] in records:
            raise ValueError("Select each archived game only once")
        records[record[0]] = record[1:]

    verify_practice_disjoint(
        (
            create_headless_game(item.map_num, item.num_players, item.seed)
            for _, _, item, _, _ in records.values()
        ),
        additional_suites,
    )
    return records


def verified_archive_examples(paths, *, root=PRACTICE_ROOT, additional_suites=()):
    """Return examples by verified archive ID, only after the entire selection passes."""
    records = _verified_inputs(paths, root, additional_suites)
    from ai.observation_encoder import ObservationEncoder
    from training.archive_examples import archive_example

    encoder = ObservationEncoder()
    captured = 0

    def capture(game, index):
        nonlocal captured
        example = archive_example(game, index, encoder=encoder)
        if example is not None:
            captured += 1
            if captured > MAX_IN_MEMORY_EXAMPLES:
                raise ValueError("Too many in-memory examples; select fewer archived games")
        return example

    return {
        identity: tuple(
            _verified_decisions(
                text, parsed, record, tiles, humans=humans, capture_example=capture
            )[0]
        )
        for identity, (text, parsed, record, humans, tiles) in records.items()
    }


def audit(paths, *, root=PRACTICE_ROOT, additional_suites=()):
    records = _verified_inputs(paths, root, additional_suites)
    reports = []
    for identity, (text, parsed, record, humans, tiles) in records.items():
        decisions, scores, winners = _verified_decisions(text, parsed, record, tiles, humans=humans)
        human_winners = winners & humans
        choices = [(phase, group) for seat, phase, group in decisions if seat in human_winners]
        reports.append(
            {
                "archive_id": identity,
                "scores": scores,
                "winner_seats": sorted(winners),
                "human_winner_seats": sorted(human_winners),
                "eligible_decisions": len(choices),
                "choices_with_equivalent_actions": sum(len(group) > 1 for _, group in choices),
                "by_phase": dict(Counter(phase for phase, _ in choices)),
            }
        )
    return {
        "games": reports,
        "eligible_decisions": sum(row["eligible_decisions"] for row in reports),
    }


def main(argv=None, *, root=PRACTICE_ROOT):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("games", nargs="+", type=Path, help="Explicit local played-game HTN files")
    parser.add_argument("--held-out-suite", action="append", type=Path, default=[])
    args = parser.parse_args(argv)
    try:
        result = audit(args.games, root=root, additional_suites=args.held_out_suite)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Cannot audit played games: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
