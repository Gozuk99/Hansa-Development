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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.action_groups import unmasked_action_groups  # noqa: E402
from game.income_rules import legacy_partial_bank_all_index  # noqa: E402
from game.game_runner import (  # noqa: E402
    FAVOUR_ACTION_TIMING_VERSION,
    create_headless_game,
    legal_action_indices,
    set_favour_replay_timing,
)
from game.invariants import validate_game  # noqa: E402
from notation.exact_archive import history_key, outcome as exact_outcome, read_exact_archive  # noqa: E402
from notation.export_base import _public_outcome, export_base_game  # noqa: E402
from notation.export_favours import set_initial_favours  # noqa: E402
from notation.played_archive import MAX_INTERACTIONS, read_played_archive as _read_archive  # noqa: E402
from notation.recorded_action import (  # noqa: E402
    apply_recorded_action,
    is_recorded_green_city_skip,
)
from notation.replay import replay  # noqa: E402
from training.practice_overlap import verify_practice_disjoint  # noqa: E402
from training.practice_positions import PRACTICE_ROOT  # noqa: E402

MAX_GAMES = 20
MAX_IN_MEMORY_EXAMPLES = 2_000


def _verified_decisions(
    text, parsed, record, tiles, *, humans=(), capture_example=None, check_budget=None
):
    timing = (
        record.favour_action_timing_version
        if capture_example is None
        else FAVOUR_ACTION_TIMING_VERSION
    )
    if parsed is not None:
        # Re-encoding binds the actual transcript, not just an accidentally matching final score.
        if export_base_game(record, initial_favours=tiles) != text:
            raise ValueError("The exact action trace does not reproduce this HTN export")
        portable = replay(
            parsed,
            explicit_bonus_end_turn=record.explicit_bonus_end_turn,
            britannia_rules_version=record.britannia_rules_version,
            green_city_tribute_rules_version=record.green_city_tribute_rules_version,
            favour_action_timing_version=timing,
        )
        if not portable.game.game_end:
            raise ValueError("HTN does not verify a normal game ending")
        seat_of = portable.seat
    else:

        def seat_of(index):
            return index + 1

    game = create_headless_game(
        record.map_num,
        record.num_players,
        record.seed,
        use_emperors_favour=record.use_emperors_favour,
        explicit_bonus_end_turn=record.explicit_bonus_end_turn,
        britannia_rules_version=record.britannia_rules_version,
        green_city_tribute_rules_version=record.green_city_tribute_rules_version,
    )
    set_favour_replay_timing(game, timing)
    if tiles is not None:
        set_initial_favours(game, tiles)

    def outcome(final):
        return (
            tuple(player.final_score for player in final.players),
            {seat_of(final.players.index(player)) for player in final.end_the_game()},
        )

    portable_outcome = (
        outcome(portable.game)
        if parsed is not None
        else (tuple(text["scores"]), set(text["winners"]))
    )
    selected_seats = set(humans) & portable_outcome[1]
    decisions = []
    for index in record.action_trace:
        if check_budget is not None:
            check_budget()
        if game.game_end:
            raise ValueError("The exact action trace contains a postgame interaction")
        if is_recorded_green_city_skip(game, index):
            # The desktop-only Skip has no corresponding model training choice.
            apply_recorded_action(game, index)
            validate_game(game)
            continue
        if type(index) is not int:
            # An exact human Income choice has no AI label. Keep its board changes.
            if seat_of(game.active_player) not in humans:
                raise ValueError("Exact Income must be recorded for a human seat")
            apply_recorded_action(game, index)
            validate_game(game)
            continue
        if legacy_partial_bank_all_index(game, index):
            # Replay the explicit historic quantity but never train an action
            # that is illegal for current Bank C gameplay.
            apply_recorded_action(game, index)
            validate_game(game)
            continue
        legal = legal_action_indices(game)
        if game.game_end or index not in legal:
            raise ValueError("The exact action trace contains an illegal or postgame interaction")
        seat = seat_of(game.active_player)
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
        or (parsed is not None and _public_outcome(game) != _public_outcome(portable.game))
        or (parsed is None and exact_outcome(game) != text)
        or outcome(game) != portable_outcome
    ):
        raise ValueError("HTN and exact trace do not verify the same normal game ending")
    scores, winners = outcome(game)
    return decisions, scores, winners


def _verified_inputs(paths, root, additional_suites):
    if not 1 <= len(paths) <= MAX_GAMES:
        raise ValueError(f"Choose between 1 and {MAX_GAMES} archived games")
    records = {}
    histories = set()
    for path in paths:
        record = (
            read_exact_archive(path, root)
            if Path(path).suffix == ".exact"
            else _read_archive(path, root)
        )
        key = history_key(record[3], record[5])
        if record[0] in records or key in histories:
            raise ValueError("Select each archived game only once")
        histories.add(key)
        records[record[0]] = record[1:]

    verify_practice_disjoint(
        (
            create_headless_game(item.map_num, item.num_players, item.seed)
            for _, _, item, _, _ in records.values()
        ),
        additional_suites,
    )
    return records


def verified_archive_examples(
    paths, *, root=PRACTICE_ROOT, additional_suites=(), eligible_actions=None, check_budget=None
):
    """Return examples by verified archive ID, only after the entire selection passes."""
    records = _verified_inputs(paths, root, additional_suites)
    from ai.observation_encoder import ObservationEncoder
    from training.archive_examples import archive_example

    encoder = ObservationEncoder()
    captured = 0

    def capture(game, index):
        nonlocal captured
        example = archive_example(game, index, encoder=encoder, eligible_actions=eligible_actions)
        if example is not None:
            captured += 1
            if captured > MAX_IN_MEMORY_EXAMPLES:
                raise ValueError("Too many in-memory examples; select fewer archived games")
        return example

    return {
        identity: tuple(
            _verified_decisions(
                text,
                parsed,
                record,
                tiles,
                humans=humans,
                capture_example=capture,
                check_budget=check_budget,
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
