"""Command-line entry point for targeted near-end-game state generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.action_codec import DEFAULT_ACTION_CODEC  # noqa: E402
from game.action_schema import action_schema_metadata  # noqa: E402
from game.game_config import GameConfiguration, human_players  # noqa: E402
from game.game_runner import legal_action_indices, select_progress_action  # noqa: E402
from game.loaded_state_validation import validate_loaded_game  # noqa: E402
from game.persistence import save_game  # noqa: E402
from game.structured_actions import IncomeInteraction, PostInteraction  # noqa: E402
from game.turn_state import TurnPhase  # noqa: E402
from training.balanced_state_generator import (  # noqa: E402
    BalancedGenerationRequest,
    BonusMarkerSetup,
    EndingCondition,
    RegionalFocus,
    StartingPosition,
    StrategicFocus,
    bonus_marker_configuration,
    generate_balanced_state,
    save_balanced_state,
    starting_bonus_marker_routes,
)
from training.near_term_win import generate_near_term_win  # noqa: E402
from training.practice_overlap import verify_practice_disjoint  # noqa: E402
from training.practice_positions import (  # noqa: E402
    save_near_term_win_practice_position,
    save_upgrade_practice_position,
)
from training.targeted_state_generator import (  # noqa: E402
    DEFAULT_OUTPUT_DIRECTORY,
    EndGameScenario,
    GenerationRequest,
    generate_state,
    save_generated_state,
)
from training.upgrade_practice import upgrade_practice_positions  # noqa: E402


def _optional_bool(value):
    return {"auto": None, "on": True, "off": False}[value]


def _route_readiness(value):
    return {"auto": None, "full": True, "one-short": False}[value]


@dataclass(frozen=True)
class EvaluationSpec:
    name: str
    map_num: int
    player_count: int
    ending_condition: EndingCondition | None
    score_range: tuple[int, int] = (16, 17)
    east_west: bool = False
    regional_focus: RegionalFocus | None = None
    mission_cards: bool = False
    emperors_favour: bool = False
    promo_markers: bool = False
    bonus_marker_setup: BonusMarkerSetup | None = None
    immediate_finish: bool = False
    bonus_markers_remaining: int = 2
    completed_cities_below_limit: int = 2
    prepared_routes_one_short: bool = True
    development_range: tuple[int, int] | None = None
    evaluation_set: str = "mid_late_end"
    prepare_ending_condition: bool = True
    round_range: tuple[int, int] = (8, 20)


# Version 11 rebuilds the fixed suite on the corrected Base and East boards.
EVALUATION_SUITE_VERSION = 11
RETIRED_EARLY_EVALUATION_SEED_COUNT = 27


def _regional_focus(player_count, ending_index):
    if player_count == 3:
        return RegionalFocus.WALES if ending_index == 1 else None
    focuses = (
        (RegionalFocus.WALES, RegionalFocus.ISLE_OF_MAN, RegionalFocus.SCOTLAND)
        if player_count == 4
        else (RegionalFocus.WALES, RegionalFocus.SCOTLAND, RegionalFocus.ISLE_OF_MAN)
    )
    return focuses[ending_index]


def _evaluation_specs():
    specs = []
    for map_num in (1, 2, 3):
        for players in (3, 4, 5):
            for ending_index, ending in enumerate(EndingCondition):
                immediate_finish = (map_num, players, ending) in {
                    (1, 3, EndingCondition.NEAR_SCORE),
                    (2, 4, EndingCondition.NEAR_BONUS_MARKERS),
                    (3, 5, EndingCondition.NEAR_COMPLETED_CITIES),
                }
                if (map_num, players) == (3, 4):
                    east_west_index = 0
                elif (map_num, players) == (3, 5):
                    east_west_index = 1
                else:
                    east_west_index = (map_num + players) % 3
                east_west = ending_index == east_west_index
                region = _regional_focus(players, ending_index) if map_num == 3 else None
                specs.append(
                    EvaluationSpec(
                        f"map{map_num}_{players}p_{ending.value}",
                        map_num,
                        players,
                        ending,
                        east_west=east_west,
                        regional_focus=region,
                        mission_cards=map_num == 1 and (players + ending_index) % 2 == 0,
                        emperors_favour=(map_num + players + ending_index) % 2 == 0,
                        promo_markers=(map_num + players + ending_index) % 2 == 1,
                        immediate_finish=immediate_finish,
                        score_range=(17, 18) if immediate_finish else (15, 16),
                        bonus_markers_remaining=0 if immediate_finish else 2,
                        completed_cities_below_limit=1 if immediate_finish else 2,
                        prepared_routes_one_short=not immediate_finish,
                    )
                )
    # Fresh evaluation is an untouched initial game position.
    for map_num in (1, 2, 3):
        for players in (3, 4, 5):
            for setup_index, marker_setup in enumerate(BonusMarkerSetup):
                configuration_index = (map_num - 1) * 9 + (players - 3) * 3 + setup_index
                specs.append(
                    EvaluationSpec(
                        f"map{map_num}_{players}p_fresh_{marker_setup.value}",
                        map_num,
                        players,
                        None,
                        score_range=(0, 0),
                        mission_cards=(map_num == 1 and configuration_index in {1, 3, 6, 8}),
                        emperors_favour=configuration_index % 2 == 0,
                        promo_markers=marker_setup is not BonusMarkerSetup.DEFAULT,
                        bonus_marker_setup=marker_setup,
                        prepared_routes_one_short=False,
                        development_range=(0, 0),
                        evaluation_set="fresh",
                        prepare_ending_condition=False,
                        round_range=(1, 1),
                    )
                )
    return tuple(specs)


EVALUATION_SPECS = _evaluation_specs()


def _evaluation_seed(base_seed, spec_index, spec):
    """Preserve the existing fixed Fresh boards after retiring Early evaluation."""
    retired_offset = RETIRED_EARLY_EVALUATION_SEED_COUNT if spec.evaluation_set == "fresh" else 0
    return base_seed + spec_index + retired_offset


def evaluation_request(spec, seed):
    if spec.ending_condition is None:
        raise ValueError("Fresh evaluation uses fresh_evaluation_game(), not balanced generation")
    return BalancedGenerationRequest(
        seed=seed,
        map_num=spec.map_num,
        player_count=spec.player_count,
        ending_condition=spec.ending_condition,
        score_range=spec.score_range,
        strategic_focus=(StrategicFocus.EAST_WEST if spec.east_west else StrategicFocus.NONE),
        regional_focus=spec.regional_focus,
        use_mission_cards=spec.mission_cards,
        use_emperors_favour=spec.emperors_favour,
        use_promo_markers=spec.promo_markers,
        bonus_marker_setup=spec.bonus_marker_setup,
        bonus_markers_remaining=spec.bonus_markers_remaining,
        completed_cities_below_limit=spec.completed_cities_below_limit,
        prepared_routes_one_short=spec.prepared_routes_one_short,
        development_range=spec.development_range,
        prepare_ending_condition=spec.prepare_ending_condition,
        round_range=spec.round_range,
        starting_position=(
            StartingPosition.IMMEDIATE_FINISH
            if spec.immediate_finish
            else StartingPosition.ONE_ROUND_BEFORE
        ),
    )


def fresh_evaluation_game(spec, seed):
    """Create one deterministic, untouched initial evaluation game."""
    if spec.evaluation_set != "fresh" or spec.bonus_marker_setup is None:
        raise ValueError("A Fresh evaluation spec with a marker setup is required")
    use_promos, promo_mode, promo_markers = bonus_marker_configuration(
        spec.bonus_marker_setup,
        seed,
    )
    return GameConfiguration(
        map_num=spec.map_num,
        player_count=spec.player_count,
        player_controls=human_players(spec.player_count),
        use_mission_cards=spec.mission_cards,
        use_emperors_favour=spec.emperors_favour,
        use_promo_markers=use_promos,
        promo_marker_mode=promo_mode,
        promo_markers=promo_markers,
        randomize_starting_bonus_marker_locations=True,
        seed=seed,
    ).create_game()


# Paired starts from distinct setups and four different placement routes.
MAP2_OPENING_SEEDS = ((711001, 0), (711002, 14), (711003, 32), (711004, 49))
# (round, active seat, seat-one paid actions, active seat's paid actions)
MAP2_OPENING_DEPTHS = {
    (1, 1, 1, 1): "one-action",
    (1, 2, 2, 0): "two-actions",
    (2, 1, 0, 0): "round-one",
}


def map2_opening_practice_positions():
    """Return fixed practice saves with legal replay prefixes; never play a whole game."""
    starts, positions = [], []
    income = DEFAULT_ACTION_CODEC.encode(IncomeInteraction(0))
    for seed, placement in MAP2_OPENING_SEEDS:
        start = GameConfiguration(
            map_num=2,
            player_count=4,
            player_controls=human_players(4),
            randomize_starting_bonus_marker_locations=True,
            seed=seed,
        ).create_game()
        starts.append(({"seed": seed, "income": income, "placement": placement}, start))
        for branch, first in (("income", income), ("placement", placement)):
            game = deepcopy(start)
            rng = Random(seed)
            trace = []
            depths = []
            for step in range(24):
                legal = legal_action_indices(game)
                if not legal:
                    raise ValueError(f"Opening {seed}/{branch} has no legal action")
                action = first if step == 0 else select_progress_action(game, legal, rng)
                if action not in legal:
                    raise ValueError(f"Opening {seed}/{branch} has an illegal action")
                if step == 0 and branch == "placement":
                    opening = DEFAULT_ACTION_CODEC.decode(action)
                    if not isinstance(opening, PostInteraction) or (
                        game.post_context(opening.post_slot)[1].owner is not None
                    ):
                        raise ValueError(f"Opening {seed} must place on an empty post")
                game.apply_ai_action(action)
                trace.append(action)
                if game.game_end or any(player.actions_index for player in game.players):
                    raise ValueError(f"Opening {seed}/{branch} ended or upgraded Actions")
                if game.turn_phase is not TurnPhase.ACTIONS:
                    continue
                depth = MAP2_OPENING_DEPTHS.get(
                    (
                        game.round_number,
                        game.current_player.order,
                        game.players[0].paid_actions_spent_this_turn,
                        game.current_player.paid_actions_spent_this_turn,
                    )
                )
                if depth is None or depth in depths:
                    continue
                validate_loaded_game(game)
                depths.append(depth)
                positions.append(
                    (
                        {
                            "seed": seed,
                            "branch": branch,
                            "depth": depth,
                            "round": game.round_number,
                            "seat": game.current_player.order,
                            "action_trace": list(trace),
                        },
                        deepcopy(game),
                    )
                )
                if depth == "round-one":
                    break
            if depths != list(MAP2_OPENING_DEPTHS.values()):
                raise ValueError(f"Opening {seed}/{branch} did not reach all three practice depths")
    return starts, positions


def _write_map2_opening_practice(output):
    directory = output / "map2-opening-practice"
    if directory.exists() or directory.is_symlink():
        raise ValueError(f"Practice folder {directory} already exists; nothing was overwritten")
    with redirect_stdout(StringIO()):
        starts, positions = map2_opening_practice_positions()
    directory.mkdir(parents=True)

    def save_fixture(item, game, name):
        saved = save_game(game, directory / name)
        with saved.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        return {**item, "file": name, "sha256": digest}

    manifest = {
        "purpose": "map2-opening-practice",
        "map": 2,
        "players": 4,
        "randomize_starting_bonus_marker_locations": True,
        "excluded_seeds": [start["seed"] for start, _ in starts],
        **action_schema_metadata(),
        "starts": [
            save_fixture(item, game, f"{item['seed']}-before-action.hansa") for item, game in starts
        ],
        "fixtures": [
            save_fixture(item, game, f"{item['seed']}-{item['branch']}-{item['depth']}.hansa")
            for item, game in positions
        ],
    }
    with (directory / "manifest.json").open("x", encoding="utf-8") as target:
        json.dump(manifest, target, indent=2)
        target.write("\n")
    print(
        f"Saved {len(starts)} starts and {len(positions)} Map 2 opening practice positions in {directory}"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument(
        "--upgrade-claim-practice",
        action="store_true",
        help="save practice boards with a full route ready to claim for an upgrade",
    )
    parser.add_argument(
        "--near-term-win-practice",
        action="store_true",
        help=(
            "save engine-proven two-action endgame boards with an alternate upgrade; "
            "no training, training readiness not verified"
        ),
    )
    parser.add_argument(
        "--held-out-suite",
        type=Path,
        action="append",
        default=[],
        help="additional private evaluation suite directory for near-term practice",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument(
        "--eval",
        action="store_true",
        help=f"create the permanent {len(EVALUATION_SPECS)}-state evaluation suite",
    )
    parser.add_argument(
        "--map2-opening-practice",
        action="store_true",
        help="save fixed four-player Map 2 openings to a separate local folder",
    )
    parser.add_argument(
        "--fresh-eval",
        action="store_true",
        help="append the inactive Fresh fixed-evaluation states without replacing the suite",
    )
    parser.add_argument(
        "--scenario",
        choices=["random", *(item.value for item in EndGameScenario)],
        default="random",
    )
    parser.add_argument(
        "--immediate-finish",
        action="store_true",
        help="make the prepared player act first instead of after the other players",
    )
    parser.add_argument(
        "--east-west-path-length",
        choices=("short", "medium", "long"),
        help="choose an East-West path group when --scenario east_west is used",
    )
    parser.add_argument(
        "--prepared-route",
        choices=("auto", "full", "one-short"),
        default="auto",
        help="choose whether a targeted scoring route is full or one post short",
    )
    parser.add_argument(
        "--map", dest="map_num", choices=("random", "1", "2", "3"), default="random"
    )
    parser.add_argument("--players", choices=("random", "3", "4", "5"), default="random")
    for option in ("mission-cards", "emperors-favour", "promo-markers"):
        parser.add_argument(f"--{option}", choices=("auto", "on", "off"), default="auto")
    args = parser.parse_args(argv)
    if args.seed is None:
        if args.near_term_win_practice:
            parser.error("--near-term-win-practice requires --seed")
        args.seed = 1
    return args


def _generate_evaluation_suite(args):
    evaluation_directory = args.output / "evaluation"
    if evaluation_directory.exists() and any(evaluation_directory.iterdir()):
        raise SystemExit(
            f"Evaluation suite already exists at {evaluation_directory}; it was not overwritten"
        )

    manifest = []
    for index, spec in enumerate(EVALUATION_SPECS):
        seed = _evaluation_seed(args.seed, index, spec)
        if spec.evaluation_set == "fresh":
            game = fresh_evaluation_game(spec, seed)
            save_path, metadata_path = _save_fresh_evaluation_state(
                game,
                spec,
                seed,
                evaluation_directory,
            )
            manifest.append(
                _fresh_manifest_entry(
                    game,
                    spec,
                    seed,
                    save_path,
                    metadata_path,
                    evaluation_directory,
                )
            )
            print(f"{index + 1}/{len(EVALUATION_SPECS)} {spec.name}: {save_path}")
            continue
        generated = generate_balanced_state(evaluation_request(spec, seed), max_attempts=10_000)
        save_path, metadata_path = save_balanced_state(
            generated,
            evaluation_directory / spec.name,
        )
        focuses = ["east_west"] if spec.east_west else []
        if spec.regional_focus is not None:
            focuses.append(spec.regional_focus.value)
        manifest.append(
            {
                **asdict(spec),
                "suite_version": EVALUATION_SUITE_VERSION,
                "scenario": "+".join((spec.ending_condition.value, *focuses)),
                "ending_condition": spec.ending_condition.value,
                "regional_focus": (
                    None if spec.regional_focus is None else spec.regional_focus.value
                ),
                "starting_score_by_seat": generated.starting_scores_by_seat,
                "starting_development_by_seat": generated.starting_development_by_seat,
                "seed": seed,
                "save_file": save_path.relative_to(evaluation_directory).as_posix(),
                "metadata_file": metadata_path.relative_to(evaluation_directory).as_posix(),
            }
        )
        print(f"{index + 1}/{len(EVALUATION_SPECS)} {spec.name}: {save_path}")

    evaluation_directory.mkdir(parents=True, exist_ok=True)
    (evaluation_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Created {len(EVALUATION_SPECS)} fixed evaluation states in {evaluation_directory}")


def _save_fresh_evaluation_state(game, spec, seed, evaluation_directory):
    identity = {
        "suite_version": EVALUATION_SUITE_VERSION,
        "evaluation_set": "fresh",
        "seed": seed,
        "map_num": spec.map_num,
        "player_count": spec.player_count,
        "mission_cards": spec.mission_cards,
        "emperors_favour": spec.emperors_favour,
        "bonus_marker_setup": spec.bonus_marker_setup.value,
    }
    state_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    directory = (
        evaluation_directory / "fresh_game" / f"map_{spec.map_num}" / f"{spec.player_count}_players"
    )
    save_path = save_game(game, directory / f"state-{state_id}.hansa")
    metadata_path = directory / f"state-{state_id}.json"
    metadata_path.write_text(
        json.dumps(
            {
                **identity,
                "state_id": f"state-{state_id}",
                "starting_score_by_seat": [player.score for player in game.players],
                "starting_development_by_seat": [0 for _player in game.players],
                "emperor_tiles": list(game.tile_pool),
                "bonus_marker_draw_supply": list(game.selected_map.bonus_marker_pool),
                "starting_bonus_marker_routes": starting_bonus_marker_routes(game),
                "save_file": save_path.name,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return save_path, metadata_path


def _fresh_manifest_entry(
    game,
    spec,
    seed,
    save_path,
    metadata_path,
    evaluation_directory,
):
    return {
        **asdict(spec),
        "suite_version": EVALUATION_SUITE_VERSION,
        "scenario": "fresh_game",
        "ending_condition": None,
        "regional_focus": None,
        "starting_score_by_seat": tuple(player.score for player in game.players),
        "starting_development_by_seat": tuple(0 for _player in game.players),
        "seed": seed,
        "save_file": save_path.relative_to(evaluation_directory).as_posix(),
        "metadata_file": metadata_path.relative_to(evaluation_directory).as_posix(),
    }


def _append_fresh_evaluation_suite(args):
    evaluation_directory = args.output / "evaluation"
    manifest_path = evaluation_directory / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Evaluation manifest does not exist at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if any(entry.get("evaluation_set") == "fresh" for entry in manifest):
        raise SystemExit("Fresh evaluation states already exist; nothing was overwritten")

    fresh_specs = [spec for spec in EVALUATION_SPECS if spec.evaluation_set == "fresh"]
    spec_indices = {spec.name: index for index, spec in enumerate(EVALUATION_SPECS)}
    for position, spec in enumerate(fresh_specs, 1):
        spec_index = spec_indices[spec.name]
        seed = _evaluation_seed(args.seed, spec_index, spec)
        game = fresh_evaluation_game(spec, seed)
        save_path, metadata_path = _save_fresh_evaluation_state(
            game,
            spec,
            seed,
            evaluation_directory,
        )
        manifest.append(
            _fresh_manifest_entry(
                game,
                spec,
                seed,
                save_path,
                metadata_path,
                evaluation_directory,
            )
        )
        print(f"{position}/{len(fresh_specs)} {spec.name}: {save_path}")

    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    print(f"Appended {len(fresh_specs)} Fresh states; suite now contains {len(manifest)} states")


def _write_upgrade_claim_practice(args):
    maps = (1, 2, 3) if args.map_num == "random" else (int(args.map_num),)
    counts = (3, 4, 5) if args.players == "random" else (int(args.players),)
    if not 1 <= args.count <= 5:
        raise ValueError("Choose 1 to 5 upgrade practice positions per map and player count")
    with redirect_stdout(StringIO()):
        positions = [
            position
            for map_num in maps
            for players in counts
            for position in upgrade_practice_positions(
                map_num, players, seed=args.seed, count=args.count
            )
        ]
    for claim, game in positions:
        path = save_upgrade_practice_position(game, claim=claim, root=args.output / "training")
        print(f"Seat {claim['seat']}: {' to '.join(claim['route'])} for {claim['upgrade']}: {path}")


def _save_near_term_win_practice(args, *, root=None):
    if any((args.eval, args.fresh_eval, args.map2_opening_practice, args.upgrade_claim_practice)):
        raise ValueError("Near-term win practice cannot be combined with other generation modes")
    if args.map_num == "random" or args.players == "random":
        raise ValueError("Near-term win practice requires --map and --players")
    if args.seed is None or args.seed < 0 or not 1 <= args.count <= 5:
        raise ValueError("Choose an explicit nonnegative seed and --count from 1 to 5")
    try:
        ending = EndingCondition(args.scenario)
    except ValueError as error:
        raise ValueError(
            "Choose --scenario near_score, near_bonus_markers or near_completed_cities"
        ) from error
    if (
        args.immediate_finish
        or args.east_west_path_length is not None
        or args.prepared_route != "auto"
    ):
        raise ValueError("Near-term win practice uses its own proven route and turn")
    if any(
        value not in ("auto", "off")
        for value in (args.mission_cards, args.emperors_favour, args.promo_markers)
    ):
        raise ValueError("Near-term win practice uses standard rules without optional modules")
    if args.output.resolve() != DEFAULT_OUTPUT_DIRECTORY.resolve():
        raise ValueError("Near-term win practice uses its separate managed folder; omit --output")

    map_num, player_count = int(args.map_num), int(args.players)
    positions, origins = [], set()
    with redirect_stdout(StringIO()):
        for seed in range(args.seed, args.seed + args.count):
            witness = generate_near_term_win(
                seed,
                map_num=map_num,
                player_count=player_count,
                ending_condition=ending,
                max_attempts=4,
                include_upgrade_distractor=True,
            )
            game = witness.game
            origin = game.map_num, len(game.players), game.seed
            if origin[:2] != (map_num, player_count) or type(game.seed) is not int:
                raise ValueError("Generated position does not match its requested board or setup")
            if origin in origins:
                raise ValueError("Generated positions repeat an actual setup seed")
            origins.add(origin)
            discovery = {
                "scenario": "near_term_win_upgrade_distractor",
                "ending_condition": ending.value,
                "requested_seed": seed,
                "setup_seed": game.seed,
                "starting_seat": game.current_player.order,
                "target_route_slot": witness.target_route_slot,
                "proof_paid_actions": 2,
                "proof_action_indices": list(witness.action_indices),
            }
            positions.append((game, discovery))
    # A failed fixture or held-out overlap stops the whole preflight before any save.
    verify_practice_disjoint((game for game, _ in positions), args.held_out_suite)
    return {
        "purpose": "near_term_win_practice",
        "training_readiness": "not_verified",
        "warning": (
            "Engine-legal wins only, not training-ready. Current training scaffolding may "
            "hide early placements until more pieces are picked up, and older checkpoint "
            "settings may hide Move. Check movement readiness before training. "
            "Existing practice pools do not select these saves."
        ),
        "saved": [
            {
                "path": str(
                    save_near_term_win_practice_position(
                        game, discovery=discovery, root=root
                    )
                ),
                "requested_seed": discovery["requested_seed"],
                "setup_seed": discovery["setup_seed"],
                "starting_seat": discovery["starting_seat"],
            }
            for game, discovery in positions
        ],
    }


def main(argv=None):
    args = parse_args(argv)
    if args.near_term_win_practice:
        try:
            report = _save_near_term_win_practice(args)
        except (OSError, ValueError, RuntimeError) as error:
            raise SystemExit(f"Could not create near-term win practice: {error}") from error
        print(json.dumps(report, indent=2))
        return
    if args.held_out_suite:
        raise SystemExit("--held-out-suite requires --near-term-win-practice")
    if args.upgrade_claim_practice:
        if args.eval or args.fresh_eval or args.map2_opening_practice:
            raise SystemExit("Upgrade practice cannot be combined with other generation modes")
        if any(
            value not in ("auto", "off")
            for value in (args.mission_cards, args.emperors_favour, args.promo_markers)
        ):
            raise SystemExit("Upgrade practice uses standard rules without optional modules")
        try:
            _write_upgrade_claim_practice(args)
        except (OSError, ValueError, RuntimeError) as error:
            raise SystemExit(f"Could not create upgrade claim practice: {error}") from error
        return
    if args.map2_opening_practice:
        if args.eval or args.fresh_eval:
            raise SystemExit("Opening practice cannot be combined with evaluation generation")
        try:
            _write_map2_opening_practice(args.output)
        except (OSError, ValueError, RuntimeError) as error:
            raise SystemExit(f"Could not create opening practice: {error}") from error
        return
    if args.fresh_eval:
        _append_fresh_evaluation_suite(args)
        return
    if args.eval:
        _generate_evaluation_suite(args)
        return
    if args.count < 1:
        raise SystemExit("--count must be positive")
    for offset in range(args.count):
        request = GenerationRequest(
            seed=args.seed + offset,
            scenario=None if args.scenario == "random" else EndGameScenario(args.scenario),
            map_num=None if args.map_num == "random" else int(args.map_num),
            player_count=None if args.players == "random" else int(args.players),
            use_mission_cards=_optional_bool(args.mission_cards),
            use_emperors_favour=_optional_bool(args.emperors_favour),
            use_promo_markers=_optional_bool(args.promo_markers),
            immediate_finish=args.immediate_finish,
            east_west_path_length=args.east_west_path_length,
            prepared_route_full=_route_readiness(args.prepared_route),
        )
        generated = generate_state(request)
        save_path, _metadata_path = save_generated_state(generated, args.output)
        print(f"{generated.scenario.value}: {save_path}")


if __name__ == "__main__":
    main()
