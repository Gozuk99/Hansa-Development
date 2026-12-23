"""Curriculum runner with balanced configurations and composable focuses."""

from __future__ import annotations

import random
from dataclasses import dataclass

from game.game_config import GameConfiguration, human_players
from game.persistence import save_game
from training.balanced_state_generator import (
    BRITANNIA_END_TRAINING_SCORE_SPREAD,
    DEFAULT_PROJECTED_SCORE_SPREAD,
    EAST_WEST_FOCUSES,
    BalancedGenerationRequest,
    BonusMarkerSetup,
    EndingCondition,
    MoveContinuationScenario,
    RegionalFocus,
    StartingPosition,
    StrategicFocus,
    bonus_marker_configuration,
    generate_balanced_state,
    save_balanced_state,
    starting_bonus_marker_routes,
)
from training.curriculum import CurriculumRunner, StateDescriptor
from training.focused_plan import focused_recovery_seed

from training.training_balance import CONFIGURATIONS as CONFIGURATIONS
from training.training_balance import configuration_at

ENDING_CONDITIONS = tuple(EndingCondition)
MOVE_CONTINUATION_NON_FRESH_FRACTION = 0.16
MOVE_CONTINUATION_SCENARIOS = tuple(MoveContinuationScenario)


@dataclass(frozen=True)
class MaturityProfile:
    name: str
    weight: int
    score_range: tuple[int, int] | None
    development_range: tuple[int, int] | None
    bonus_markers_remaining: int | None
    completed_cities_below_limit: int | None
    starting_position: StartingPosition | None
    round_range: tuple[int, int]

    @property
    def fresh(self):
        return self.score_range is None

    @property
    def starting_position_label(self):
        if self.name == "end":
            return self.starting_position.value
        return ""


MATURITY_PROFILES = (
    MaturityProfile("fresh", 10, None, None, None, None, None, (1, 1)),
    # Early training is temporarily disabled because Fresh already covers opening/early play;
    # its profile remains available for evaluation and can be restored by raising this weight.
    MaturityProfile("early", 0, (0, 5), (2, 4), 9, 7, StartingPosition.ONE_ROUND_BEFORE, (2, 5)),
    MaturityProfile("mid", 3, (6, 11), (5, 7), 3, 5, StartingPosition.ONE_ROUND_BEFORE, (6, 10)),
    MaturityProfile("late", 4, (12, 15), (7, 9), 2, 3, StartingPosition.ONE_ROUND_BEFORE, (11, 15)),
    MaturityProfile(
        "end", 3, (16, 17), (9, 11), 1, 2, StartingPosition.TWO_DECISIONS_BEFORE, (16, 20)
    ),
)
MATURITY_CYCLE = tuple(profile for profile in MATURITY_PROFILES for _ in range(profile.weight))
_PROFILE_BY_NAME = {profile.name: profile for profile in MATURITY_PROFILES}
EVALUATION_MATURITY_CYCLE = tuple(
    _PROFILE_BY_NAME[name]
    for name, count in (("early", 4), ("mid", 3), ("late", 2), ("end", 1))
    for _ in range(count)
)


def _select_focus(rng, map_num, player_count, ending_condition):
    focus_roll = rng.random()
    focus = StrategicFocus.NONE
    if focus_roll < 0.10:
        focus = StrategicFocus.SPECIAL_PRESTIGE
    elif focus_roll < 0.25:
        focus = StrategicFocus.NETWORK_KEYS
    elif focus_roll < 0.50:
        focus = StrategicFocus.DUAL_EAST_WEST if rng.random() < 0.5 else StrategicFocus.EAST_WEST
        if ending_condition is EndingCondition.NEAR_COMPLETED_CITIES:
            focus = StrategicFocus.EAST_WEST
    regional = None
    if (
        focus
        not in (
            StrategicFocus.SPECIAL_PRESTIGE,
            StrategicFocus.NETWORK_KEYS,
        )
        and map_num == 3
        and rng.random() < 0.25
    ):
        choices = [RegionalFocus.WALES]
        if player_count > 3:
            choices.extend((RegionalFocus.SCOTLAND, RegionalFocus.ISLE_OF_MAN))
        if (
            ending_condition is EndingCondition.NEAR_COMPLETED_CITIES and focus in EAST_WEST_FOCUSES
        ) or ending_condition is EndingCondition.NEAR_BONUS_MARKERS:
            choices = [choice for choice in choices if choice is not RegionalFocus.ISLE_OF_MAN]
        regional = rng.choice(choices)
    return focus, regional


def _focus_labels(focus, regional):
    labels = {
        StrategicFocus.NONE: [],
        StrategicFocus.EAST_WEST: ["east_west"],
        StrategicFocus.DUAL_EAST_WEST: ["dual_east_west"],
        StrategicFocus.BLOCKED_EAST_WEST: ["east_west", "blocked"],
        StrategicFocus.BLOCKED_DUAL_EAST_WEST: ["dual_east_west", "blocked"],
        StrategicFocus.SPECIAL_PRESTIGE: ["special_prestige"],
        StrategicFocus.NETWORK_KEYS: ["network_keys"],
    }[focus]
    if regional is not None:
        labels.append(regional.value)
    return tuple(labels)


def _scenario_condition_label(maturity, ending_condition):
    if maturity.name == "early":
        return None
    if maturity.name == "mid":
        return {
            EndingCondition.NEAR_SCORE: "score_focus",
            EndingCondition.NEAR_BONUS_MARKERS: "bonus_marker_focus",
            EndingCondition.NEAR_COMPLETED_CITIES: "completed_city_focus",
        }[ending_condition]
    return ending_condition.value


def _select_optional_modules(rng, map_num):
    use_missions = map_num == 1 and rng.random() < 0.40
    use_favour = rng.choice((False, True))
    marker_roll = rng.random()
    if marker_roll < 0.50:
        marker_setup = BonusMarkerSetup.DEFAULT
    elif marker_roll < 0.75:
        marker_setup = BonusMarkerSetup.ALL_PROMOS
    else:
        marker_setup = BonusMarkerSetup.MIXED
    return use_missions, use_favour, marker_setup


def _select_fresh_optional_modules(rng, map_num):
    return (
        map_num == 1 and rng.random() < 0.50,
        rng.random() < 0.50,
        rng.choice(tuple(BonusMarkerSetup)),
    )


def _optional_start_metadata(game, marker_setup):
    """Report the actual optional modules and marker/tile state of the start."""
    return {
        "mission_cards_enabled": game.use_mission_cards,
        "emperors_favour_enabled": game.use_emperors_favour,
        "emperors_favour_tiles": tuple(game.tile_pool),
        "bonus_marker_supply_mode": {
            BonusMarkerSetup.DEFAULT: "standard",
            BonusMarkerSetup.ALL_PROMOS: "full_promo",
            BonusMarkerSetup.MIXED: "random_mix",
        }[marker_setup],
        "bonus_marker_draw_supply": tuple(game.selected_map.bonus_marker_pool),
        "starting_bonus_marker_routes": starting_bonus_marker_routes(game),
    }


class BalancedCurriculumRunner(CurriculumRunner):
    """Keep every nine generated training positions balanced by map and player count."""

    def __init__(self, trainer, *args, **kwargs):
        super().__init__(trainer, *args, **kwargs)
        saved = trainer.curriculum_state or {}
        self.training_generation_number = saved.get("training_generation_number", 0)

    def _curriculum_state(self, *, batch_complete=True):
        state = super()._curriculum_state(batch_complete=batch_complete)
        state["training_generation_number"] = self.training_generation_number
        return state

    def _record_completed_training_game(self):
        super()._record_completed_training_game()
        self.training_generation_number += 1

    def _configuration_for_game(self):
        return configuration_at(self.config.seed, self.training_generation_number)

    def _training_attempt_count(self):
        attempts = super()._training_attempt_count()
        # Saved-game pairs in the isolated mixed runner have a separate plan.
        return attempts if self._supports_mixed_plan else 3 * attempts

    def _training_attempt_setup_seed(self, seed, retry_count):
        if retry_count <= self.config.retry_limit:
            return seed
        return focused_recovery_seed(
            self.training_generation_number, retry_count, self.config.retry_limit
        )

    def _generate_recovery_state(self, stage, seed, directory, retry_count):
        setup_seed = self._training_attempt_setup_seed(seed, retry_count)
        if retry_count < 2 * (self.config.retry_limit + 1):
            return self._generate_state(stage, setup_seed, directory)
        descriptor = self._generate_state(stage, setup_seed, directory, fresh_only=True)
        self._report("Training Setup recovered: playing an ordinary Fresh game in the same cell")
        return descriptor

    def _maturity_for_game(self, generation_number=None):
        generation_number = (
            self.training_generation_number if generation_number is None else generation_number
        )
        block, index = divmod(generation_number, len(MATURITY_CYCLE))
        profiles = list(MATURITY_CYCLE)
        random.Random(self.config.seed + 500_009 + block * 1_000_003).shuffle(profiles)
        return profiles[index]

    def _evaluation_maturity_for_seed(self, seed):
        block, index = divmod(seed, len(EVALUATION_MATURITY_CYCLE))
        profiles = list(EVALUATION_MATURITY_CYCLE)
        random.Random(self.config.seed + 500_009 + block * 1_000_003).shuffle(profiles)
        return profiles[index]

    def _move_continuation_spec(self, maturity, generation_number=None):
        """Select an independent targeted Mid/Late/End Move setup deterministically."""
        if maturity.name not in {"mid", "late", "end"}:
            return None
        generation_number = self.game_number if generation_number is None else generation_number
        rng = random.Random(self.config.seed + 900_001 + generation_number * 1_000_003)
        if rng.random() >= MOVE_CONTINUATION_NON_FRESH_FRACTION:
            return None
        scenario = rng.choice(MOVE_CONTINUATION_SCENARIOS)
        if scenario is MoveContinuationScenario.MOVE_TO_CLAIM:
            return scenario, 3, 3
        if scenario is MoveContinuationScenario.PARTIAL_USE:
            return scenario, 5, 2
        capacity = rng.choice((3, 4, 5))
        minimum_held = 2 if scenario is MoveContinuationScenario.PRODUCTIVE_PLACEMENT else 1
        return scenario, capacity, rng.randint(minimum_held, capacity - 1)

    @staticmethod
    def _stage_label(_stage):
        return "fresh_mid_late_end_game"

    @staticmethod
    def _stage_action_limit(_stage):
        return 10_000

    def _training_action_limit(self, stage, descriptor):
        maturity = (descriptor.scenario or stage.name).partition("+")[0]
        return 15_000 if maturity == "early" else self._stage_action_limit(stage)

    def _generate_state(
        self, _stage, seed, directory, *, map_num=None, player_count=None, fresh_only=False
    ):
        rng = random.Random(seed)
        is_training_generation = map_num is None and player_count is None
        if is_training_generation:
            map_num, player_count = self._configuration_for_game()
        else:
            map_num = rng.choice((1, 2, 3)) if map_num is None else map_num
            player_count = rng.choice((3, 4, 5)) if player_count is None else player_count

        if fresh_only:
            maturity = _PROFILE_BY_NAME["fresh"]
        elif is_training_generation:
            maturity = self._maturity_for_game()
        else:
            maturity = self._evaluation_maturity_for_seed(seed)
        self._latest_descriptor = StateDescriptor(
            directory / f"pending-{seed}.hansa",
            None,
            map_num,
            player_count,
            seed,
            scenario=maturity.name,
            starting_position=maturity.starting_position_label,
        )
        if maturity.fresh:
            use_missions, use_favour, marker_setup = _select_fresh_optional_modules(rng, map_num)
            use_promos, promo_mode, promo_markers = bonus_marker_configuration(marker_setup, seed)
            configuration = GameConfiguration(
                map_num=map_num,
                player_count=player_count,
                player_controls=human_players(player_count),
                use_mission_cards=use_missions,
                use_emperors_favour=use_favour,
                use_promo_markers=use_promos,
                promo_marker_mode=promo_mode,
                promo_markers=promo_markers,
                randomize_starting_bonus_marker_locations=True,
                seed=seed,
            )
            game = configuration.create_game()
            path = save_game(game, directory / f"full-{seed}.hansa")
            descriptor = StateDescriptor(
                path=path,
                metadata_path=None,
                map_num=map_num,
                player_count=player_count,
                seed=seed,
                scenario="fresh",
                starting_position="",
                starting_scores_by_seat=tuple(player.score for player in game.players),
                starting_development_by_seat=tuple(0 for _player in game.players),
                **_optional_start_metadata(game, marker_setup),
            )
            self._latest_descriptor = descriptor
            return descriptor

        use_missions, use_favour, marker_setup = _select_optional_modules(rng, map_num)
        move_continuation_spec = (
            self._move_continuation_spec(maturity) if is_training_generation else None
        )

        ending_condition = ENDING_CONDITIONS[
            self.training_generation_number % len(ENDING_CONDITIONS)
        ]
        focus, regional = _select_focus(rng, map_num, player_count, ending_condition)
        if maturity.name == "early":
            focus, regional = StrategicFocus.NONE, None
        elif maturity.name == "mid":
            focus = {
                StrategicFocus.DUAL_EAST_WEST: StrategicFocus.EAST_WEST,
                StrategicFocus.BLOCKED_DUAL_EAST_WEST: StrategicFocus.BLOCKED_EAST_WEST,
                StrategicFocus.NETWORK_KEYS: StrategicFocus.NONE,
            }.get(focus, focus)
            regional = None
        generated = generate_balanced_state(
            BalancedGenerationRequest(
                seed=seed,
                map_num=map_num,
                player_count=player_count,
                ending_condition=ending_condition,
                score_range=maturity.score_range,
                projected_score_spread=(
                    BRITANNIA_END_TRAINING_SCORE_SPREAD
                    if is_training_generation
                    and map_num == 3
                    and maturity.name == "end"
                    and ending_condition is EndingCondition.NEAR_SCORE
                    else DEFAULT_PROJECTED_SCORE_SPREAD
                ),
                strategic_focus=focus,
                regional_focus=regional,
                use_mission_cards=use_missions,
                use_emperors_favour=use_favour,
                use_promo_markers=marker_setup is not BonusMarkerSetup.DEFAULT,
                bonus_marker_setup=marker_setup,
                bonus_markers_remaining=maturity.bonus_markers_remaining,
                completed_cities_below_limit=maturity.completed_cities_below_limit,
                starting_position=maturity.starting_position,
                prepared_routes_one_short=maturity.name != "early",
                development_range=maturity.development_range,
                prepare_ending_condition=maturity.name != "early",
                round_range=maturity.round_range,
                move_continuation_scenario=(
                    move_continuation_spec[0] if move_continuation_spec else None
                ),
                move_capacity=move_continuation_spec[1] if move_continuation_spec else None,
                move_held_piece_count=(
                    move_continuation_spec[2] if move_continuation_spec else None
                ),
            )
        )
        path, metadata_path = save_balanced_state(
            generated,
            directory,
            scenario_directory=maturity.name if maturity.name == "early" else None,
        )
        scenario = "+".join(
            filter(
                None,
                (
                    maturity.name,
                    _scenario_condition_label(maturity, ending_condition),
                    *_focus_labels(focus, regional),
                    (
                        f"{move_continuation_spec[0].value}_move{move_continuation_spec[1]}"
                        f"_holding{move_continuation_spec[2]}"
                        if move_continuation_spec
                        else None
                    ),
                ),
            )
        )
        descriptor = StateDescriptor(
            path,
            metadata_path,
            map_num,
            player_count,
            seed,
            scenario,
            maturity.starting_position_label,
            None,
            getattr(generated, "starting_scores_by_seat", ()),
            getattr(generated, "starting_development_by_seat", ()),
            **_optional_start_metadata(generated.game, marker_setup),
        )
        self._latest_descriptor = descriptor
        return descriptor
