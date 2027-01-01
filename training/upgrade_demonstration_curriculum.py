"""Opt-in upgrade demonstration curriculum using the existing shared model."""

import hashlib
import json
from collections import defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from functools import lru_cache
from io import StringIO
from random import Random
from pathlib import Path

from game.persistence import save_game
from game.game_config import GameConfiguration, human_players
from game.green_city_rules import green_city_overflow
from training.balanced_state_generator import (
    BRITANNIA_END_TRAINING_SCORE_SPREAD,
    DEFAULT_PROJECTED_SCORE_SPREAD,
)
from training.balanced_curriculum import (
    BalancedCurriculumRunner,
    MATURITY_CYCLE,
    _PROFILE_BY_NAME,
    _optional_start_metadata,
    _select_fresh_optional_modules,
    bonus_marker_configuration,
    starting_bonus_marker_routes,
)
from training.curriculum import (
    CurriculumRunError,
    StateDescriptor,
    TrainingSetupIntegrityError,
    _validate_backup_artifacts,
)
from training.focused_plan import FOCUSED_SEED_WINDOW, focused_recovery_seed, focused_seed
from training.legacy_partial_recovery import validate_legacy_upgrade_partial
from training.practice_overlap import verified_holdout
from training.prepared_opening import prepare_opening
from training.targeted_state_generator import _development_total, StateGenerationError
from training.training_balance import CONFIGURATIONS, configuration_at
from training.upgrade_demonstrations import (
    UpgradeDemonstrationUnavailable,
    generate_upgrade_demonstration,
)

DEMONSTRATION_PROFILE = "upgrade_demo_v1"
DEMONSTRATION_CONTEXT_PROTOCOL = "productive-opponent-context-v1"
DEMONSTRATION_STAGES = ("fresh", "early", "mid", "late", "end")
DEMONSTRATION_ABILITIES = ("Actions", "Bank", "Book", "Privilege", "Keys")
_STRATA = tuple(
    (board, seats, stage, ability)
    for board, seats in CONFIGURATIONS
    for stage in DEMONSTRATION_STAGES
    for ability in DEMONSTRATION_ABILITIES
)
DEMONSTRATION_CYCLE_SIZE = len(_STRATA)
_APPROACHES = ("place", "move", "displace")
_DISPLACE_SHAPES = tuple(
    (attacker, defender) for attacker in ("square", "circle") for defender in ("square", "circle")
)


@dataclass(frozen=True)
class UpgradeDemonstrationSlot:
    index: int
    demonstration: bool
    map_num: int
    player_count: int
    stage: str | None = None
    ability: str | None = None
    approach: str | None = None
    attacker_shape: str | None = None
    defender_shape: str | None = None
    network_size: int | None = None
    dual_upgrade: bool = False


@lru_cache(maxsize=64)
def prepared_opening_schedule(seed, block, origin_index=0):
    """20 prepared Fresh ordinary slots per 50; ten forced and ten free.

    Every cell gets at least two prepared boards and one of each mode.
    Preserve the previous ordinary maturity counts exactly, swapping only
    where a cell otherwise has insufficient Fresh slots.
    """
    start = origin_index + block * 50
    rng = Random(seed + 823_317 + start * 1_000_003)
    maturities = []
    by_cell = defaultdict(list)
    for offset in range(50):
        index = start + offset
        maturity_block, within = divmod(index, len(MATURITY_CYCLE))
        profiles = list(MATURITY_CYCLE)
        Random(seed + 500_009 + maturity_block * 1_000_003).shuffle(profiles)
        maturities.append(profiles[within])
        by_cell[configuration_at(seed, index)].append(offset)
    cells = list(CONFIGURATIONS)
    rng.shuffle(cells)
    extra_cells = set(cells[:2])
    chosen_by_cell = {}
    for cell in cells:
        choices = by_cell[cell]
        rng.shuffle(choices)
        choices.sort(key=lambda offset: not maturities[offset].fresh)
        chosen_by_cell[cell] = choices[: 2 + int(cell in extra_cells)]
    chosen = {offset for offsets in chosen_by_cell.values() for offset in offsets}
    assert len(chosen) == 20
    unused_fresh = [
        i for i, maturity in enumerate(maturities) if maturity.fresh and i not in chosen
    ]
    rng.shuffle(unused_fresh)
    for offset in sorted(chosen):
        if not maturities[offset].fresh:
            replacement = unused_fresh.pop()
            maturities[offset], maturities[replacement] = (
                maturities[replacement],
                maturities[offset],
            )
    forced = set()
    for cell in cells:
        options = chosen_by_cell[cell]
        rng.shuffle(options)
        forced.add(options[0])
    forced.add(chosen_by_cell[cells[0]][1])
    return tuple(
        ("forced" if i in forced else "free" if i in chosen else None, maturity)
        for i, maturity in enumerate(maturities)
    )


def prepared_opening_mode(seed, ordinary_index, origin_index=0):
    block, offset = divmod(ordinary_index - origin_index, 50)
    return prepared_opening_schedule(seed, block, origin_index)[offset][0]


def prepared_opening_resume_origin(saved, ordinary_cursor, *, partial, batch_size):
    """A restarted partial batch begins a new complete scheduling block.

    Smaller smoke batches may retain the global schedule; a 500-game batch
    always starts aligned, even after a previous short run.
    """
    origin = saved.get("prepared_opening_origin_index", ordinary_cursor)
    if type(origin) is not int or not 0 <= origin <= ordinary_cursor:
        raise ValueError("Invalid prepared opening schedule origin")
    if partial or (batch_size == 500 and (ordinary_cursor - origin) % 50):
        return ordinary_cursor
    return origin


def upgrade_demonstration_slot(seed, completed_since_origin):
    if type(completed_since_origin) is not int or completed_since_origin < 0:
        raise ValueError("Upgrade demonstration cursor must be nonnegative")
    block, offset = divmod(completed_since_origin, 10)
    if offset == 9:
        board, seats = configuration_at(seed, block)
        return UpgradeDemonstrationSlot(block, False, board, seats)
    index = block * 9 + offset
    cycle, within = divmod(index, DEMONSTRATION_CYCLE_SIZE)
    indices = list(range(DEMONSTRATION_CYCLE_SIZE))
    Random(seed + 41_009 + cycle * 1_000_003).shuffle(indices)
    stratum = indices[within]
    board, seats, stage, ability = _STRATA[stratum]
    approach = _APPROACHES[(stratum + cycle) % len(_APPROACHES)]
    attacker, defender = None, None
    if approach == "displace":
        attacker, defender = _DISPLACE_SHAPES[(stratum // 3 + cycle // 3) % len(_DISPLACE_SHAPES)]
    cell, stage_index = divmod(stratum // len(DEMONSTRATION_ABILITIES), len(DEMONSTRATION_STAGES))
    network_size = None
    if ability == "Keys":
        # A genuine fresh/early board has a small network; balance sizes 2 and 3.
        if stage in ("fresh", "early"):
            occurrence = cycle * 18 + cell * 2 + stage_index
            size_block, size_offset = divmod(occurrence, 2)
            sizes = [2, 3]
            Random(seed + 83_011 + size_block * 1_000_003).shuffle(sizes)
        else:
            # Later stages use a 2–7 bell-shaped distribution, peaking at 4 and 5.
            occurrence = cycle * 27 + cell * 3 + stage_index - 2
            size_block, size_offset = divmod(occurrence, 20)
            sizes = [2] + [3] * 3 + [4] * 6 + [5] * 6 + [6] * 3 + [7]
            Random(seed + 93_011 + size_block * 1_000_003).shuffle(sizes)
        network_size = sizes[size_offset]
    # Forty-five of 450 demonstrations per 500-game batch present a second
    # real upgrade choice in a developed position. Rotate through mature cells.
    mature_ordinal = cell * 15 + (stage_index - 2) * 5 + stratum % 5
    phase = (seed + cycle // 2 + 3 * (cycle % 2)) % 6
    dual_upgrade = (
        stage_index >= 2
        and (mature_ordinal + phase) % 6 == 0
        and not (stage == "mid" and ability == "Keys" and network_size == 7)
    )
    return UpgradeDemonstrationSlot(
        index,
        True,
        board,
        seats,
        stage,
        ability,
        approach,
        attacker,
        defender,
        network_size,
        dual_upgrade,
    )


# Demo generation uses up to 48 attempts spaced by 8 * 1,000,003, with at most
# eight inner generation attempts per seed. Each one-billion-wide slice
# leaves ample space and stays within the final reserved retry window.
_DEMO_FALLBACK_SEED_STRIDE = 1_000_000_000


def _fallback_slots(slot):
    """Keep the lesson goal and stage; vary only how the route is completed."""
    yield slot  # First give the original lesson another independent seed range.
    approaches = [slot.approach, *[a for a in _APPROACHES if a != slot.approach]]
    for approach in approaches:
        shapes = _DISPLACE_SHAPES if approach == "displace" else ((None, None),)
        for attacker, defender in shapes:
            candidate = replace(
                slot,
                approach=approach,
                attacker_shape=attacker,
                defender_shape=defender,
            )
            if candidate != slot:
                yield candidate


def _generate_scheduled_demonstration(slot, setup_seed, *, allow_fallback):
    """Retry exhausted boards only; never suppress unexpected generator errors."""
    candidates = (slot,)
    if allow_fallback:
        candidates = (slot, *_fallback_slots(slot))
    for index, candidate in enumerate(candidates):
        seed = setup_seed + index * _DEMO_FALLBACK_SEED_STRIDE
        if seed + _DEMO_FALLBACK_SEED_STRIDE > setup_seed + FOCUSED_SEED_WINDOW:
            raise RuntimeError("Upgrade demonstration fallback exceeded reserved seed window")
        try:
            with redirect_stdout(StringIO()):
                demo = generate_upgrade_demonstration(
                    candidate.map_num,
                    candidate.player_count,
                    seed,
                    candidate.stage,
                    candidate.ability,
                    candidate.approach,
                    attacker_shape=candidate.attacker_shape,
                    defender_shape=candidate.defender_shape,
                    maturity_profile=_PROFILE_BY_NAME[candidate.stage],
                    network_size=candidate.network_size,
                    dual_upgrade=candidate.dual_upgrade,
                    extended_setup=True,
                    projected_score_spread=(
                        BRITANNIA_END_TRAINING_SCORE_SPREAD
                        if candidate.map_num == 3
                        and candidate.stage == "end"
                        and candidate.network_size is None
                        else DEFAULT_PROJECTED_SCORE_SPREAD
                    ),
                )
        except UpgradeDemonstrationUnavailable:
            if index == len(candidates) - 1:
                raise
            continue
        return candidate, demo, seed


def demonstration_resume_origin(
    saved, generation_number, holdout_id, policy, *, verified_legacy=False
):
    if type(generation_number) is not int or generation_number < 0:
        raise ValueError("Upgrade demonstration generation cursor is invalid")
    keys = {
        "upgrade_demonstration_profile",
        "upgrade_demonstration_origin_generation",
        "upgrade_demonstration_holdout_id",
        "upgrade_demonstration_policy",
    }
    present = keys & saved.keys()
    if not present:
        return generation_number
    if present != keys:
        raise ValueError("Upgrade demonstration checkpoint metadata is incomplete")
    origin = saved["upgrade_demonstration_origin_generation"]
    offset = saved.get("upgrade_demonstration_resume_offset", 0)
    if (
        type(origin) is not int
        or not 0 <= origin <= generation_number
        or type(offset) is not int
        or not 0 <= offset < 10
        or (
            (generation_number - origin) % 10 != offset
            and not verified_legacy
            and not (
                saved.get("batch_complete") is False
                and saved.get("upgrade_demonstration_partial_version") == 1
                and saved.get("results_sha256")
            )
        )
    ):
        raise ValueError(
            "Upgrade demonstration checkpoint must resume at a complete curriculum batch"
        )
    if (
        saved["upgrade_demonstration_profile"] != DEMONSTRATION_PROFILE
        or saved["upgrade_demonstration_holdout_id"] != holdout_id
        or saved["upgrade_demonstration_policy"] != policy
    ):
        raise ValueError("Upgrade demonstration schedule, policy or holdout changed")
    return origin


def _policy_identity(trainer_config, config):
    return {
        "full_income_square_green_city": trainer_config.full_income_square_green_city,
        "disable_move_action": trainer_config.disable_move_action,
        "move_general_stock_threshold": trainer_config.move_general_stock_threshold,
        "curriculum_seed": config.seed,
        "retry_limit": config.retry_limit,
    }


def summarize_upgrade_rankings(rows):
    """Average meaningful choices per game, then per comparable board/lesson group."""
    totals = defaultdict(list)
    for row in rows:
        if (
            not row.get("upgrade_demonstration_rankings")
            or not row.get("run", "").startswith("training_")
            or "upgrade_demo_" not in (row.get("scenario") or "")
        ):
            continue
        scenario = (row.get("scenario") or "").split("upgrade_demo_", 1)[-1]
        ability = scenario.split("_", 1)[0]
        stage = row["run"].removeprefix("training_").removesuffix("_zero_epsilon")
        games = defaultdict(list)
        for ranking in json.loads(row["upgrade_demonstration_rankings"]):
            count = ranking["legal_group_count"]
            rank = ranking["model_rank"]
            if (
                count <= 1
                or not 1 <= rank <= count
                or ranking.get("route_planned")
                or ranking.get("adaptive_goal_source")
            ):
                continue  # Only a genuine ranked lesson with alternatives measures Q preference.
            metrics = (
                100 * (count - rank) / (count - 1),
                100 * (rank == 1),
                100 * ranking["top_k_eligible"],
            )
            games[ranking["action_category"]].append(metrics)
            if ranking.get("is_goal_claim"):
                games["goal_claim"].append(metrics)
        for category, scores in games.items():
            key = f"{ability}|{category}|{row['map']}|{row['player_count']}|{stage}"
            totals[key].append([sum(column) / len(column) for column in zip(*scores, strict=True)])
    return {
        key: [sum(column) / len(column) for column in zip(*games, strict=True)]
        for key, games in totals.items()
    }


def upgrade_ranking_summary_lines(previous, current):
    """Plain-language trends on matching groups, not changes in overall playing strength."""
    categories = (
        ("Place", "place"),
        ("Displace", "displace"),
        ("Start Move", "move"),
        ("Move pickup", "move_pickup"),
        ("Move placement", "move_placement"),
        ("Claim", "claim"),
    )
    comparisons = [
        (name, lambda key, cat=category: key.split("|")[1] == cat) for name, category in categories
    ]
    comparisons += [
        (
            f"{ability} upgrade Claim",
            lambda key, ab=ability.lower(): key.split("|")[:2] == [ab, "goal_claim"],
        )
        for ability in DEMONSTRATION_ABILITIES
    ]
    for label, matches in comparisons:
        keys = [key for key in current if matches(key) and (not previous or key in previous)]
        if not keys:
            continue

        def means(summary):
            return [sum(summary[key][i] for key in keys) / len(keys) for i in range(3)]

        new = means(current)
        if not previous:
            yield f"{label}: baseline; ranks above {new[0]:.1f}% of alternatives; first choice {new[1]:.1f}%; Top-K {new[2]:.1f}%"
            continue
        old = means(previous)
        delta = new[0] - old[0]
        # Require a clear direction instead of labelling small or conflicting changes as gains.
        result = "unchanged or mixed"
        if delta >= 2 and new[1] >= old[1] - 2:
            result = "improved"
        elif delta <= -2 and new[1] <= old[1] + 2:
            result = "worse"
        yield (
            f"{label}: {result}; ranks above {old[0]:.1f}% → {new[0]:.1f}% of alternatives; "
            f"first choice {old[1]:.1f}% → {new[1]:.1f}%; Top-K {old[2]:.1f}% → {new[2]:.1f}% ({len(keys)} matched groups)"
        )


def dual_upgrade_summary_lines(rows):
    """Show the AI's preference before the force and its next free choice separately."""
    pair_counts = defaultdict(lambda: [0, 0, 0, 0, 0])
    for row in rows:
        scenario = row.get("scenario") or ""
        if "_dual_" not in scenario or not row.get("upgrade_demonstration_rankings"):
            continue
        primary = scenario.split("upgrade_demo_", 1)[-1].split("_", 1)[0].capitalize()
        for goal in json.loads(row["upgrade_demonstration_rankings"]):
            if (
                not goal.get("is_goal_claim")
                or goal.get("route_planned")
                or goal.get("adaptive_goal_source")
            ):
                continue
            alternate = next(
                (
                    claim
                    for claim in goal.get("other_upgrade_claims", ())
                    if claim["is_planned_secondary"]
                ),
                None,
            )
            if alternate is None:
                continue
            pair = tuple(sorted((primary, alternate["ability"])))
            counts = pair_counts[pair]
            gap = alternate["q_gap_from_goal"]
            if gap == 0:
                counts[2] += 1
            else:
                preferred = alternate["ability"] if gap > 0 else primary
                counts[pair.index(preferred)] += 1
            chose = goal.get("planned_secondary_chosen_next")
            if chose is not None:
                counts[3] += int(chose)
                counts[4] += 1
    for (first, second), counts in sorted(pair_counts.items()):
        a, b, ties, chosen, opportunities = counts
        yield (
            f"{first} vs {second}: AI preferred {first} {a} times, {second} {b} times, tied {ties}; "
            f"took the other upgrade next on its own {chosen}/{opportunities} eligible decisions"
        )


class UpgradeDemonstrationCurriculumRunner(BalancedCurriculumRunner):
    """Continue completed weights with a 90/10 upgrade demonstration mix."""

    _supports_focused_profile = True
    _supports_verified_partial_restart = True

    def __init__(self, trainer, config, *args, **kwargs):
        saved = trainer.curriculum_state or {}
        if config.training_games_per_batch <= 0 or config.training_games_per_batch % 10:
            raise ValueError(
                "Upgrade demonstration requires a positive multiple of 10 training games per batch"
            )
        if (
            config.opening_upgrade_bonus
            or trainer.config.opening_placement_preference
            or trainer.config.learn_avoidable_move_undos
            or "mixed_plan_id" in saved
        ):
            raise ValueError(
                "Keep upgrade demonstration separate from opening, undo and mixed experiments"
            )
        partial = saved.get("batch_complete") is False
        # The same seed can produce a different board or scripted prefix when
        # generation behavior changes. Preserve completed history and schedule,
        # but never mix an old partial curriculum with a different generator.
        if (
            partial
            and saved.get("upgrade_demonstration_context_protocol")
            != DEMONSTRATION_CONTEXT_PROTOCOL
        ):
            raise ValueError(
                "Upgrade demonstration generator changed; restore a verified completed batch"
            )
        legacy = partial and "results_sha256" not in saved
        legacy_evidence = None
        if legacy:
            holdout_directory = kwargs.get(
                "evaluation_suite_directory", "training_data/generated/evaluation"
            )
            _, expected_holdout = verified_holdout((Path(holdout_directory),), pin_assets=True)
            legacy_evidence = validate_legacy_upgrade_partial(
                trainer,
                config,
                checkpoint_path=kwargs["checkpoint_path"],
                playable_model_path=kwargs["playable_model_path"],
                csv_path=kwargs["csv_path"],
                backup_directory=kwargs.get("backup_directory", "training_output/backups"),
                temporary_directory=kwargs.get(
                    "temporary_directory", "training_output/curriculum/states"
                ),
                expected_holdout=expected_holdout,
                expected_policy=_policy_identity(trainer.config, config),
            )
        if not legacy and (
            not saved.get("results_sha256")
            or (partial and saved.get("upgrade_demonstration_partial_version") != 1)
            or (not partial and saved.get("batch_complete") is not True)
        ):
            raise ValueError("Restore a verified completed batch before upgrade demonstration")
        super().__init__(trainer, config, *args, **kwargs)
        if legacy:
            self._start_new_results_csv = True
            self.report_game_number = self.game_number
            self.report_batch_number = self.batch_number
        self.legacy_partial_evidence = legacy_evidence or saved.get(
            "upgrade_demonstration_legacy_recovery"
        )
        self._preserve_legacy_partial = legacy
        if partial and not self.playable_model_path.is_file():
            raise ValueError("Missing the partial checkpoint's playable model")
        disk_state = _validate_backup_artifacts(
            self.checkpoint_path, self.playable_model_path, compare_playable=True
        )
        if partial and not legacy:
            report_game = saved.get("partial_report_game_number")
            report_batch = saved.get("partial_report_batch_number")
            if (
                disk_state != saved
                or saved.get("upgrade_demonstration_profile") != DEMONSTRATION_PROFILE
                or type(report_game) is not int
                or report_game <= 0
                or type(report_batch) is not int
                or report_batch <= 0
                or (
                    not self._start_new_results_csv
                    and (
                        report_game != self.report_game_number
                        or report_batch != self.report_batch_number
                    )
                )
            ):
                raise ValueError(
                    "Upgrade demonstration partial checkpoint does not match saved results"
                )
            if self._start_new_results_csv:
                self.report_game_number = report_game
                self.report_batch_number = report_batch
        self._results_hasher = None
        self._results_stat = None
        if self.csv_path.is_file():
            self._results_stat = self._file_identity(self.csv_path.stat())
            self._results_hasher = hashlib.sha256()
            with self.csv_path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    self._results_hasher.update(block)
            if (
                self._results_stat != self._file_identity(self.csv_path.stat())
                or self._results_hasher.hexdigest() != saved["results_sha256"]
            ):
                raise ValueError("Results CSV changed while opening upgrade demonstration")
        self.demonstration_holdout_origins, self.demonstration_holdout_id = verified_holdout(
            (self.evaluation_suite_directory,), pin_assets=True
        )
        if saved.get("focused_holdout_id") not in (None, self.demonstration_holdout_id):
            raise ValueError("Changing curriculum must not change held-out evaluation")
        self.demonstration_rank_summary = saved.get("upgrade_demonstration_rank_summary", {})
        self.demonstration_origin_generation = demonstration_resume_origin(
            saved,
            self.training_generation_number,
            self.demonstration_holdout_id,
            _policy_identity(trainer.config, config),
            verified_legacy=legacy,
        )
        self.demonstration_resume_offset = (
            self.training_generation_number - self.demonstration_origin_generation
        ) % 10
        # Anchor the new 500-game mix to the first newly scheduled ordinary
        # slot, rather than historical demonstration origin. This preserves
        # exact 20/500 even for a legacy nonzero resume offset.
        ordinary_cursor = (
            self.training_generation_number - self.demonstration_origin_generation
        ) // 10
        self.prepared_opening_origin_index = prepared_opening_resume_origin(
            saved,
            ordinary_cursor,
            partial=partial,
            batch_size=config.training_games_per_batch,
        )
        if partial:
            self._report(
                f"Continuing from saved training weights; batch {self.report_batch_number} "
                "was interrupted before evaluation. Starting a new batch."
            )

    def run(self):
        if self._preserve_legacy_partial:
            self._preserve_legacy_backup()
        return super().run()

    def _current_slot(self):
        return upgrade_demonstration_slot(
            self.config.seed,
            self.training_generation_number - self.demonstration_origin_generation,
        )

    def _configuration_for_game(self):
        slot = self._current_slot()
        return slot.map_num, slot.player_count

    def _maturity_for_game(self, generation_number=None):
        if generation_number is None:
            slot = self._current_slot()
            generation_number = slot.index
            if not slot.demonstration:
                origin = self.prepared_opening_origin_index
                block, offset = divmod(slot.index - origin, 50)
                return prepared_opening_schedule(self.config.seed, block, origin)[offset][1]
        return super()._maturity_for_game(generation_number)

    def _move_continuation_spec(self, maturity, generation_number=None):
        if generation_number is None:
            generation_number = self._current_slot().index
        return super()._move_continuation_spec(maturity, generation_number)

    def _curriculum_state(self, *, batch_complete=True):
        state = {
            **super()._curriculum_state(batch_complete=batch_complete),
            "upgrade_demonstration_profile": DEMONSTRATION_PROFILE,
            "upgrade_demonstration_context_protocol": DEMONSTRATION_CONTEXT_PROTOCOL,
            "upgrade_demonstration_origin_generation": self.demonstration_origin_generation,
            "upgrade_demonstration_holdout_id": self.demonstration_holdout_id,
            "upgrade_demonstration_rank_summary": self.demonstration_rank_summary,
            "upgrade_demonstration_policy": _policy_identity(self.trainer.config, self.config),
            "upgrade_demonstration_resume_offset": self.demonstration_resume_offset,
            "prepared_opening_origin_index": self.prepared_opening_origin_index,
        }
        if self.legacy_partial_evidence is not None:
            state["upgrade_demonstration_legacy_recovery"] = self.legacy_partial_evidence
        if not batch_complete:
            state.update(
                upgrade_demonstration_partial_version=1,
                partial_report_game_number=self.report_game_number,
                partial_report_batch_number=self.report_batch_number,
                results_sha256=self._results_hasher.hexdigest(),
            )
        return state

    @staticmethod
    def _file_identity(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def _append_csv(self, rows):
        # Hash only new bytes at each ordinary training save; rehash on a schema
        # migration. A changed/truncated log is never silently rebound.
        before = self.csv_path.stat() if self.csv_path.exists() else None
        if self._results_stat is not None and (
            before is None or self._file_identity(before) != self._results_stat
        ):
            raise ValueError("Results CSV changed during upgrade demonstration")
        replaced = super()._append_csv(rows)
        offset = 0
        if self._results_hasher is None or replaced:
            self._results_hasher = hashlib.sha256()
        else:
            offset = before.st_size
        after = self._file_identity(self.csv_path.stat())
        with self.csv_path.open("rb") as source:
            source.seek(offset)
            for block in iter(lambda: source.read(1024 * 1024), b""):
                self._results_hasher.update(block)
        if self._file_identity(self.csv_path.stat()) != after:
            raise ValueError("Results CSV changed while saving upgrade demonstration")
        self._results_stat = after

    def _verify_origin(self, map_num, player_count, seed, setup_seed):
        if type(seed) is not int or not setup_seed <= seed < setup_seed + FOCUSED_SEED_WINDOW:
            raise TrainingSetupIntegrityError("Generator escaped its reserved setup seed window")
        if (map_num, player_count, seed) in self.demonstration_holdout_origins:
            raise TrainingSetupIntegrityError(
                "Generated starting position belongs to held-out evaluation"
            )

    def _ordinary_emergency_state(self, stage, directory, slot, setup_seed, *, reason=None):
        # A fresh game has no targeted generation constraints, but still uses
        # the same map/player cell and a distinct seed within this retry window.
        seed = setup_seed + FOCUSED_SEED_WINDOW - _DEMO_FALLBACK_SEED_STRIDE
        descriptor = super()._generate_state(stage, seed, directory, fresh_only=True)
        if (
            (descriptor.map_num, descriptor.player_count) != (slot.map_num, slot.player_count)
            or descriptor.seed != seed
            or descriptor.scenario != "fresh"
            or descriptor.upgrade_demonstration_actions
        ):
            raise TrainingSetupIntegrityError(
                "Emergency Fresh setup does not match its ordinary game"
            )
        self._verify_origin(descriptor.map_num, descriptor.player_count, seed, setup_seed)
        mode = (
            None
            if slot.demonstration
            else prepared_opening_mode(
                self.config.seed, slot.index, self.prepared_opening_origin_index
            )
        )
        if mode is not None:
            descriptor = replace(descriptor, scenario=f"fresh+prepared_opening_{mode}_fallback")
            self._latest_descriptor = descriptor
            self._report(
                f"Training Setup recovered: prepared opening {mode} exhausted for map "
                f"{slot.map_num}/{slot.player_count}; playing ordinary Fresh instead "
                "(not counted as a completed prepared lesson)"
            )
        else:
            if reason is None:
                reason = f"no legal {slot.stage} {slot.ability} demonstration"
            self._report(
                f"Training Setup recovered: {reason} for map {slot.map_num}/{slot.player_count}; "
                "playing an ordinary Fresh game instead (no demonstration)"
            )
        return descriptor

    def _generate_state(
        self,
        stage,
        seed,
        directory,
        *,
        map_num=None,
        player_count=None,
        fresh_only=False,
    ):
        if map_num is not None or player_count is not None:
            return super()._generate_state(
                stage,
                seed,
                directory,
                map_num=map_num,
                player_count=player_count,
                fresh_only=fresh_only,
            )
        slot = self._current_slot()
        retry = seed - (self.config.seed + self.game_number * 10_007)
        setup_seed = self._training_attempt_setup_seed(seed, retry)
        return self._generate_slot_state(
            stage,
            directory,
            slot,
            setup_seed,
            allow_fallback=retry == self.config.retry_limit,
            fresh_only=fresh_only,
        )

    def _training_attempt_setup_seed(self, seed, retry_count):
        if retry_count <= self.config.retry_limit:
            return focused_seed(
                self.training_generation_number, retry_count, self.config.retry_limit
            )
        return focused_recovery_seed(
            self.training_generation_number, retry_count, self.config.retry_limit
        )

    def _generate_recovery_state(self, stage, seed, directory, retry_count):
        group_size = self.config.retry_limit + 1
        if retry_count < group_size:
            raise ValueError("Recovery attempts must follow the original retry group")
        slot = self._current_slot()
        setup_seed = self._training_attempt_setup_seed(seed, retry_count)
        if retry_count >= 2 * group_size:
            return self._ordinary_emergency_state(
                stage,
                directory,
                slot,
                setup_seed,
                reason="scheduled board or gameplay attempts exhausted",
            )
        return self._generate_slot_state(
            stage,
            directory,
            slot,
            setup_seed,
            allow_fallback=retry_count == 2 * group_size - 1,
        )

    def _generate_prepared_opening(self, slot, seed, directory, mode):
        rng = Random(seed)
        use_missions, use_favour, marker_setup = _select_fresh_optional_modules(rng, slot.map_num)
        use_promos, promo_mode, promo_markers = bonus_marker_configuration(marker_setup, seed)
        game = GameConfiguration(
            map_num=slot.map_num,
            player_count=slot.player_count,
            player_controls=human_players(slot.player_count),
            use_mission_cards=use_missions,
            use_emperors_favour=use_favour,
            use_promo_markers=use_promos,
            promo_marker_mode=promo_mode,
            promo_markers=promo_markers,
            randomize_starting_bonus_marker_locations=True,
            seed=seed,
        ).create_game()
        self._latest_descriptor = StateDescriptor(
            Path(directory) / f"pending-{seed}.hansa",
            None,
            slot.map_num,
            slot.player_count,
            seed,
            scenario=f"fresh+prepared_opening_{mode}",
            starting_position="fresh",
        )
        with redirect_stdout(StringIO()):
            goals = prepare_opening(game)
        self._verify_origin(slot.map_num, slot.player_count, game.seed, seed)
        path = save_game(game, directory / f"prepared-opening-{mode}-{seed}.hansa")
        descriptor = StateDescriptor(
            path,
            None,
            slot.map_num,
            slot.player_count,
            seed,
            scenario=f"fresh+prepared_opening_{mode}",
            starting_position="fresh",
            starting_scores_by_seat=tuple(p.score for p in game.players),
            starting_development_by_seat=tuple(0 for _ in game.players),
            prepared_opening_goals=goals,
            prepared_opening_force=mode == "forced",
            **_optional_start_metadata(game, marker_setup),
        )
        self._latest_descriptor = descriptor
        return descriptor

    def _generate_slot_state(
        self, stage, directory, slot, setup_seed, *, allow_fallback, fresh_only=False
    ):
        if not slot.demonstration:
            mode = prepared_opening_mode(
                self.config.seed, slot.index, self.prepared_opening_origin_index
            )
            if mode is not None and not fresh_only:
                return self._generate_prepared_opening(slot, setup_seed, directory, mode)
            descriptor = super()._generate_state(
                stage, setup_seed, directory, fresh_only=fresh_only
            )
            if (descriptor.map_num, descriptor.player_count) != (slot.map_num, slot.player_count):
                raise TrainingSetupIntegrityError(
                    "Ordinary generated board does not match its scheduled map/player cell"
                )
            actual_seed = descriptor.seed
            if descriptor.metadata_path is not None:
                actual_seed = json.loads(descriptor.metadata_path.read_text())["attempt_seed"]
            self._verify_origin(
                descriptor.map_num, descriptor.player_count, actual_seed, setup_seed
            )
            if mode is not None and fresh_only:
                descriptor = replace(descriptor, scenario=f"fresh+prepared_opening_{mode}_fallback")
                self._latest_descriptor = descriptor
                self._report(
                    f"Prepared opening {mode} recovered as ordinary Fresh (no prepared lesson)"
                )
            return descriptor
        original_slot = slot
        # Report the attempted lesson even when generation fails before a board exists.
        self._latest_descriptor = StateDescriptor(
            Path(directory) / f"pending-{setup_seed}.hansa",
            None,
            slot.map_num,
            slot.player_count,
            setup_seed,
            scenario=f"{slot.stage}+upgrade_demo_{slot.ability.lower()}_{slot.approach}",
            starting_position=slot.stage,
        )
        try:
            slot, demo, actual_setup_seed = _generate_scheduled_demonstration(
                slot, setup_seed, allow_fallback=allow_fallback
            )
        except UpgradeDemonstrationUnavailable:
            if not allow_fallback:
                raise
            return self._ordinary_emergency_state(stage, directory, original_slot, setup_seed)
        if actual_setup_seed != setup_seed:
            original = original_slot.approach
            if original_slot.approach == "displace":
                original += f"/{original_slot.attacker_shape}/{original_slot.defender_shape}"
            actual = slot.approach
            if slot.approach == "displace":
                actual += f"/{slot.attacker_shape}/{slot.defender_shape}"
            self._report(
                f"Training Setup recovered: {slot.stage} {slot.ability} map "
                f"{slot.map_num}/{slot.player_count}; {original} → {actual}"
            )
        game = demo.start_game
        if green_city_overflow(game):
            raise StateGenerationError("Generated board exceeds the ten-office green-city limit")
        if (
            game.map_num,
            len(game.players),
            demo.stage,
            demo.ability,
            demo.approach,
        ) != (
            slot.map_num,
            slot.player_count,
            slot.stage,
            slot.ability,
            slot.approach,
        ):
            raise TrainingSetupIntegrityError(
                "Upgrade demonstration does not match its scheduled lesson"
            )
        self._verify_origin(game.map_num, len(game.players), game.seed, setup_seed)
        if not actual_setup_seed <= game.seed < actual_setup_seed + _DEMO_FALLBACK_SEED_STRIDE:
            raise TrainingSetupIntegrityError(
                "Generator escaped its reserved demonstration seed slice"
            )
        label = f"{slot.stage}+upgrade_demo_{slot.ability.lower()}_{slot.approach}"
        if slot.approach == "displace":
            label += f"_{slot.attacker_shape}_{slot.defender_shape}"
        if slot.network_size is not None:
            if demo.network_size != slot.network_size:
                raise TrainingSetupIntegrityError(
                    "Keys demonstration network size does not match its lesson"
                )
            label += f"_network{demo.network_size}"
        secondary = (
            demo.secondary_ability,
            demo.secondary_route_slot,
            demo.secondary_action_index,
        )
        if slot.dual_upgrade:
            if (
                demo.secondary_ability not in DEMONSTRATION_ABILITIES
                or demo.secondary_ability == slot.ability
                or type(demo.secondary_route_slot) is not int
                or demo.secondary_route_slot == demo.route_slot
                or type(demo.secondary_action_index) is not int
            ):
                raise TrainingSetupIntegrityError(
                    "Dual demonstration must prove a different second upgrade"
                )
            label += f"_dual_{demo.secondary_ability.lower()}"
        elif any(value is not None for value in secondary):
            raise TrainingSetupIntegrityError("Unexpected dual upgrade in a single-goal lesson")
        path = save_game(game, directory / f"upgrade-demo-{game.seed}.hansa")
        descriptor = StateDescriptor(
            path,
            None,
            game.map_num,
            len(game.players),
            game.seed,
            scenario=label,
            starting_position=slot.stage,
            starting_scores_by_seat=tuple(p.score for p in game.players),
            starting_development_by_seat=tuple(_development_total(game, p) for p in game.players),
            mission_cards_enabled=game.use_mission_cards,
            emperors_favour_enabled=game.use_emperors_favour,
            emperors_favour_tiles=tuple(game.tile_pool),
            bonus_marker_supply_mode="standard",
            bonus_marker_draw_supply=tuple(game.selected_map.bonus_marker_pool),
            starting_bonus_marker_routes=starting_bonus_marker_routes(game),
            upgrade_demonstration_actions=demo.collector_actions,
            upgrade_demonstration_secondary=secondary if slot.dual_upgrade else None,
            upgrade_demonstration_goal=(
                demo.actor_index,
                demo.ability,
                demo.track_before,
                demo.track_after,
            ),
        )
        self._latest_descriptor = descriptor
        return descriptor

    def _collect_training(self, stage, directory, *, total_games=None):
        rows, descriptors, unfinished = super()._collect_training(
            stage, directory, total_games=total_games
        )
        summary = summarize_upgrade_rankings(rows)
        self._report("Upgrade demonstration progress (taught choices before each game learns):")
        for line in upgrade_ranking_summary_lines(self.demonstration_rank_summary, summary):
            self._report(line)
        self.demonstration_rank_summary = summary
        for line in dual_upgrade_summary_lines(rows):
            self._report(line)
        return rows, descriptors, unfinished

    def _collect_evaluation(self, stage, directory):
        origins, identity = verified_holdout((self.evaluation_suite_directory,), pin_assets=True)
        if (
            origins != self.demonstration_holdout_origins
            or identity != self.demonstration_holdout_id
        ):
            raise CurriculumRunError("Held-out evaluation changed during upgrade demonstration")
        return super()._collect_evaluation(stage, directory)
