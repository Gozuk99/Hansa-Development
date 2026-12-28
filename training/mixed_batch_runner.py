"""Internal runner for one fixed, isolated 250/250 experiment."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from game.action_groups import unmasked_action_groups
from game.game_runner import configure_simulation_rules
from training.balanced_curriculum import BalancedCurriculumRunner
from training.curriculum import CurriculumRunError, StateDescriptor, verify_completed_backup
from training.isolated_outputs import require_isolated_outputs
from training.mixed_batch_plan import (
    FRESH_GAMES,
    SAVED_PAIRS,
    SAVED_RANKS,
    _file_sha256,
    build_mixed_batch_plan,
    verify_mixed_plan_resume,
)
from training.practice_overlap import _FIXED_SUITE, verified_holdout
from training.practice_positions import (
    PRACTICE_ROOT,
    load_practice_position,
    message_neutral_position_key,
)
from training.tou_schedule import pause_training
from training.self_play import IncompleteGameError, InsufficientPracticeChoices, SelfPlayTrainer

_REPOSITORY = Path(__file__).resolve().parents[1]


def _isolated_pair(root, *, backup, evaluation, practice):
    root = Path(root).absolute()
    if root.resolve() == _REPOSITORY:
        raise ValueError("Keep the mixed experiment in a separate folder from default outputs")
    files = ("training_checkpoint.pth", "hansa_nn_model.pth", "results.csv")
    paths = tuple(
        root / name
        for name in (
            *files,
            "filter_shadow.csv",
            "states",
            "failures",
            "backups",
            "evaluation_records",
        )
    )
    read_only = [_REPOSITORY / "training_output", _FIXED_SUITE, evaluation, practice]
    if backup is not None:
        read_only.append(backup)
    require_isolated_outputs(
        (root, *paths),
        backup_root=_REPOSITORY / "training_output" / "backups",
        read_only_roots=read_only,
    )
    for name in files:
        if not (root / name).is_file():
            raise ValueError(
                f"Missing {name}; copy training_checkpoint.pth, hansa_nn_model.pth, and results.csv "
                "from the same verified completed backup into the separate experiment folder"
            )
    return root


def _attest_experiment(root, backup):
    backup = Path(backup).resolve()
    if root.resolve() == backup:
        raise ValueError("Use separate experiment copies, not the original completed backup")
    expected = verify_completed_backup(backup)
    for name, digest in (
        ("training_checkpoint.pth", "training_checkpoint_sha256"),
        ("hansa_nn_model.pth", "model_sha256"),
        ("results.csv", "results_sha256"),
    ):
        if _file_sha256(root / name) != expected[digest]:
            raise ValueError(f"Experiment {name} does not match the verified completed backup")
    return expected


def collect_saved_pair(trainer, game, *, seed, retry_limit):
    """Return one fully finished pair from one attempt; never update the model."""
    # The caller verified the original save identity before this in-memory
    # conversion. Rank identities and both collected games must use one rule set.
    configure_simulation_rules(game, explicit_bonus_end_turn=True, britannia_rules_version=1)
    legal = tuple(i for i, enabled in enumerate(game.ai_action_mask()) if enabled)
    identities = {
        choice: group for group in unmasked_action_groups(game, legal) for choice in group
    }
    reason = "unfinished game"
    for retry in range(retry_limit + 1):
        baseline = deepcopy(trainer.progress)
        accepted = False
        try:
            trajectories = []
            for rank in SAVED_RANKS:
                trainer.rng.seed(seed + retry)
                try:
                    arm = trainer.collect_game(
                        game, saved_practice_rank=rank, saved_practice_top_k=2
                    )
                except (IncompleteGameError, InsufficientPracticeChoices) as error:
                    reason = str(error)
                    break
                if not arm.completed or not arm.decisions or not arm.action_trace:
                    reason = arm.completion_reason
                    break
                trajectories.append(arm)
            if len(trajectories) == len(SAVED_RANKS):
                first_groups = {identities.get(arm.action_trace[0]) for arm in trajectories}
                if None in first_groups or len(first_groups) != len(SAVED_RANKS):
                    raise CurriculumRunError(
                        "Saved pair did not start with two distinct legal choices"
                    )
                accepted = True
                return tuple(trajectories), retry
        finally:
            if not accepted:
                trainer.progress = baseline
    raise CurriculumRunError(f"Saved pair could not finish both games: {reason}")


class MixedBatchRunner(BalancedCurriculumRunner):
    """Use verified copied run files, without changing ordinary runners or evaluation."""

    _supports_mixed_plan = True

    def __init__(
        self,
        config,
        *,
        experiment_root,
        positions,
        evaluation_suite_directory,
        completed_backup=None,
        practice_root=None,
        progress_callback=None,
        write_evaluation_records=True,
        stop_after_evaluation_callback=None,
    ):
        root = _isolated_pair(
            experiment_root,
            backup=completed_backup,
            evaluation=evaluation_suite_directory,
            practice=practice_root if practice_root is not None else PRACTICE_ROOT,
        )
        attestation = (
            _attest_experiment(root, completed_backup) if completed_backup is not None else None
        )
        trainer = SelfPlayTrainer.from_checkpoint(root / "training_checkpoint.pth")
        saved = trainer.curriculum_state or {}
        if saved.get("batch_complete") is not True or not saved.get("results_sha256"):
            raise ValueError("Restore the matching files from a completed batch")
        if config.training_games_per_batch != FRESH_GAMES + SAVED_PAIRS * len(SAVED_RANKS):
            raise ValueError("A mixed batch requires exactly 500 training games")
        if (
            not (root / "results.csv").is_file()
            or _file_sha256(root / "results.csv") != saved["results_sha256"]
        ):
            raise ValueError("Checkpoint and results CSV do not match; copy a completed batch")
        if attestation is None:
            if "mixed_plan_id" not in saved:
                raise ValueError(
                    "Supply the original completed backup when starting the experiment"
                )
            number = saved["batch_number"]
            attestation = _attest_experiment(root, root / "backups" / f"batch_{number:04d}")
        if attestation["batch_number"] != saved["batch_number"]:
            raise ValueError("Verified backup and checkpoint batch numbers do not match")
        self.practice_root = practice_root
        self.mixed_plan = build_mixed_batch_plan(
            positions,
            seed=config.seed,
            evaluation_suite=evaluation_suite_directory,
            practice_root=practice_root,
        )
        if ("mixed_plan_id" in saved) != ("mixed_origin_batch" in saved) or (
            "mixed_plan_id" in saved and not saved["mixed_plan_id"]
        ):
            raise ValueError("Mixed checkpoint is missing its original plan metadata")
        verify_mixed_plan_resume(self.mixed_plan, saved.get("mixed_plan_id"))
        self.mixed_origin_batch = saved.get("mixed_origin_batch", saved.get("batch_number", 0))
        if type(
            self.mixed_origin_batch
        ) is not int or not 0 <= self.mixed_origin_batch <= saved.get("batch_number", 0):
            raise ValueError("Mixed checkpoint has invalid starting batch metadata")
        self._mixed_fresh = ()
        super().__init__(
            trainer,
            config,
            checkpoint_path=root / "training_checkpoint.pth",
            csv_path=root / "results.csv",
            playable_model_path=root / "hansa_nn_model.pth",
            temporary_directory=root / "states",
            failure_directory=root / "failures",
            backup_directory=root / "backups",
            evaluation_record_directory=(
                root / "evaluation_records" if write_evaluation_records else None
            ),
            stop_after_evaluation_callback=stop_after_evaluation_callback,
            evaluation_suite_directory=evaluation_suite_directory,
            progress_callback=progress_callback,
        )

    def _curriculum_state(self, *, batch_complete=True):
        state = super()._curriculum_state(batch_complete=batch_complete)
        return dict(
            state,
            mixed_plan_id=self.mixed_plan.identity,
            mixed_origin_batch=self.mixed_origin_batch,
        )

    def _generate_state(self, stage, seed, directory, *, map_num=None, player_count=None):
        if self._mixed_fresh and map_num is None and player_count is None:
            board, seats = self._mixed_fresh[
                self.training_generation_number - self._mixed_generation_start
            ]
            if (board, seats, seed) in self.mixed_plan.holdout_origins:
                raise CurriculumRunError("Generated fresh start belongs to held-out evaluation")
            return super()._generate_state(
                stage, seed, directory, map_num=board, player_count=seats, fresh_only=True
            )
        return super()._generate_state(
            stage, seed, directory, map_num=map_num, player_count=player_count
        )

    def _collect_evaluation(self, stage, directory):
        held_out, identity = verified_holdout((self.evaluation_suite_directory,), pin_assets=True)
        if identity != self.mixed_plan.holdout_id or held_out != self.mixed_plan.holdout_origins:
            raise CurriculumRunError("The held-out evaluation suite changed during the experiment")
        return super()._collect_evaluation(stage, directory)

    def _collect_training(self, stage, directory):
        offset = self.batch_number - self.mixed_origin_batch - 1
        self._mixed_generation_start = self.training_generation_number
        self._mixed_fresh = self.mixed_plan.fresh_configurations(offset)
        try:
            rows, descriptors, unfinished = super()._collect_training(
                stage, directory, total_games=FRESH_GAMES
            )
        finally:
            self._mixed_fresh = ()
        saved_rows = []
        for index, position in enumerate(self.mixed_plan.starts, 1):
            pause_training()
            game, metadata = load_practice_position(position.path, root=self.practice_root)
            if (
                _file_sha256(position.path) != position.file_sha256
                or message_neutral_position_key(game) != position.position_key
            ):
                raise CurriculumRunError(f"Saved position changed: {position.path.name}")
            descriptor = StateDescriptor(
                position.path,
                None,
                position.map_num,
                position.player_count,
                position.setup_seed,
                scenario=metadata["stage"],
                starting_scores_by_seat=tuple(player.score for player in game.players),
            )
            self.trainer.config = replace(
                self.trainer.config, max_actions=self._training_action_limit(stage, descriptor)
            )
            seed = self.config.seed + 9_100_000_000 + offset * 1_000_003 + index * 1_009
            arms, retry = collect_saved_pair(
                self.trainer, game, seed=seed, retry_limit=self.config.retry_limit
            )
            loss = self.trainer.update_model(arms, curriculum_maturities=(metadata["stage"],) * 2)
            descriptors.append(descriptor)
            unfinished += retry
            for rank, arm in zip(SAVED_RANKS, arms):
                # Saved games count toward training, but never advance fresh rotation.
                self.game_number += 1
                self.report_game_number += 1
                row = self._trajectory_row(
                    arm,
                    descriptor,
                    stage,
                    "training",
                    retry,
                    loss,
                    self.report_game_number,
                    action_seed=seed + retry,
                )
                row["scenario"] = f"saved_pair_{index}_rank_{rank}"
                saved_rows.append(row)
            self._report(
                f"Used saved pair {index}/{len(self.mixed_plan.starts)}: both games finished"
            )
        self.trainer.save_checkpoint(
            self.checkpoint_path,
            [descriptor.path for descriptor in descriptors],
            curriculum_state=self._curriculum_state(batch_complete=False),
        )
        self.trainer.model.save_model(self.playable_model_path)
        self._append_csv(saved_rows)
        self._report(f"Used {len(rows)} fresh games and {len(saved_rows)} saved games")
        return [*rows, *saved_rows], descriptors, unfinished
