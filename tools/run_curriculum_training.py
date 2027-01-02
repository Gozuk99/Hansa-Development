"""Run local curriculum generation, self-play training, evaluation, and logging."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
import tempfile
import traceback
from dataclasses import replace
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.ai_model import HansaNN  # noqa: E402
from ai.owner_input import EXPANDED, SCALAR  # noqa: E402
from ai.hidden_width import NARROW, WIDE  # noqa: E402
from training.owner_input_trial import (
    POST_SYMMETRY_TRIAL_NAME,
    TRIAL_NAME,
    WIDE_TRIAL_NAME,
    prepare_trial,
    verify_current_wide,
)  # noqa: E402
from ai.post_symmetry import CANONICAL_POSTS, NATIVE_POSTS  # noqa: E402
from ai.slot_alignment import activate_training_model_layout  # noqa: E402
from training.balanced_curriculum import BalancedCurriculumRunner  # noqa: E402
from training.curriculum import (  # noqa: E402
    DEFAULT_ZERO_EPSILON_TRAINING_FRACTIONS,
    CurriculumConfig,
    CurriculumRunError,
    PromotionCriteria,
    _validate_backup_artifacts,
    verify_completed_backup,
)
from training.focused_curriculum import FocusedCurriculumRunner  # noqa: E402
from training.focused_plan import FOCUSED_BATCH_SIZE  # noqa: E402
from training.upgrade_demonstration_curriculum import UpgradeDemonstrationCurriculumRunner  # noqa: E402
from training.isolated_outputs import is_linked, require_isolated_outputs  # noqa: E402
from training.mixed_batch_runner import MixedBatchRunner  # noqa: E402
from training.opening_upgrade import MAX_OPENING_UPGRADE_BONUS  # noqa: E402
from training.practice_positions import PRACTICE_ROOT  # noqa: E402
from training.self_play import SelfPlayTrainer, TrainingConfig  # noqa: E402
from training.tou_schedule import (  # noqa: E402
    TrainingSchedule,
    current_schedule,
    use_training_schedule,
)

DEFAULT_DIRECTORY = ROOT / "training_output/curriculum"
DEFAULT_CHECKPOINT = DEFAULT_DIRECTORY / "training_checkpoint.pth"
DEFAULT_PLAYABLE_MODEL = ROOT / "hansa_nn_model.pth"
DEFAULT_CSV = DEFAULT_DIRECTORY / "results.csv"
DEFAULT_EVALUATION_SUITE = ROOT / "training_data/generated/evaluation"


class _TrainingRunLog:
    """Best-effort durable progress, independent of the terminal."""

    def __init__(self, directory):
        self.directory = directory
        self.output = None
        self.console_enabled = True
        self.console_stream = sys.stdout

    def _console(self, message):
        if self.console_enabled:
            try:
                print(message, flush=True, file=self.console_stream)
            except (OSError, ValueError):
                # The host can close its output stream while training is healthy.
                self.console_enabled = False

    def _close(self):
        output, self.output = self.output, None
        if output is not None:
            try:
                output.close()
            except (OSError, ValueError):
                pass

    def _write(self, message):
        if self.output is not None:
            try:
                self.output.write(message + "\n")
                self.output.flush()
            except (OSError, ValueError) as error:
                self._close()
                self._console(f"Could not save training run log: {error}")

    def __call__(self, message):
        self._write(message)
        self._console(message)

    def __enter__(self):
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
            self.output = tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix=f"run_{timestamp}_",
                suffix=".log",
                dir=self.directory,
                delete=False,
            )
        except OSError as error:
            self._console(f"Could not open training run log: {error}")
        self(f"Training run started: {datetime.now(UTC).isoformat()}")
        if self.output is not None:
            self._console(f"Training log: {self.output.name}")
        return self

    def __exit__(self, error_type, error, tb):
        try:
            if error is None:
                self._write(f"Training run exited normally: {datetime.now(UTC).isoformat()}")
            else:
                self._write(
                    "Training run aborted:\n"
                    + "".join(traceback.format_exception(error_type, error, tb))
                )
        except Exception:
            # Failure reporting itself must not replace the underlying error.
            pass
        finally:
            self._close()


def training_schedule(disabled):
    if disabled or sys.platform != "win32":
        return None
    return TrainingSchedule()


def sleep_computer():
    """Request Windows system sleep without requesting hibernation or shutdown."""
    if sys.platform != "win32":
        raise RuntimeError("Scheduled training sleep is supported only on Windows")
    set_suspend_state = ctypes.WinDLL("PowrProf.dll", use_last_error=True).SetSuspendState
    set_suspend_state.argtypes = (ctypes.c_bool, ctypes.c_bool, ctypes.c_bool)
    set_suspend_state.restype = ctypes.c_bool
    if not set_suspend_state(False, False, False):
        raise ctypes.WinError(ctypes.get_last_error())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
        help="Learning games per batch before the complete evaluation suite",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Number of learning-and-evaluation batches to run",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="Completed learning games between model/checkpoint/CSV saves",
    )
    parser.add_argument("--retry-limit", type=int, default=5)
    parser.add_argument("--seed", type=int, default=124)
    parser.add_argument(
        "--opening-upgrade-bonus",
        type=int,
        choices=range(MAX_OPENING_UPGRADE_BONUS + 1),
        default=0,
        metavar="0–25",
        help="Extra winner-only credit for a first early route upgrade (default 0)",
    )
    parser.add_argument(
        "--learn-opening-placement",
        action="store_true",
        help="On an isolated checkpoint copy, teach first-action placements to outrank Income",
    )
    parser.add_argument(
        "--opening-backup",
        type=Path,
        help="Original completed backup folder for verifying a new opening experiment copy",
    )
    parser.add_argument(
        "--learn-avoidable-move-undos",
        action="store_true",
        help=(
            "On an isolated checkpoint copy, teach against an exact undo "
            "when a legal Place completes a route"
        ),
    )
    parser.add_argument(
        "--undo-backup",
        type=Path,
        help="Original completed backup for verifying a new undo-learning experiment copy",
    )
    parser.add_argument(
        "--focused-curriculum",
        action="store_true",
        help=(
            "Train on 250 normal and 250 freshly generated focused positions per batch "
            "(requires --iterations 500)"
        ),
    )
    parser.add_argument(
        "--upgrade-demonstration",
        action="store_true",
        help="90 percent demonstrated upgrade games followed by normal AI play, 10 percent ordinary games; same checkpoint",
    )
    parser.add_argument(
        "--focused-backup",
        type=Path,
        help="Verified completed backup matching the current files for first focused use",
    )
    parser.add_argument(
        "--mixed-positions",
        type=Path,
        help="JSON list of 125 managed practice files for an isolated 250/250 run",
    )
    parser.add_argument(
        "--mixed-backup",
        type=Path,
        help="Original verified completed backup folder for the first mixed run",
    )
    parser.add_argument(
        "--expanded-owner-input",
        action="store_true",
        help="Expanded owner inputs (ordinary automatic-path training uses the wider shared model)",
    )
    parser.add_argument(
        "--canonical-posts",
        action="store_true",
        help="Compare interchangeable non-maritime post inputs in a separate expanded-owner trial",
    )
    parser.add_argument(
        "--narrow-owner-input",
        action="store_true",
        help="Explicit historical native expanded-owner upgrade-demonstration trial",
    )
    parser.add_argument(
        "--wide-owner-input",
        action="store_true",
        help="Explicit pinned five-batch wider trial (normal automatic-path training has no trial cap)",
    )
    parser.add_argument(
        "--wide-source-batch",
        type=int,
        help="Completed native expanded backup number for wide trial",
    )
    parser.add_argument(
        "--wide-source-backups",
        type=Path,
        help="Read-only native expanded backup directory for wide trial bootstrap",
    )
    parser.add_argument(
        "--wide-source-sha256", help="Expected verified native source checkpoint SHA-256"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Explicit historical or separate checkpoint path"
    )
    parser.add_argument(
        "--playable-model",
        type=Path,
        help=(
            "Playable output and fresh-run seed if present. For a custom checkpoint, omit to use "
            "an isolated output and fall back to reading the default model as the seed, or "
            "specify a separate non-default output path."
        ),
    )
    parser.add_argument("--csv", type=Path, help="Results CSV (isolated for custom checkpoints)")
    parser.add_argument("--evaluation-suite", type=Path, default=DEFAULT_EVALUATION_SUITE)
    parser.add_argument(
        "--no-evaluation-records",
        action="store_true",
        help="Skip saving evaluation game records",
    )
    parser.add_argument("--maximum-unfinished-rate", type=float, default=0.05)
    parser.add_argument(
        "--minimum-evaluation-completion",
        type=float,
        default=0.95,
        help="Legacy resume setting; any unfinished evaluation attempt blocks stage advancement.",
    )
    parser.add_argument("--loss-tolerance", type=float, default=0.10)
    parser.add_argument("--rolling-loss-window", type=int, default=5)
    parser.add_argument(
        "--zero-epsilon-training-percentage",
        type=float,
        default=None,
        help="Legacy override applying one zero-epsilon percentage to every maturity",
    )
    for maturity, fraction in DEFAULT_ZERO_EPSILON_TRAINING_FRACTIONS:
        parser.add_argument(
            f"--{maturity}-zero-epsilon-training-percentage",
            type=float,
            default=fraction * 100,
            help=f"Zero-epsilon percentage for {maturity} training games",
        )
    parser.add_argument(
        "--detailed-profiling",
        action="store_true",
        help="Show detailed per-game planner/action counters and collect fine-grained action-loop timings (disabled by default)",
    )
    parser.add_argument(
        "--full-income-square-green-city",
        action="store_true",
        help="For a separate self-play run, take full ordinary Income and use only squares for green offices",
    )
    planner = parser.add_mutually_exclusive_group()
    planner.add_argument(
        "--route-planning",
        dest="route_planning",
        action="store_true",
        default=None,
        help="Opt-in strategic coaching, verified route plans and recovery; evaluation uses learned goal choices plus verified helpers",
    )
    planner.add_argument(
        "--no-route-planning",
        dest="route_planning",
        action="store_false",
        help="Explicitly return to ordinary action selection when resuming a route-planning checkpoint",
    )
    parser.add_argument(
        "--shadow-filter-audit",
        action="store_true",
        help="Collect the expensive per-action shadow-filter audit (disabled by default)",
    )
    parser.add_argument(
        "--disable-evaluation-sleep",
        action="store_true",
        help=("On Windows, bypass TOU-DR1 scheduled training pauses and final system sleep"),
    )
    parser.add_argument(
        "--search-teaching",
        nargs="?",
        const=200,
        default=0,
        type=int,
        metavar="POSITIONS",
        help="EXPERIMENT: bounded strategic search lessons after each batch (200 by default, off unless enabled)",
    )
    parser.add_argument(
        "--targeted-search-teaching",
        action="store_true",
        help="EXPERIMENT: reserve existing search positions for verified setup and final Move lessons.",
    )
    parser.add_argument(
        "--human-teaching",
        action="store_true",
        help="Teach a bounded sample of verified human winning choices after each upgrade-demonstration batch",
    )
    parser.add_argument("--skip-tier-one-promotion-check", action="store_true")
    return parser.parse_args(argv)


def _route_planning_choice(requested, *, checkpoint_config=None, curriculum_state=None):
    """Choose an explicit policy without changing it inside a saved partial batch."""
    previous = getattr(checkpoint_config, "route_planning", False) is True
    if requested is None and previous:
        raise SystemExit(
            "This checkpoint used route planning; pass --route-planning to continue "
            "or --no-route-planning to return to ordinary play. Results stay separate."
        )
    enabled = requested is True
    if (
        previous != enabled
        and curriculum_state
        and curriculum_state.get("batch_complete") is not True
    ):
        raise SystemExit(
            "Route planning can only be changed at a verified completed batch. "
            "Resume the current policy or restore a completed checkpoint."
        )
    return enabled


def _same_output(left, right):
    if left == right:
        return True
    try:
        return left.samefile(right)
    except FileNotFoundError:
        return False


def _require_opening_output_copies(paths, *, read_only_roots=(), allow_backup_root=False):
    try:
        require_isolated_outputs(
            paths,
            backup_root=DEFAULT_DIRECTORY.parent / "backups",
            read_only_roots=read_only_roots,
            allow_backup_root=allow_backup_root,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error


def _verify_opening_backup_copy(backup, files, *, experiment="opening"):
    """Verify isolated experiment copies against an immutable completed backup."""
    labels = (
        ("training_checkpoint.pth", "training_checkpoint_sha256"),
        ("hansa_nn_model.pth", "model_sha256"),
        ("results.csv", "results_sha256"),
    )
    try:
        for copy, (name, _) in zip(files, labels):
            if not copy.is_file():
                raise ValueError(f"Copy {name} from the completed backup to {copy}")
            if (
                copy.is_symlink()
                or copy.stat().st_nlink != 1
                or _same_output(copy, (backup / name).resolve())
            ):
                raise ValueError(f"Use a separate copy of {name}, not the original or a link")
        metadata = verify_completed_backup(backup)
        for copy, (name, digest_key) in zip(files, labels):
            with copy.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != metadata[digest_key]:
                    raise ValueError(f"{name} does not match the completed backup; copy it again")
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Cannot start {experiment} experiment: {error}") from error


def _matching_default_focused_backup(files):
    """Find an exact completed receipt in known, unlinked repository run folders."""
    root = DEFAULT_DIRECTORY.parent

    remaining = 1000

    def directories(path):
        nonlocal remaining
        if not path.is_dir() or not all(not is_linked(part) for part in (path, *path.parents)):
            return []
        entries = []
        for item in path.iterdir():
            remaining -= 1
            if remaining < 0:
                raise SystemExit("Too many backup entries; pass --focused-backup explicitly.")
            if item.is_dir() and not is_linked(item):
                entries.append(item)
        return entries

    def digest(path):
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()

    labels = ("training_checkpoint_sha256", "model_sha256", "results_sha256")
    hashes = dict(zip(labels, (digest(path) for path in files)))
    backup_roots = [root / "backups"]
    backup_roots.extend(
        run / "training_checkpoint.pth.run" / "backups" for run in directories(root)
    )
    matches = []
    for backup_root in backup_roots:
        for folder in directories(backup_root):
            if not folder.name.startswith("batch_") or not folder.name[6:].isdigit():
                continue
            metadata_path = folder / "metadata.json"
            artifacts = (
                metadata_path,
                folder / "training_checkpoint.pth",
                folder / "hansa_nn_model.pth",
                folder / "results.csv",
            )
            if not all(path.is_file() and not is_linked(path) for path in artifacts):
                continue
            try:
                with metadata_path.open("rb") as source:
                    payload = source.read(64 * 1024 + 1)
                if len(payload) > 64 * 1024:
                    continue
                metadata = json.loads(payload)
            except (OSError, ValueError):
                continue
            if (
                isinstance(metadata, dict)
                and metadata.get("backup_kind") == "completed_batch"
                and all(metadata.get(key) == value for key, value in hashes.items())
            ):
                matches.append(folder)
    if len(matches) != 1:
        raise SystemExit(
            "No unique completed backup matches the current model, checkpoint and results. "
            "Pass --focused-backup explicitly."
        )
    return matches[0]


def _curriculum_config(args):
    zero_epsilon_fractions = tuple(
        (
            maturity,
            (
                args.zero_epsilon_training_percentage
                if args.zero_epsilon_training_percentage is not None
                else getattr(args, f"{maturity}_zero_epsilon_training_percentage")
            )
            / 100,
        )
        for maturity, _fraction in DEFAULT_ZERO_EPSILON_TRAINING_FRACTIONS
    )
    return CurriculumConfig(
        iterations=args.batch,
        training_games_per_batch=args.iterations,
        evaluation_games_per_batch=1,
        update_batch_size=args.batch_size,
        retry_limit=args.retry_limit,
        opening_upgrade_bonus=args.opening_upgrade_bonus,
        seed=args.seed,
        zero_epsilon_training_fractions=zero_epsilon_fractions,
        promotion=PromotionCriteria(
            maximum_unfinished_rate=args.maximum_unfinished_rate,
            minimum_evaluation_completion_rate=args.minimum_evaluation_completion,
            require_tier_one_advantage=not args.skip_tier_one_promotion_check,
            loss_tolerance=args.loss_tolerance,
            rolling_loss_window=args.rolling_loss_window,
        ),
    )


def _mixed_experiment(args):
    schedule = current_schedule()
    stop_after_evaluation = schedule.stop_after_batch if schedule is not None else None
    if schedule is not None:
        console = sys.stdout
        schedule.report = lambda message: print(message, flush=True, file=console)
    if args.csv is not None or args.playable_model is not None:
        raise ValueError(
            "Omit --csv and --playable-model; mixed training uses the copies beside its checkpoint"
        )
    if args.checkpoint.name != "training_checkpoint.pth":
        raise ValueError("Choose the experiment copy named training_checkpoint.pth")
    if any(
        (
            args.learn_opening_placement,
            args.opening_backup,
            args.learn_avoidable_move_undos,
            args.undo_backup,
            args.focused_curriculum,
            args.focused_backup,
            args.opening_upgrade_bonus,
            args.shadow_filter_audit,
            args.full_income_square_green_city,
            args.route_planning,
        )
    ):
        raise ValueError("Start the mixed run without other experimental switches")
    plan_file = args.mixed_positions
    sources = json.loads(plan_file.read_text(encoding="utf-8"))
    if not isinstance(sources, list) or not all(
        isinstance(path, str) and path.strip() for path in sources
    ):
        raise ValueError("The positions file must be an ordered JSON list of saved game paths")
    if schedule is not None:
        if not args.checkpoint.is_file():
            raise ValueError("Choose a verified experiment checkpoint")
        schedule.prepare()
    runner = MixedBatchRunner(
        _curriculum_config(args),
        experiment_root=args.checkpoint.absolute().parent,
        positions=tuple(plan_file.parent / path for path in sources),
        evaluation_suite_directory=args.evaluation_suite,
        completed_backup=args.mixed_backup,
        progress_callback=print,
        write_evaluation_records=not args.no_evaluation_records,
        stop_after_evaluation_callback=stop_after_evaluation,
    )
    if (
        runner.trainer.config.full_income_square_green_city
        or runner.trainer.config.learn_avoidable_move_undos
        or getattr(runner.trainer.config, "route_planning", False) is True
    ):
        raise ValueError("Mixed training requires its original action-selection policy")
    runner.trainer.config = replace(
        runner.trainer.config, detailed_profiling=args.detailed_profiling
    )
    try:
        runner.run()
    except CurriculumRunError as error:
        raise ValueError(
            f"{error}. Restart in a new experiment folder using copies from "
            "the last verified completed backup and the same positions list."
        ) from error
    if runner.stopped_after_evaluation:
        print("Evaluation finished after the scheduled cutoff. Experiment progress is saved.")
        sleep_computer()
    else:
        print("Mixed training complete. The regular playable model was not changed.")
    return 0


def main(argv=None):
    args = parse_args(argv)
    with use_training_schedule(training_schedule(args.disable_evaluation_sleep)):
        return _run(args)


def _wide_remaining_batches(saved_batch, source_batch, requested):
    """Bound the entire optional experiment, including interrupted batches."""
    if type(saved_batch) is not int or saved_batch < source_batch:
        raise SystemExit("Wide checkpoint is inconsistent with its pinned source batch.")
    remaining = 5 - (saved_batch - source_batch)
    if remaining <= 0:
        raise SystemExit("Wide trial already reached its five-batch limit.")
    return min(requested, remaining)


def _run(args):
    automatic_checkpoint = args.checkpoint is None
    if automatic_checkpoint:
        args.checkpoint = DEFAULT_CHECKPOINT
    if args.narrow_owner_input:
        if args.wide_owner_input or args.canonical_posts:
            raise SystemExit("Choose only one of narrow-owner, wide trial, or canonical posts.")
        args.expanded_owner_input = True
    isolated_experiment = any(
        (
            args.mixed_positions,
            args.mixed_backup,
            args.focused_backup,
            args.learn_opening_placement,
            args.opening_backup,
            args.learn_avoidable_move_undos,
            args.undo_backup,
            args.opening_upgrade_bonus,
        )
    )
    production_wide = (
        automatic_checkpoint
        and not isolated_experiment
        and not (args.wide_owner_input or args.canonical_posts or args.narrow_owner_input)
    )
    if (
        production_wide
        and args.full_income_square_green_city
        and not (args.focused_curriculum or args.upgrade_demonstration)
    ):
        raise SystemExit(
            "--full-income-square-green-city requires a separate run without opening-placement learning."
        )
    if production_wide and (args.playable_model is not None or args.csv is not None):
        raise SystemExit(
            "Automatic wide training uses its own playable/results paths; specify --checkpoint for a separate experiment."
        )
    if production_wide:
        args.expanded_owner_input = True
    using_wide = production_wide or args.wide_owner_input
    schedule = current_schedule()
    stop_after_evaluation = schedule.stop_after_batch if schedule is not None else None
    if args.route_planning and any(
        (
            args.learn_opening_placement,
            args.learn_avoidable_move_undos,
            args.opening_upgrade_bonus,
        )
    ):
        raise SystemExit(
            "Keep route planning separate from prior optional opening/undo experiments."
        )
    if args.human_teaching and not args.upgrade_demonstration:
        raise SystemExit("Human teaching requires --upgrade-demonstration.")
    if args.targeted_search_teaching and not (args.search_teaching and args.upgrade_demonstration):
        raise SystemExit(
            "Targeted search teaching requires --search-teaching and --upgrade-demonstration."
        )
    if not 0 <= args.search_teaching <= 200:
        raise SystemExit("--search-teaching must be between 0 and 200 positions.")
    if args.search_teaching and any(
        (
            args.mixed_positions,
            args.focused_curriculum,
            args.learn_opening_placement,
            args.learn_avoidable_move_undos,
            args.opening_upgrade_bonus,
        )
    ):
        raise SystemExit("Keep search teaching separate from other experimental learning modes.")
    if args.upgrade_demonstration and any(
        (
            args.focused_curriculum,
            args.focused_backup,
            args.mixed_positions,
            args.mixed_backup,
            args.learn_avoidable_move_undos,
            args.undo_backup,
            args.learn_opening_placement,
            args.opening_backup,
            args.opening_upgrade_bonus,
        )
    ):
        raise SystemExit(
            "Keep upgrade demonstration separate from other curriculum or learning experiments."
        )
    if args.wide_owner_input and (
        not args.expanded_owner_input
        or args.canonical_posts
        or args.wide_source_batch is None
        or args.wide_source_batch < 1
    ):
        raise SystemExit(
            "Wide trial requires --expanded-owner-input --wide-source-batch N and native posts."
        )
    if not args.wide_owner_input and (
        args.wide_source_batch is not None
        or args.wide_source_backups is not None
        or args.wide_source_sha256 is not None
    ):
        raise SystemExit("Wide source options require --wide-owner-input.")
    if args.wide_source_sha256 is not None and (
        len(args.wide_source_sha256) != 64
        or any(c not in "0123456789abcdef" for c in args.wide_source_sha256)
    ):
        raise SystemExit("Invalid --wide-source-sha256.")
    if args.canonical_posts and not args.expanded_owner_input:
        raise SystemExit("Canonical posts require the isolated --expanded-owner-input trial.")
    if args.expanded_owner_input and not production_wide and not args.upgrade_demonstration:
        raise SystemExit("Expanded owner input requires --upgrade-demonstration.")
    if args.mixed_positions is not None:
        if args.expanded_owner_input:
            raise SystemExit(
                "Mixed positions require a separate explicit checkpoint, not an owner trial."
            )
        try:
            return _mixed_experiment(args)
        except (OSError, ValueError, RuntimeError) as error:
            raise SystemExit(f"Cannot run mixed training: {error}") from error
    if args.mixed_backup is not None:
        raise SystemExit("--mixed-backup requires --mixed-positions.")
    if args.expanded_owner_input:
        if (
            (not production_wide and not args.upgrade_demonstration)
            or not automatic_checkpoint
            or args.playable_model is not None
            or args.csv is not None
            or args.iterations <= 0
            or (args.upgrade_demonstration and args.iterations % 10)
        ):
            raise SystemExit(
                "Expanded owner input requires --upgrade-demonstration and automatic isolated paths (positive multiple of 10 games)."
            )
        # Migrating large model/Adam tensors is also expensive; do not do it
        # during the weekday pause or after the final start cutoff.
        if schedule is not None:
            schedule.prepare()
        trial_name = (
            WIDE_TRIAL_NAME
            if using_wide
            else POST_SYMMETRY_TRIAL_NAME
            if args.canonical_posts
            else TRIAL_NAME
        )
        output_parent = DEFAULT_DIRECTORY.parent
        backup_root = (
            output_parent / TRIAL_NAME / "training_checkpoint.pth.run" / "backups"
            if args.canonical_posts or using_wide
            else output_parent / "backups"
        )
        wide_practice_root = PRACTICE_ROOT
        if args.wide_owner_input and args.wide_source_backups is not None:
            backup_root = args.wide_source_backups.absolute()
            if (
                backup_root.name != "backups"
                or backup_root.parent.name != "training_checkpoint.pth.run"
                or backup_root.parent.parent.name != TRIAL_NAME
                or any(is_linked(part) for part in (backup_root, *backup_root.parents))
            ):
                raise SystemExit(
                    "Wide source must be an unlinked expanded_owner_input/training_checkpoint.pth.run/backups directory."
                )
            # Keep trial outputs beside the verified source trial in the
            # original repository, not inside the disposable code worktree.
            output_parent = backup_root.parents[2]
            original_root = output_parent.parent
            wide_practice_root = original_root / "training_data/generated/training"
            if args.evaluation_suite == DEFAULT_EVALUATION_SUITE:
                args.evaluation_suite = original_root / "training_data/generated/evaluation"
        protected = (
            DEFAULT_DIRECTORY,
            DEFAULT_DIRECTORY.parent / "backups",
            DEFAULT_PLAYABLE_MODEL,
            DEFAULT_EVALUATION_SUITE,
            args.evaluation_suite,
            PRACTICE_ROOT,
            wide_practice_root,
            output_parent / "curriculum",
            output_parent / "backups",
            output_parent / "archive",
            output_parent.parent / "hansa_nn_model.pth",
            *(
                output_parent / name
                for name in (TRIAL_NAME, POST_SYMMETRY_TRIAL_NAME, WIDE_TRIAL_NAME)
                if name != trial_name
            ),
        )
        try:
            args.checkpoint = prepare_trial(
                output_parent / trial_name,
                backup_root,
                protected_roots=protected,
                canonical_posts=args.canonical_posts,
                **(
                    {
                        "wide": True,
                        "source_batch": args.wide_source_batch,
                        "source_sha256": args.wide_source_sha256,
                    }
                    if using_wide
                    else {}
                ),
            )
            if production_wide:
                verify_current_wide(output_parent / WIDE_TRIAL_NAME)
        except (OSError, ValueError, RuntimeError) as error:
            if production_wide:
                raise SystemExit(
                    f"Cannot resume default wide model: {error}. Restore the wide checkpoint/playable/results "
                    "or a verified completed native expanded-owner backup. No fresh model was created."
                ) from error
            raise SystemExit(f"Cannot start expanded owner trial: {error}") from error
    checkpoint = args.checkpoint.resolve()
    default_run = checkpoint == DEFAULT_CHECKPOINT.resolve()
    if args.search_teaching and default_run and not args.upgrade_demonstration:
        raise SystemExit("Use --upgrade-demonstration for search teaching on the default run.")
    if args.upgrade_demonstration:
        if not checkpoint.is_file():
            raise SystemExit("Upgrade demonstration requires an existing completed checkpoint.")
        if args.iterations <= 0 or args.iterations % 10:
            raise SystemExit(
                "Upgrade demonstration requires a positive multiple of 10 games per batch."
            )
    if args.full_income_square_green_city and (
        (
            (default_run or production_wide)
            and not (args.focused_curriculum or args.upgrade_demonstration)
        )
        or args.learn_opening_placement
    ):
        raise SystemExit(
            "--full-income-square-green-city requires a separate run without opening-placement learning."
        )
    if args.opening_upgrade_bonus and (default_run or not checkpoint.is_file()):
        raise SystemExit("Opening upgrade experiments require a separate existing checkpoint copy.")
    if args.learn_opening_placement and (
        _same_output(checkpoint, DEFAULT_CHECKPOINT.resolve()) or not checkpoint.is_file()
    ):
        raise SystemExit("Opening placement learning requires a separate existing checkpoint copy.")
    if args.learn_avoidable_move_undos and (
        _same_output(checkpoint, DEFAULT_CHECKPOINT.resolve()) or not checkpoint.is_file()
    ):
        raise SystemExit("Undo learning requires a separate existing checkpoint copy.")
    if args.undo_backup is not None and not args.learn_avoidable_move_undos:
        raise SystemExit("--undo-backup requires --learn-avoidable-move-undos.")
    if args.focused_backup is not None and not args.focused_curriculum:
        raise SystemExit("--focused-backup requires --focused-curriculum.")
    if args.focused_curriculum:
        if not checkpoint.is_file():
            raise SystemExit("Focused curriculum requires an existing completed checkpoint.")
        if args.iterations != FOCUSED_BATCH_SIZE:
            raise SystemExit("Focused curriculum requires exactly 500 training games per batch.")
        if any(
            (
                args.learn_avoidable_move_undos,
                args.undo_backup,
                args.learn_opening_placement,
                args.opening_backup,
                args.opening_upgrade_bonus,
            )
        ):
            raise SystemExit("Keep focused curriculum separate from undo and opening experiments.")
    model_path_omitted = args.playable_model is None
    if default_run:
        args.playable_model = args.playable_model or DEFAULT_PLAYABLE_MODEL
        args.csv = args.csv or DEFAULT_CSV
        temporary_directory = DEFAULT_DIRECTORY / "states"
        backup_directory = DEFAULT_DIRECTORY.parent / "backups"
        failure_directory = ROOT / "training_data/failures"
        evaluation_records = args.csv.parent / "evaluation_records"
        shadow_log = args.csv.with_name("filter_shadow.csv")
    else:
        run_directory = checkpoint.with_name(f"{checkpoint.name}.run")
        args.playable_model = args.playable_model or run_directory / DEFAULT_PLAYABLE_MODEL.name
        args.csv = args.csv or run_directory / DEFAULT_CSV.name
        temporary_directory = run_directory / "states"
        backup_directory = run_directory / "backups"
        failure_directory = run_directory / "failures"
        evaluation_records = run_directory / "evaluation_records"
        shadow_log = run_directory / "filter_shadow.csv"

    outputs = (checkpoint, args.playable_model.resolve(), args.csv.resolve(), shadow_log.resolve())
    if any(_same_output(left, right) for left, right in combinations(outputs, 2)):
        raise SystemExit(
            "Checkpoint, playable model, results, and shadow log must use distinct paths."
        )
    if not default_run:
        protected_outputs = (
            DEFAULT_CHECKPOINT.resolve(),
            DEFAULT_PLAYABLE_MODEL.resolve(),
            DEFAULT_CSV.resolve(),
            DEFAULT_CSV.with_name("filter_shadow.csv").resolve(),
        )
        if any(
            _same_output(output, protected) for output in outputs for protected in protected_outputs
        ):
            raise SystemExit("A custom run cannot use a protected default training output.")
    log_directory = temporary_directory.parent / "training_logs"
    opening_outputs = (
        args.checkpoint,
        args.playable_model,
        args.csv,
        shadow_log,
        temporary_directory,
        failure_directory,
        backup_directory,
        evaluation_records,
        log_directory,
    )
    if using_wide:
        _require_opening_output_copies(opening_outputs, read_only_roots=protected)
    elif not args.expanded_owner_input:
        protected_trials = (
            DEFAULT_DIRECTORY.parent / WIDE_TRIAL_NAME,
            DEFAULT_DIRECTORY.parent / TRIAL_NAME,
            DEFAULT_DIRECTORY.parent / POST_SYMMETRY_TRIAL_NAME,
            DEFAULT_DIRECTORY.parent / "archive",
        )
        if any(
            Path(path).resolve().is_relative_to(root.resolve())
            for path in opening_outputs
            for root in protected_trials
        ):
            raise SystemExit(
                "The active wide, historical owner trials and archives are protected; "
                "use automatic wide training, an explicit owner-trial flag, or separate experiment copies."
            )
    if args.learn_opening_placement or args.learn_avoidable_move_undos:
        _require_opening_output_copies(opening_outputs)
    if args.search_teaching and not default_run:
        _require_opening_output_copies(
            opening_outputs,
            read_only_roots=(
                DEFAULT_DIRECTORY,
                DEFAULT_EVALUATION_SUITE,
                args.evaluation_suite,
                PRACTICE_ROOT,
            ),
        )
    if args.focused_curriculum or args.upgrade_demonstration:
        protected = (DEFAULT_EVALUATION_SUITE, args.evaluation_suite, PRACTICE_ROOT)
        if args.focused_backup is not None:
            protected += (args.focused_backup,)
        if default_run and (
            args.playable_model.resolve() != DEFAULT_PLAYABLE_MODEL.resolve()
            or args.csv.resolve() != DEFAULT_CSV.resolve()
        ):
            raise SystemExit(
                "This curriculum requires the default model and results paths for the default run."
            )
        _require_opening_output_copies(
            opening_outputs, read_only_roots=protected, allow_backup_root=default_run
        )
        if not args.playable_model.is_file():
            raise SystemExit("This curriculum requires the completed playable model.")
    if args.learn_opening_placement and not args.csv.is_file():
        raise SystemExit(
            f"Copy results.csv from the same completed batch to {args.csv}, "
            "or pass --csv pointing to that separate copy."
        )
    if args.opening_backup is not None:
        if not args.learn_opening_placement:
            raise SystemExit("--opening-backup requires --learn-opening-placement.")
        _verify_opening_backup_copy(
            args.opening_backup, (args.checkpoint, args.playable_model, args.csv)
        )
    if args.undo_backup is not None:
        _verify_opening_backup_copy(
            args.undo_backup, (args.checkpoint, args.playable_model, args.csv), experiment="undo"
        )
    if args.focused_backup is not None:
        _verify_opening_backup_copy(
            args.focused_backup,
            (args.checkpoint, args.playable_model, args.csv),
            experiment="focused",
        )
    if args.checkpoint.exists():
        trainer = SelfPlayTrainer.from_checkpoint(args.checkpoint)
        route_planning = _route_planning_choice(
            args.route_planning,
            checkpoint_config=trainer.config,
            curriculum_state=getattr(trainer, "curriculum_state", None),
        )
        owner_input = getattr(getattr(trainer, "model", None), "owner_input_version", SCALAR)
        if (owner_input == EXPANDED) != args.expanded_owner_input:
            raise SystemExit(
                "Expanded-owner checkpoint requires --expanded-owner-input and the isolated trial path."
            )
        post_version = getattr(
            getattr(trainer, "model", None), "post_symmetry_version", NATIVE_POSTS
        )
        if (post_version == CANONICAL_POSTS) != args.canonical_posts:
            raise SystemExit(
                "Canonical-post checkpoint requires --canonical-posts and its isolated trial path."
            )
        if (
            getattr(getattr(trainer, "model", None), "hidden_width_version", NARROW) == WIDE
        ) != using_wide:
            raise SystemExit(
                "Expected a matching model width. Resume wide through automatic training paths or explicit --wide-owner-input trial."
            )
        focused_state = getattr(trainer, "curriculum_state", None) or {}
        if args.wide_owner_input:
            # A resumed interrupted batch starts a new batch by design. Count
            # that interrupted batch toward the lifetime five-batch experiment.
            args.batch = _wide_remaining_batches(
                focused_state.get("batch_number"), args.wide_source_batch, args.batch
            )
        if "focused_profile" in focused_state and not (
            args.focused_curriculum or args.upgrade_demonstration
        ):
            mode = (
                "--upgrade-demonstration"
                if "upgrade_demonstration_profile" in focused_state
                else "--focused-curriculum"
            )
            raise SystemExit(
                f"This checkpoint requires {mode}; use that mode to keep the same trained model."
            )
        if args.focused_curriculum:
            if (
                trainer.config.learn_avoidable_move_undos
                or trainer.config.opening_placement_preference
            ):
                raise SystemExit(
                    "Keep focused curriculum separate from undo and opening experiments."
                )
            if "upgrade_demonstration_profile" in focused_state and args.focused_backup is None:
                _validate_backup_artifacts(
                    args.checkpoint, args.playable_model, compare_playable=True
                )
            elif "focused_profile" not in focused_state and args.focused_backup is None:
                if not args.csv.is_file():
                    raise SystemExit(
                        "First-time focused training requires the completed results CSV."
                    )
                if not default_run:
                    raise SystemExit(
                        "Pass --focused-backup pointing to the original completed backup folder."
                    )
                files = (args.checkpoint, args.playable_model, args.csv)
                backup = _matching_default_focused_backup(files)
                _require_opening_output_copies(
                    opening_outputs,
                    read_only_roots=(*protected, backup),
                    allow_backup_root=True,
                )
                _verify_opening_backup_copy(backup, files, experiment="focused")
        learn_undo = args.learn_avoidable_move_undos or trainer.config.learn_avoidable_move_undos
        if learn_undo:
            if default_run:
                raise SystemExit("Undo learning requires a separate checkpoint copy.")
            if not args.learn_avoidable_move_undos:
                _require_opening_output_copies(opening_outputs)
            if not args.playable_model.is_file() or not args.csv.is_file():
                raise SystemExit(
                    "Undo learning requires the experiment's playable model and results."
                )
            if not trainer.config.learn_avoidable_move_undos and args.undo_backup is None:
                raise SystemExit(
                    "Pass --undo-backup pointing to the original completed backup folder."
                )
        learn_opening = args.learn_opening_placement or trainer.config.opening_placement_preference
        if learn_opening:
            if _same_output(checkpoint, DEFAULT_CHECKPOINT.resolve()):
                raise SystemExit("Opening placement learning requires a separate checkpoint copy.")
            if not args.learn_opening_placement:
                _require_opening_output_copies(opening_outputs)
            if not args.playable_model.is_file():
                raise SystemExit(
                    "Missing the experiment's playable model. Copy hansa_nn_model.pth from "
                    "the same completed backup and pass --playable-model pointing to the copy."
                )
            if not trainer.config.opening_placement_preference and args.opening_backup is None:
                raise SystemExit(
                    "Pass --opening-backup pointing to the original completed backup folder."
                )
        income_green_policy = (
            args.full_income_square_green_city or trainer.config.full_income_square_green_city
        )
        if income_green_policy and (
            (
                (default_run or production_wide)
                and not (args.focused_curriculum or args.upgrade_demonstration)
            )
            or learn_opening
        ):
            raise SystemExit("The Income and green-office policy requires its own separate run.")
        if route_planning and any((learn_opening, learn_undo)):
            raise SystemExit(
                "Keep route planning separate from prior optional opening/undo experiments."
            )
        trainer.config = replace(
            trainer.config,
            full_income_square_green_city=income_green_policy,
            opening_placement_preference=learn_opening,
            learn_avoidable_move_undos=learn_undo,
            route_planning=route_planning,
            detailed_profiling=args.detailed_profiling,
            shadow_filter_audit_enabled=args.shadow_filter_audit,
        )
    else:
        if args.csv.exists():
            raise SystemExit(
                f"Missing checkpoint {args.checkpoint}; refusing to start fresh with existing "
                f"results at {args.csv}. Restore the checkpoint or use new output paths."
            )
        model_seed = args.playable_model
        if (
            not default_run
            and model_path_omitted
            and not model_seed.exists()
            and DEFAULT_PLAYABLE_MODEL.is_file()
        ):
            model_seed = DEFAULT_PLAYABLE_MODEL
        seed_model = HansaNN(model_file=model_seed)
        activate_training_model_layout(seed_model)
        if getattr(seed_model, "hidden_width_version", NARROW) == WIDE:
            raise SystemExit("Wide model is restricted to its isolated trial checkpoint.")
        if getattr(seed_model, "post_symmetry_version", NATIVE_POSTS) == CANONICAL_POSTS:
            raise SystemExit("Canonical-post model is restricted to its isolated trial checkpoint.")
        trainer = SelfPlayTrainer(
            model=seed_model,
            config=TrainingConfig(
                seed=args.seed,
                full_income_square_green_city=args.full_income_square_green_city,
                route_planning=_route_planning_choice(args.route_planning),
                detailed_profiling=args.detailed_profiling,
                shadow_filter_audit_enabled=args.shadow_filter_audit,
            ),
        )

    if args.search_teaching and any(
        (
            trainer.config.learn_avoidable_move_undos,
            trainer.config.opening_placement_preference,
        )
    ):
        raise SystemExit("Search teaching requires the ordinary AI action-selection policy.")
    with _TrainingRunLog(log_directory) as report:
        config = _curriculum_config(args)
        if trainer.config.route_planning is True:
            report(
                "Route planning: enabled (same-turn proofs and adaptive Fresh-goal teaching; "
                "evaluation uses learned goals only when teacher updates exist)."
            )
        if schedule is not None:
            schedule.report = report
            # Checkpoint and command validations above run first; avoid
            # expensive runner setup/generation until an eligible window.
            schedule.prepare()
        runner_type = (
            UpgradeDemonstrationCurriculumRunner
            if args.upgrade_demonstration
            else FocusedCurriculumRunner
            if args.focused_curriculum
            else BalancedCurriculumRunner
        )
        runner = runner_type(
            trainer,
            config,
            checkpoint_path=args.checkpoint,
            playable_model_path=args.playable_model,
            csv_path=args.csv,
            temporary_directory=temporary_directory,
            backup_directory=backup_directory,
            failure_directory=failure_directory,
            evaluation_suite_directory=args.evaluation_suite,
            evaluation_record_directory=None if args.no_evaluation_records else evaluation_records,
            progress_callback=report,
            stop_after_evaluation_callback=stop_after_evaluation,
        )
        runner.shadow_filter_csv_path = shadow_log
        if args.search_teaching:
            from experiments.search_teacher import teach_batch

            pool = None
            setup_pool = None
            if args.targeted_search_teaching:
                from experiments.targeted_search_teacher import FinalPlacementPool

                pool = FinalPlacementPool(min(40, max(1, args.search_teaching // 5)))
                runner.trainer.final_placement_pool = pool
                from experiments.setup_search_teacher import SetupWitnessPool

                setup_pool = SetupWitnessPool(min(20, args.search_teaching // 10))
                runner.trainer.setup_witness_pool = setup_pool
                runner.search_teaching_callback = lambda: teach_batch(
                    runner, args.search_teaching, final_placement_pool=pool, setup_pool=setup_pool
                )
            else:
                runner.search_teaching_callback = lambda: teach_batch(runner, args.search_teaching)
        if args.human_teaching:
            from experiments.human_teacher import teach_batch as teach_human_batch

            if using_wide:
                runner.human_teaching_callback = lambda: teach_human_batch(
                    runner, root=wide_practice_root
                )
            else:
                runner.human_teaching_callback = lambda: teach_human_batch(runner)
        runner.run()
        if runner.stopped_after_evaluation:
            report(
                "Scheduled 1:30 PM Pacific cutoff reached; final batch is complete.\n"
                "Training progress is saved; requesting full-system sleep."
            )
            sleep_computer()
            return 0
        report(
            f"Training complete: {args.batch} batch(es), "
            f"{args.batch * args.iterations} learning game(s), and "
            f"evaluation suite after each batch.\n"
            + (
                f"Target training mix: {args.iterations * 9 // 10} upgrade demonstrations, {args.iterations // 10} ordinary generated games.\n"
                if args.upgrade_demonstration
                else "Target training mix: 250 normal generated games, 250 on-demand focused games.\n"
                if args.focused_curriculum
                else "Target training mix: 50% fresh, 0% early, 15% mid, 20% late, 15% end.\n"
            )
            + "Zero-epsilon by maturity: "
            + ", ".join(
                f"{maturity} {fraction * 100:g}%"
                for maturity, fraction in config.zero_epsilon_training_fractions
            )
            + ".\n"
            f"Latest loss: {trainer.progress.last_loss}.\n"
            f"Replacement-route deadlocks: {trainer.progress.replacement_route_deadlocks}.\n"
            f"Playable model: {args.playable_model}.\n"
            f"Results: {args.csv}"
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
