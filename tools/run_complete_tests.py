"""Run the complete unittest suite with independently verified parallel shards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import inspect
import json
from pathlib import Path
import signal
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGET_MODULE = "test_targeted_state_generator"
TEACHER_MODULES = frozenset(("test_search_teacher", "test_human_teacher"))
TEACHER_DIRECTORY = ROOT / "experiments" / "tests"
TARGET_MODULES = (
    frozenset(
        (
            TARGET_MODULE,
            "test_action_validation",
            "test_balanced_curriculum",
            "test_near_term_win",
            "test_prepare_evaluation_holdout",
            "test_report_endgame_conversion",
            "test_tactical_finish",
            "test_upgrade_demonstrations",
        )
    )
    | TEACHER_MODULES
)

# Keep entire modules together for module/class fixtures. Profiling the complete
# suite showed these three workloads are approximately balanced; new modules
# default to the remaining shard so they cannot be accidentally omitted.
GENERATOR_SHARD = frozenset((TARGET_MODULE, "test_self_play_training", "test_owner_input_trial"))
TEACHER_SHARD = (TARGET_MODULES - {TARGET_MODULE}) | {"test_policy_head_training"}


def _cases(suite):
    if isinstance(suite, unittest.TestCase):
        yield suite
    elif type(suite) is unittest.TestSuite:
        for item in suite:
            yield from _cases(item)
    else:
        raise ValueError("Custom test suite is not supported by the parallel runner")


def _source_test_identity(case):
    """Catch one ordinary unittest method imported under two module names.

    Use the concrete class (not the method's defining base class), preserving
    intentionally distinct subclass fixtures and generated method names.
    Custom IDs may distinguish parameterized instances of one method; those
    already obey the independent unique-ID check and are not collapsed here.
    """
    cls = type(case)
    if cls.id is not unittest.TestCase.id or "id" in vars(case):
        return None
    try:
        source = inspect.getsourcefile(cls)
    except (TypeError, OSError):
        return None
    if not source:
        return None
    return Path(source).resolve(), cls.__qualname__, case._testMethodName


def _ids(cases):
    cases = list(cases)
    ids = [case.id() for case in cases]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected a nonempty suite with unique test IDs")
    physical = {}
    for case, case_id in zip(cases, ids, strict=True):
        identity = _source_test_identity(case)
        if identity is None:
            continue
        if identity in physical:
            raise ValueError(
                f"Duplicate test source identity: {physical[identity]} and {case_id} ({identity[0]})"
            )
        physical[identity] = case_id
    return ids


def _discover(directory, pattern="test*.py"):
    loader = unittest.TestLoader()
    suite = loader.discover(str(directory), pattern=pattern)
    if loader.errors:
        raise ValueError("\n".join(loader.errors))
    return suite


def _complete_directory(directory):
    return directory.resolve() == ROOT / "tests"


def _discover_complete(directory):
    suite = _discover(directory)
    if _complete_directory(directory):
        teachers = _discover(TEACHER_DIRECTORY)
        teacher_ids = _ids(list(_cases(teachers)))
        if not TEACHER_MODULES.issubset(case_id.partition(".")[0] for case_id in teacher_ids):
            raise ValueError("Complete discovery is missing required teacher tests")
        suite = unittest.TestSuite((suite, teachers))
    return suite


def _module_directory(directory, module):
    if _complete_directory(directory) and module in TEACHER_MODULES:
        return TEACHER_DIRECTORY
    return directory


def _partition(cases):
    all_ids = _ids(cases)
    targeted = [case for case in cases if case.id().partition(".")[0] in TARGET_MODULES]
    remaining = [case for case in cases if case.id().partition(".")[0] not in TARGET_MODULES]
    targeted_ids, remaining_ids = _ids(targeted), _ids(remaining)
    if not any(case_id.startswith(TARGET_MODULE + ".") for case_id in targeted_ids):
        raise ValueError("Expected a nonempty suite with the required targeted module")
    if set(targeted_ids) & set(remaining_ids) or set(targeted_ids + remaining_ids) != set(all_ids):
        raise ValueError("Parallel partitions do not cover discovery exactly once")
    return targeted_ids, remaining, remaining_ids


def _partition_complete(cases):
    all_ids = _ids(cases)
    shards = [
        [case for case in cases if case.id().partition(".")[0] in modules]
        for modules in (GENERATOR_SHARD, TEACHER_SHARD)
    ]
    remaining = [
        case for case in cases if case.id().partition(".")[0] not in GENERATOR_SHARD | TEACHER_SHARD
    ]
    shard_ids = [_ids(shard) for shard in shards]
    remaining_ids = _ids(remaining)
    combined_ids = shard_ids[0] + shard_ids[1] + remaining_ids
    if len(combined_ids) != len(all_ids) or set(combined_ids) != set(all_ids):
        raise ValueError("Parallel partitions do not cover discovery exactly once")
    for modules, ids in zip((GENERATOR_SHARD, TEACHER_SHARD), shard_ids):
        if set(case_id.partition(".")[0] for case_id in ids) != modules:
            raise ValueError("Complete discovery is missing required shard tests")
    return shard_ids, remaining, remaining_ids


def _run(suite, expected_count):
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun != expected_count:
        print(
            f"Expected {expected_count} tests, ran {result.testsRun}",
            file=sys.stderr,
        )
    return {
        "count": result.testsRun,
        "skipped": len(result.skipped),
        "ok": result.wasSuccessful() and result.testsRun == expected_count,
    }


def _targeted_child(directory):
    # Keep stdout exclusively for the completion receipt, not test or import logs.
    with redirect_stdout(sys.stderr):
        expected = json.load(sys.stdin)
        if not isinstance(expected, list) or any(
            not isinstance(case_id, str) for case_id in expected
        ):
            raise ValueError("Targeted discovery differs from the full suite")
        modules = tuple(dict.fromkeys(case_id.partition(".")[0] for case_id in expected))
        if _complete_directory(directory):
            valid = frozenset(modules) in (GENERATOR_SHARD, TEACHER_SHARD)
        else:
            valid = TARGET_MODULE in modules and TARGET_MODULES.issuperset(modules)
        if not valid:
            raise ValueError("Targeted discovery differs from the full suite")
        suite = unittest.TestSuite(
            _discover(_module_directory(directory, module), f"{module}.py") for module in modules
        )
        actual = _ids(list(_cases(suite)))
        if actual != expected:
            raise ValueError("Targeted discovery differs from the full suite")
        result = _run(suite, len(expected))
    print(json.dumps({"ids": actual, **result}))
    return int(not result["ok"])


def _stop_child(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def _validate_receipt(receipt, expected_ids):
    # Exit zero without an exact receipt (for example a child that exits early)
    # must never turn incomplete coverage into a successful check.
    try:
        actual_receipt = json.loads(receipt)
    except ValueError as error:
        raise ValueError("Missing or invalid targeted test completion receipt") from error
    if (
        not isinstance(actual_receipt, dict)
        or set(actual_receipt) != {"ids", "count", "ok", "skipped"}
        or actual_receipt["ids"] != expected_ids
        or type(actual_receipt["count"]) is not int
        or actual_receipt["count"] != len(expected_ids)
        or actual_receipt["ok"] is not True
        or type(actual_receipt["skipped"]) is not int
        or actual_receipt["skipped"] < 0
    ):
        raise ValueError("Targeted test completion receipt does not match discovery")
    return actual_receipt


def _run_parallel(directory, suite):
    cases = list(_cases(suite))
    if _complete_directory(directory):
        shards, remaining, remaining_ids = _partition_complete(cases)
        print(
            f"Running {len(remaining_ids)} remaining tests and "
            + " + ".join(str(len(ids)) for ids in shards)
            + " targeted tests in two independent shards",
            flush=True,
        )
    else:
        targeted_ids, remaining, remaining_ids = _partition(cases)
        shards = [targeted_ids]
        print(
            f"Running {len(remaining_ids)} remaining tests and {len(targeted_ids)} targeted tests",
            flush=True,
        )
    # Drain both pipes of every child concurrently while remaining tests run.
    # A large completion receipt must not block a worker from exiting.
    children = []
    with ThreadPoolExecutor(max_workers=len(shards)) as executor:
        try:
            for ids in shards:
                child = subprocess.Popen(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--targeted-child",
                        "--start-directory",
                        str(directory),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                children.append((child, ids, executor.submit(child.communicate, json.dumps(ids))))
            remaining_result = _run(unittest.TestSuite(remaining), len(remaining_ids))
            outputs = [communication.result() for _, _, communication in children]
        finally:
            for child, _, _ in children:
                _stop_child(child)
    failed = False
    count, skipped = remaining_result["count"], remaining_result["skipped"]
    for index, ((child, ids, _), (receipt, log)) in enumerate(zip(children, outputs), start=1):
        title = (
            "Targeted generator tests" if len(shards) == 1 else f"Targeted tests (shard {index})"
        )
        print(f"\n--- {title} ---", file=sys.stderr)
        print(log, file=sys.stderr, end="")
        if child.returncode != 0:
            print(f"Targeted test process exited with {child.returncode}", file=sys.stderr)
            failed = True
            continue
        actual_receipt = _validate_receipt(receipt, ids)
        count += actual_receipt["count"]
        skipped += actual_receipt["skipped"]
    if failed:
        return 1
    print(f"Complete test suite: {count} tests run, {skipped} skipped", file=sys.stderr)
    return int(not remaining_result["ok"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serial", action="store_true", help="Run the complete suite serially")
    mode.add_argument("--targeted-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--start-directory", type=Path, default=ROOT / "tests")
    args = parser.parse_args(argv)
    try:
        if args.targeted_child:
            return _targeted_child(args.start_directory)
        suite = _discover_complete(args.start_directory)
        if args.serial:
            result = _run(suite, len(_ids(list(_cases(suite)))))
            return int(not result["ok"])
        return _run_parallel(args.start_directory, suite)
    except (OSError, ValueError) as error:
        print(f"Cannot run complete test suite: {error}", file=sys.stderr)
        return 2


class _Termination(KeyboardInterrupt):
    pass


def _terminate(signum, _frame):
    raise _Termination(signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate)
    try:
        raise SystemExit(main())
    except _Termination as termination:
        raise SystemExit(128 + termination.args[0]) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
