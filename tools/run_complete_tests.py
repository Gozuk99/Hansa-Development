"""Run the complete unittest suite, optionally isolating the slow generator tests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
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
TARGET_MODULES = frozenset(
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


def _cases(suite):
    if isinstance(suite, unittest.TestCase):
        yield suite
    elif type(suite) is unittest.TestSuite:
        for item in suite:
            yield from _cases(item)
    else:
        raise ValueError("Custom test suite is not supported by the parallel runner")


def _ids(cases):
    ids = [case.id() for case in cases]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected a nonempty suite with unique test IDs")
    return ids


def _discover(directory, pattern="test*.py"):
    loader = unittest.TestLoader()
    suite = loader.discover(str(directory), pattern=pattern)
    if loader.errors:
        raise ValueError("\n".join(loader.errors))
    return suite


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
        if TARGET_MODULE not in modules or not TARGET_MODULES.issuperset(modules):
            raise ValueError("Targeted discovery differs from the full suite")
        suite = unittest.TestSuite(_discover(directory, f"{module}.py") for module in modules)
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


def _run_parallel(directory, suite):
    targeted_ids, remaining, remaining_ids = _partition(list(_cases(suite)))
    print(
        f"Running {len(remaining_ids)} remaining tests and {len(targeted_ids)} targeted tests",
        flush=True,
    )
    # Drain both pipes while the remaining tests run. No interleaved worker logs.
    with ThreadPoolExecutor(max_workers=1) as executor:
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
        try:
            communication = executor.submit(child.communicate, json.dumps(targeted_ids))
            remaining_result = _run(unittest.TestSuite(remaining), len(remaining_ids))
            receipt, log = communication.result()
        finally:
            _stop_child(child)
    print("\n--- Targeted generator tests ---", file=sys.stderr)
    print(log, file=sys.stderr, end="")
    if child.returncode != 0:
        print(f"Targeted test process exited with {child.returncode}", file=sys.stderr)
        return 1
    # Exit zero without an exact receipt (for example a child that exits early)
    # must never turn incomplete coverage into a successful check.
    try:
        actual_receipt = json.loads(receipt)
    except ValueError as error:
        raise ValueError("Missing or invalid targeted test completion receipt") from error
    if (
        not isinstance(actual_receipt, dict)
        or set(actual_receipt) != {"ids", "count", "ok", "skipped"}
        or actual_receipt["ids"] != targeted_ids
        or type(actual_receipt["count"]) is not int
        or actual_receipt["count"] != len(targeted_ids)
        or actual_receipt["ok"] is not True
        or type(actual_receipt["skipped"]) is not int
        or actual_receipt["skipped"] < 0
    ):
        raise ValueError("Targeted test completion receipt does not match discovery")
    count = remaining_result["count"] + actual_receipt["count"]
    skipped = remaining_result["skipped"] + actual_receipt["skipped"]
    print(f"Complete test suite: {count} tests run, {skipped} skipped", file=sys.stderr)
    return int(not remaining_result["ok"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serial", action="store_true", help="Run the original suite serially")
    mode.add_argument("--targeted-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--start-directory", type=Path, default=Path("tests"))
    args = parser.parse_args(argv)
    try:
        if args.targeted_child:
            return _targeted_child(args.start_directory)
        suite = _discover(args.start_directory)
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
