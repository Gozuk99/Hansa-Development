"""Exercise the test runner with tiny independent suites, not Hansa training."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call

from tools.run_complete_tests import _ids, _stop_child

SCRIPT = Path(__file__).resolve().parents[1] / "tools/run_complete_tests.py"
TARGET = "test_targeted_state_generator.py"
OTHER = "test_other.py"
SECOND_TARGET = "test_action_validation.py"

FIXTURE = """
import unittest

events = []

def setUpModule():
    events.append("module")

def tearDownModule():
    assert events == ["module", "class", "a", "b", "tearDown"]

class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        events.append("class")

    @classmethod
    def tearDownClass(cls):
        events.append("tearDown")

    def test_a(self):
        self.assertEqual(events, ["module", "class"])
        events.append("a")

    def test_b(self):
        self.assertEqual(events, ["module", "class", "a"])
        events.append("b")
"""

FAILED = """
import unittest

class Failed(unittest.TestCase):
    def test_fail(self):
        self.fail("synthetic failure")
"""

SKIPPED = """
import unittest

class Fixture(unittest.TestCase):
    def test_ok(self):
        pass

    @unittest.skip("synthetic skip")
    def test_skip(self):
        pass

    def test_subtest_skips(self):
        for item in range(3):
            with self.subTest(item=item):
                self.skipTest("synthetic subtest skip")
"""

IMPORT_FAILED = """
raise RuntimeError("synthetic import failure")
"""

SETUP_FAILED = """
import unittest

class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raise RuntimeError("synthetic setup failure")

    def test_never_runs(self):
        pass
"""

EARLY_EXIT = """
import os
import unittest

class EarlyExit(unittest.TestCase):
    def test_exit(self):
        os._exit(0)
"""


class CompleteTestRunnerTests(unittest.TestCase):
    def run_fixture(self, targeted, remaining, *arguments, second_target=None):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            if targeted is not None:
                (root / TARGET).write_text(targeted, encoding="utf-8")
            if remaining is not None:
                (root / OTHER).write_text(remaining, encoding="utf-8")
            if second_target is not None:
                (root / SECOND_TARGET).write_text(second_target, encoding="utf-8")
            return subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--start-directory",
                    directory,
                    *arguments,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

    def test_serial_and_parallel_preserve_test_ids_and_module_class_fixture_order(self):
        serial = self.run_fixture(FIXTURE, FIXTURE, "--serial", second_target=FIXTURE)
        parallel = self.run_fixture(FIXTURE, FIXTURE, second_target=FIXTURE)
        self.assertEqual(serial.returncode, 0, serial.stderr)
        self.assertEqual(parallel.returncode, 0, parallel.stderr)
        self.assertIn("Ran 6 tests", serial.stderr)
        self.assertIn("Running 2 remaining tests and 4 targeted tests", parallel.stdout)
        self.assertIn("Ran 2 tests", parallel.stderr)
        self.assertIn("Ran 4 tests", parallel.stderr)
        for module in ("test_action_validation", "test_targeted_state_generator", "test_other"):
            for method in ("test_a", "test_b"):
                case = f"{method} ({module}.Fixture.{method})"
                self.assertEqual(serial.stderr.count(case), 1)
                self.assertEqual(parallel.stderr.count(case), 1)

    def test_either_partition_failure_fails_the_runner(self):
        for targeted, remaining in ((FAILED, FIXTURE), (FIXTURE, FAILED)):
            with self.subTest(targeted_failed=targeted == FAILED):
                result = self.run_fixture(targeted, remaining)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("synthetic failure", result.stderr)
                self.assertIn("Ran 1 test", result.stderr)
                self.assertIn("Ran 2 tests", result.stderr)

    def test_serial_and_parallel_keep_existing_skip_ids_and_counts(self):
        serial = self.run_fixture(SKIPPED, SKIPPED, "--serial")
        parallel = self.run_fixture(SKIPPED, SKIPPED)
        self.assertEqual(serial.returncode, 0, serial.stderr)
        self.assertEqual(parallel.returncode, 0, parallel.stderr)
        self.assertIn("OK (skipped=8)", serial.stderr)
        self.assertEqual(parallel.stderr.count("OK (skipped=4)"), 2)
        self.assertIn("Complete test suite: 6 tests run, 8 skipped", parallel.stderr)
        for module in ("test_targeted_state_generator", "test_other"):
            case = f"test_skip ({module}.Fixture.test_skip)"
            self.assertIn(case, serial.stderr)
            self.assertIn(case, parallel.stderr)
            for item in range(3):
                subtest = f"test_subtest_skips ({module}.Fixture.test_subtest_skips) (item={item})"
                self.assertIn(subtest, serial.stderr)
                self.assertIn(subtest, parallel.stderr)

    def test_discovery_and_setup_errors_fail_instead_of_omitting_cases(self):
        for broken, message in (
            (IMPORT_FAILED, "synthetic import failure"),
            (SETUP_FAILED, "synthetic setup failure"),
        ):
            for targeted, remaining in ((broken, FIXTURE), (FIXTURE, broken)):
                for mode in ((), ("--serial",)):
                    with self.subTest(
                        message=message, targeted_failed=targeted == broken, mode=mode
                    ):
                        result = self.run_fixture(targeted, remaining, *mode)
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(message, result.stderr)

    def test_child_exit_zero_without_receipt_is_not_success(self):
        result = self.run_fixture(EARLY_EXIT, FIXTURE)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing or invalid targeted test completion receipt", result.stderr)

    def test_duplicate_ids_and_wrong_child_manifest_are_rejected(self):
        case = unittest.FunctionTestCase(lambda: None)
        with self.assertRaisesRegex(ValueError, "unique test IDs"):
            _ids([case, case])
        with TemporaryDirectory() as directory:
            (Path(directory) / TARGET).write_text(FIXTURE, encoding="utf-8")
            (Path(directory) / SECOND_TARGET).write_text(FIXTURE, encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--targeted-child",
                    "--start-directory",
                    directory,
                ],
                input=(
                    '["test_action_validation.Fixture.test_a",'
                    '"test_targeted_state_generator.Fixture.test_a",'
                    '"test_targeted_state_generator.Fixture.test_b"]'
                ),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Targeted discovery differs", result.stderr)

    def test_cleanup_kills_child_if_termination_times_out(self):
        child = Mock()
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("synthetic", 5), 0]
        _stop_child(child)
        child.terminate.assert_called_once_with()
        child.kill.assert_called_once_with()
        self.assertEqual(child.wait.call_args_list, [call(timeout=5), call()])

    def test_missing_target_is_rejected_in_parallel_mode(self):
        result = self.run_fixture(None, FIXTURE, second_target=FIXTURE)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("nonempty suite", result.stderr)
        serial = self.run_fixture(None, FIXTURE, "--serial")
        self.assertEqual(serial.returncode, 0, serial.stderr)


if __name__ == "__main__":
    unittest.main()
