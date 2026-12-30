"""Exercise the test runner with tiny independent suites, not Hansa training."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

from tools import run_complete_tests as runner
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

    def test_source_alias_duplicate_rejected_but_distinct_fixtures_supported(self):
        # Simulate importing a discovered module through a second namespace.
        # Its test IDs differ, but the original physical methods are identical.
        alias = """
import importlib.util
from pathlib import Path
import sys
spec = importlib.util.spec_from_file_location('other_namespace', Path(__file__).with_name('test_targeted_state_generator.py'))
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
Imported = module.Fixture
"""
        for mode in ((), ("--serial",)):
            with self.subTest(mode=mode):
                result = self.run_fixture(FIXTURE, alias, *mode)
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertIn("Duplicate test source identity", result.stderr)
                self.assertIn("other_namespace.Fixture.test_a", result.stderr)
                self.assertIn("test_targeted_state_generator.Fixture.test_a", result.stderr)

        class Base(unittest.TestCase):
            def test_example(self):
                pass

        class First(Base):
            pass

        class Second(Base):
            pass

        class Parameterized(Base):
            def __init__(self, parameter):
                super().__init__("test_example")
                self.parameter = parameter

            def id(self):
                return f"{super().id()}[{self.parameter}]"

        cases = [First("test_example"), Second("test_example"), Parameterized(1), Parameterized(2)]
        self.assertEqual(_ids(cases), [case.id() for case in cases])

    def test_complete_discovery_includes_teacher_root_and_preserves_custom_scope(self):
        primary, teachers, custom = (
            unittest.TestSuite((unittest.FunctionTestCase(lambda: None),)) for _ in range(3)
        )
        teacher = unittest.FunctionTestCase(lambda: None)
        next(iter(teachers)).id = Mock(return_value="test_search_teacher.Fixture.test_a")
        teacher.id = Mock(return_value="test_human_teacher.Fixture.test_a")
        teachers.addTest(teacher)
        with patch.object(runner, "_discover", side_effect=(primary, teachers, custom)) as discover:
            complete = runner._discover_complete(runner.ROOT / "tests")
            self.assertEqual(list(complete), [primary, teachers])
            other = runner._discover_complete(Path("other-tests"))
            self.assertIs(other, custom)
            self.assertEqual(
                discover.call_args_list,
                [
                    call(runner.ROOT / "tests"),
                    call(runner.TEACHER_DIRECTORY),
                    call(Path("other-tests")),
                ],
            )

    def test_complete_discovery_rejects_missing_teacher_module(self):
        case = unittest.FunctionTestCase(lambda: None)
        case.id = Mock(return_value="test_search_teacher.Fixture.test_a")
        with patch.object(
            runner, "_discover", side_effect=(unittest.TestSuite(), unittest.TestSuite((case,)))
        ):
            with self.assertRaisesRegex(ValueError, "missing required teacher tests"):
                runner._discover_complete(runner.ROOT / "tests")

    def test_targeted_child_runs_teacher_in_its_own_root_and_reports_failure(self):
        class FailedTeacher(unittest.TestCase):
            def runTest(self):
                self.fail("teacher failure")

        primary = unittest.FunctionTestCase(lambda: None)
        teacher = FailedTeacher()
        expected = [
            "test_targeted_state_generator.Fixture.test_a",
            "test_search_teacher.Fixture.test_a",
        ]
        primary.id = Mock(return_value=expected[0])
        teacher.id = Mock(return_value=expected[1])
        with (
            patch.object(
                runner,
                "_discover",
                side_effect=(unittest.TestSuite((primary,)), unittest.TestSuite((teacher,))),
            ) as discover,
            patch.object(
                runner,
                "TEACHER_SHARD",
                frozenset((TARGET.removesuffix(".py"), "test_search_teacher")),
            ),
            patch.object(sys, "stdin", io.StringIO(json.dumps(expected))),
            redirect_stdout(io.StringIO()) as output,
            redirect_stderr(io.StringIO()) as log,
        ):
            code = runner._targeted_child(runner.ROOT / "tests")
        self.assertEqual(code, 1)
        self.assertIn("teacher failure", log.getvalue())
        self.assertEqual(
            json.loads(output.getvalue()), {"ids": expected, "count": 2, "ok": False, "skipped": 0}
        )
        self.assertEqual(
            discover.call_args_list,
            [
                call(runner.ROOT / "tests", "test_targeted_state_generator.py"),
                call(runner.TEACHER_DIRECTORY, "test_search_teacher.py"),
            ],
        )

    def run_complete_fixture(self, broken_module=None, broken_source=FAILED, large=False):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tools = root / "tools"
            tools.mkdir()
            script = tools / SCRIPT.name
            script.write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
            (root / "tests").mkdir()
            teacher_directory = root / "experiments" / "tests"
            teacher_directory.mkdir(parents=True)
            modules = runner.GENERATOR_SHARD | runner.TEACHER_SHARD | {"test_other"}
            for module in modules:
                module_root = (
                    teacher_directory if module in runner.TEACHER_MODULES else root / "tests"
                )
                content = broken_source if module == broken_module else FIXTURE
                if large and module == TARGET.removesuffix(".py"):
                    content = "import unittest\nclass ManyTests(unittest.TestCase):\n"
                    content += "".join(
                        f"    def test_large_receipt_case_{i:04}(self): pass\n" for i in range(1200)
                    )
                (module_root / f"{module}.py").write_text(content, encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

    def test_complete_parallel_shards_run_every_id_once_including_large_receipt(self):
        result = self.run_complete_fixture(large=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        modules = runner.GENERATOR_SHARD | runner.TEACHER_SHARD | {"test_other"}
        count = 1200 + 2 * (len(modules) - 1)
        self.assertIn(f"Complete test suite: {count} tests run, 0 skipped", result.stderr)
        self.assertIn("two independent shards", result.stdout)
        for module in modules - {TARGET.removesuffix(".py")}:
            for method in ("test_a", "test_b"):
                self.assertEqual(result.stderr.count(f"{method} ({module}.Fixture.{method})"), 1)
        for i in range(1200):
            method = f"test_large_receipt_case_{i:04}"
            self.assertEqual(
                result.stderr.count(f"{method} ({TARGET.removesuffix('.py')}.ManyTests.{method})"),
                1,
            )

    def test_each_complete_parallel_shard_failure_propagates(self):
        for module in (TARGET.removesuffix(".py"), "test_search_teacher", "test_other"):
            with self.subTest(module=module):
                result = self.run_complete_fixture(broken_module=module)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("synthetic failure", result.stderr)

    def test_complete_parallel_child_missing_receipt_fails(self):
        for module in (TARGET.removesuffix(".py"), "test_search_teacher"):
            with self.subTest(module=module):
                result = self.run_complete_fixture(broken_module=module, broken_source=EARLY_EXIT)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Missing or invalid targeted test completion receipt", result.stderr)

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
