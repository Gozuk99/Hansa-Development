from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from tools.run_curriculum_training import _TrainingRunLog


class TrainingRunLogTests(unittest.TestCase):
    def test_closed_console_does_not_interrupt_durable_progress(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch("builtins.print", side_effect=BrokenPipeError) as console:
                with _TrainingRunLog(root) as report:
                    report("Training Mid 360/500")
                    report("Training Mid 361/500")
            self.assertEqual(console.call_count, 1)
            log = next(root.glob("*.log")).read_text(encoding="utf-8")
            self.assertIn("Training run started", log)
            self.assertIn("Training Mid 360/500", log)
            self.assertIn("Training Mid 361/500", log)
            self.assertIn("Training run exited normally", log)

    def test_failure_traceback_is_persisted_and_original_error_survives(self):
        with TemporaryDirectory() as directory, mock.patch("builtins.print"):
            root = Path(directory)
            failure = RuntimeError("model update failed")
            with self.assertRaises(RuntimeError) as caught:
                with _TrainingRunLog(root) as report:
                    report("Training game 361")
                    raise failure
            self.assertIs(caught.exception, failure)
            log = next(root.glob("*.log")).read_text(encoding="utf-8")
            self.assertIn("Training game 361", log)
            self.assertIn("Traceback (most recent call last)", log)
            self.assertIn("RuntimeError: model update failed", log)
            self.assertNotIn("exited normally", log)

    def test_unavailable_log_does_not_hide_real_training_failure(self):
        with TemporaryDirectory() as directory, mock.patch("builtins.print"):
            not_directory = Path(directory) / "file"
            not_directory.write_text("keep me", encoding="utf-8")
            failure = OSError("checkpoint write failed")
            with self.assertRaises(OSError) as caught:
                with _TrainingRunLog(not_directory) as report:
                    report("Training game 361")
                    raise failure
            self.assertIs(caught.exception, failure)
            self.assertEqual(not_directory.read_text(encoding="utf-8"), "keep me")

    def test_midrun_logging_failure_does_not_mask_training_failure(self):
        with TemporaryDirectory() as directory, mock.patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "original"):
                with _TrainingRunLog(Path(directory)) as report:
                    with mock.patch.object(
                        report.output, "write", side_effect=OSError("disk full")
                    ):
                        report("still running")
                    raise RuntimeError("original")
