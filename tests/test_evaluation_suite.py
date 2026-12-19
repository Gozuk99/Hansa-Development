import unittest

from tools.evaluation_suite import active_evaluation_entries


class EvaluationSuiteTests(unittest.TestCase):
    def test_active_entries_keep_manifest_order_and_legacy_default(self):
        manifest = [
            {"name": "legacy"},
            {"name": "pilot", "evaluation_set": "pilot"},
            {"name": "fresh", "evaluation_set": "fresh"},
            {"name": "endgame", "evaluation_set": "mid_late_end"},
            {"name": "unknown", "evaluation_set": None},
        ]
        self.assertEqual(
            active_evaluation_entries(manifest),
            [manifest[0], manifest[2], manifest[3]],
        )
