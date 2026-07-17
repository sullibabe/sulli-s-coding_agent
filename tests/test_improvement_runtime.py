from __future__ import annotations

import tempfile
import unittest

from coding_agent.improvement.collector import FailureCollector
from coding_agent.improvement.locking import has_recent_user_activity, user_run_activity
from coding_agent.improvement.store import ImprovementStore


class RuntimeImprovementIntegrationTests(unittest.TestCase):
    def test_runtime_collector_reads_tool_failure_from_event_detail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ImprovementStore(directory)
            event = FailureCollector(directory, store=store).collect_runtime_result(
                {
                    "ok": True,
                    "steps": 2,
                    "logs": [
                        {
                            "step": 2,
                            "event": "tool_finish",
                            "detail": {
                                "tool": "run_command",
                                "ok": False,
                                "error": "command returned exit code 1",
                            },
                        }
                    ],
                },
                request_id="request-1",
                intent="code_editing",
            )
            self.assertIsNotNone(event)
            assert event is not None
            self.assertEqual(event.primary_reason, "TOOL_EXECUTION_FAILED")
            self.assertEqual(event.tool_names, ["run_command"])

    def test_completed_foreground_run_starts_idle_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ImprovementStore(directory)
            with user_run_activity(store):
                self.assertTrue(has_recent_user_activity(store, idle_seconds=600))
            self.assertTrue(has_recent_user_activity(store, idle_seconds=600))
            self.assertFalse(has_recent_user_activity(store, idle_seconds=0))


if __name__ == "__main__":
    unittest.main()

