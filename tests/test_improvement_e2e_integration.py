from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from coding_agent.benchmarks.e2e import E2EBenchmarkRunner
from coding_agent.config.loader import AgentConfig, write_config
from coding_agent.improvement.store import ImprovementStore


class _FailedReport:
    def as_dict(self):
        return {
            "run_id": "integration-run",
            "results": [
                {
                    "task_id": "failed-task",
                    "category": "config_fix",
                    "difficulty": "medium",
                    "ok": False,
                    "metrics": {"agent_completed": True, "validation_passed": False},
                    "tool_calls": ["read_file", "apply_patch"],
                    "patch_success": True,
                    "validation": {"exit_code": 1},
                }
            ],
        }


class E2EImprovementIntegrationTests(unittest.TestCase):
    def test_runner_persists_failed_report_when_auto_collect_is_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = root / "tasks.jsonl"
            tasks.write_text("", encoding="utf-8")
            write_config(AgentConfig.default(root), root)
            runner = E2EBenchmarkRunner(root, tasks_path=tasks)

            runner._collect_improvement_failures(_FailedReport())  # type: ignore[arg-type]

            failures = ImprovementStore(root).list_failures()
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0].task_id, "failed-task")


if __name__ == "__main__":
    unittest.main()

