from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from coding_agent.benchmarks.e2e import E2EBenchmarkRunner, load_tasks
from coding_agent.benchmarks.privacy import (
    BenchmarkPrivacyError,
    assert_private_paths_absent,
    discover_private_evaluation_paths,
)


class BenchmarkPrivacyTests(unittest.TestCase):
    def test_staged_workspace_excludes_answers_graders_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            self._write(workspace / "src" / "app.py", "VALUE = 1\n")
            self._write(
                workspace / "benchmarks" / "tasks.jsonl",
                json.dumps(
                    {
                        "id": "case-1",
                        "input": "Fix the value",
                        "validation_command": "python -m unittest",
                    }
                )
                + "\n",
            )
            self._write(
                workspace / "tests" / "coding_cases.json",
                json.dumps({"gold_answer": {"code": "VALUE = 2"}, "grader": {"type": "unit"}}),
            )
            self._write(
                workspace / "tests" / "deploy_cases.json",
                json.dumps({"expected_tools": ["github_prepare"], "forbidden_tools": ["apply_patch"]}),
            )
            self._write(workspace / "benchmarks" / "reports" / "old.json", '{"answer": "VALUE = 2"}')
            self._write(workspace / "gold_answers" / "app.py", "VALUE = 2\n")

            runner = E2EBenchmarkRunner(
                workspace,
                tasks_path=workspace / "benchmarks" / "tasks.jsonl",
            )
            staged = runner._copy_workspace("privacy-case")

            self.assertTrue((staged / "src" / "app.py").is_file())
            self.assertFalse((staged / "benchmarks" / "tasks.jsonl").exists())
            self.assertFalse((staged / "tests" / "coding_cases.json").exists())
            self.assertFalse((staged / "tests" / "deploy_cases.json").exists())
            self.assertFalse((staged / "benchmarks" / "reports").exists())
            self.assertFalse((staged / "gold_answers").exists())
            assert_private_paths_absent(staged, runner.private_evaluation_paths)

    def test_in_place_mode_is_rejected_when_oracles_are_in_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            tasks = workspace / "benchmarks" / "tasks.jsonl"
            self._write(tasks, '{"id":"case-1","input":"inspect"}\n')
            runner = E2EBenchmarkRunner(workspace, tasks_path=tasks, in_place=True)

            with self.assertRaises(BenchmarkPrivacyError):
                asyncio.run(runner.run())

    def test_discovery_does_not_hide_normal_project_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            tasks = workspace / "benchmarks" / "tasks.jsonl"
            self._write(tasks, '{"id":"case-1","input":"inspect"}\n')
            self._write(workspace / "tests" / "public_fixture.json", '{"name":"public"}')

            hidden = discover_private_evaluation_paths(workspace, tasks_path=tasks)

            self.assertIn("benchmarks/tasks.jsonl", hidden)
            self.assertNotIn("tests/public_fixture.json", hidden)

    def test_repository_case_files_are_directly_loadable_and_contain_no_gold_answer(self) -> None:
        workspace = Path(__file__).resolve().parents[1]
        expected_counts = {
            "coding_cases.json": 30,
            "deploy_cases.json": 10,
        }

        for filename, expected_count in expected_counts.items():
            path = workspace / "tests" / filename
            tasks = load_tasks(path)
            self.assertEqual(len(tasks), expected_count)
            self.assertNotIn("gold_answer", path.read_text(encoding="utf-8"))

    @staticmethod
    def _write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
