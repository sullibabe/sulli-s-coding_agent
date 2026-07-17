from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from coding_agent.core.context_manager import ContextManager
from coding_agent.core.executor import ToolExecutor
from coding_agent.core.planner import Planner
from coding_agent.core.subagents.lifecycle import ActionSubagent, PlannerSubagent
from coding_agent.core.tool_subagents import (
    FilesystemToolSubagent,
    GitHubToolSubagent,
    PatchToolSubagent,
    ShellToolSubagent,
    default_tool_subagents,
    index_tool_subagents,
)


class ScriptedQwen:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)

    async def chat(self, **_: Any) -> dict[str, Any]:
        if not self.responses:
            raise RuntimeError("no scripted response")
        return self.responses.pop(0)


class ToolSubagentIsolationTests(unittest.IsolatedAsyncioTestCase):
    def test_default_registry_has_disjoint_capability_sets(self) -> None:
        subagents = default_tool_subagents()
        indexed = index_tool_subagents(subagents)

        self.assertEqual(len(indexed), sum(len(item.names) for item in subagents))
        self.assertIsInstance(indexed["read_file"], FilesystemToolSubagent)
        self.assertIsInstance(indexed["run_command"], ShellToolSubagent)
        self.assertIsInstance(indexed["github_prepare"], GitHubToolSubagent)
        self.assertIsInstance(indexed["apply_patch"], PatchToolSubagent)

    async def test_readonly_executor_blocks_mutating_subagents_before_execution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            executor = ToolExecutor(workspace_root=Path(directory), mode="readonly")
            visible = {schema["function"]["name"] for schema in executor.tool_schemas}

            self.assertEqual(visible, {"list_files", "read_file", "search_files"})
            result = await executor.execute("run_command", {"command": "python -V"})
            self.assertFalse(result.result["ok"])
            self.assertEqual(result.result["error"]["code"], "tool_not_allowed")


class LifecycleSubagentTests(unittest.IsolatedAsyncioTestCase):
    async def test_action_subagent_returns_structured_tool_call(self) -> None:
        qwen = ScriptedQwen(
            [
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "function": {"name": "read_file", "arguments": '{"path":"README.md"}'},
                                    }
                                ],
                            }
                        }
                    ]
                }
            ]
        )
        events: list[tuple[int, str, dict[str, Any]]] = []
        subagent = ActionSubagent(qwen, ContextManager(), lambda *item: events.append(item))  # type: ignore[arg-type]

        message = await subagent.run(
            messages=[{"role": "user", "content": "read README"}],
            tool_schemas=[],
            step=1,
            max_retries=0,
        )

        self.assertEqual(message["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(events[0][1], "llm_request")
        self.assertEqual(events[0][2]["subagent"], "action")

    async def test_planner_subagent_has_bounded_fallback(self) -> None:
        qwen = ScriptedQwen([])
        events: list[tuple[int, str, dict[str, Any]]] = []
        subagent = PlannerSubagent(Planner(qwen), lambda *item: events.append(item))  # type: ignore[arg-type]

        plan = await subagent.run(
            user_request="inspect project",
            workspace_root=Path.cwd(),
            max_retries=0,
        )

        self.assertEqual(plan.goal, "inspect project")
        self.assertIn("Planner failed", plan.risks[0])
        self.assertEqual(events[-1][1], "plan_failed")


if __name__ == "__main__":
    unittest.main()
