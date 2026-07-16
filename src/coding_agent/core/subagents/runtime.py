from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Generic, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from ...models.qwen import QwenClient
from ...tools.file_tools import list_files, read_file, search_files
from .schemas import (
    ExplorationResult,
    ImpactAnalysisResult,
    ImplementationDraft,
    SubagentRole,
    SubagentTrace,
    WorkAssignment,
)

ResultT = TypeVar("ResultT", bound=BaseModel)

READ_ONLY_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List workspace files. This tool is read-only and workspace-scoped.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "recursive": {"type": "boolean", "default": False},
                    "limit": {"type": "integer", "default": 500},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 workspace file with LINE#ID anchors. This tool is read-only.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search workspace text with ripgrep. This tool is read-only.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "glob": {"type": "string", "default": "**/*"},
                    "limit": {"type": "integer", "default": 80},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]


class SubagentRuntimeError(RuntimeError):
    """Raised when an ephemeral subagent cannot return its declared schema."""


class StructuredSubagent(Generic[ResultT]):
    """Small tool-calling loop with no write or shell capability.

    Each instance owns only its local message history. ``run`` always clears
    that history before returning, making the instance an ephemeral worker
    rather than another long-lived conversational agent.
    """

    def __init__(
        self,
        *,
        role: SubagentRole,
        qwen: QwenClient,
        workspace_root: str | Path,
        system_prompt: str,
        result_type: type[ResultT],
        max_steps: int = 6,
        max_result_chars: int = 30_000,
        allow_read_tools: bool = True,
    ) -> None:
        self.agent_id = str(uuid4())
        self.role = role
        self.qwen = qwen
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.system_prompt = system_prompt
        self.result_type = result_type
        self.max_steps = max_steps
        self.max_result_chars = max_result_chars
        self.allow_read_tools = allow_read_tools
        self._messages: list[dict[str, Any]] = []
        self._tool_calls = 0

    async def run(self, payload: dict[str, Any]) -> tuple[ResultT, SubagentTrace]:
        self._messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {"workspace": str(self.workspace_root), **payload},
                    ensure_ascii=False,
                    indent=2,
                ),
            },
        ]
        error: Exception | None = None
        try:
            for _ in range(self.max_steps):
                response = await self.qwen.chat(
                    messages=self._messages,
                    tools=READ_ONLY_TOOL_SCHEMAS if self.allow_read_tools else None,
                    tool_choice="auto" if self.allow_read_tools else None,
                    temperature=0.1,
                    max_tokens=2_400,
                )
                message = _assistant_message(response)
                self._messages.append(message)
                tool_calls = message.get("tool_calls") or []
                if tool_calls:
                    for call in tool_calls:
                        self._messages.append(await self._execute_read_tool(call))
                    continue

                try:
                    parsed = _parse_json_object(str(message.get("content") or ""))
                    return self.result_type.model_validate(parsed), self._trace("destroyed")
                except (ValueError, ValidationError) as exc:
                    # Give the model one bounded opportunity to repair malformed
                    # structured output without losing the evidence it collected.
                    self._messages.append(
                        {
                            "role": "user",
                            "content": f"Return valid JSON matching the required schema. Validation error: {exc}",
                        }
                    )
            raise SubagentRuntimeError(f"{self.role} exceeded {self.max_steps} steps")
        except Exception as exc:
            error = exc
            raise
        finally:
            trace = self._trace("failed" if error else "destroyed", error=str(error) if error else None)
            self._messages.clear()
            self._last_trace = trace

    def _trace(self, status: str, *, error: str | None = None) -> SubagentTrace:
        return SubagentTrace(
            agent_id=self.agent_id,
            role=self.role,
            status=status,  # type: ignore[arg-type]
            tool_calls=self._tool_calls,
            error=error,
        )

    async def _execute_read_tool(self, call: dict[str, Any]) -> dict[str, Any]:
        call_id = str(call.get("id") or uuid4())
        function = call.get("function") or {}
        name = str(function.get("name") or "")
        self._tool_calls += 1
        try:
            arguments = _parse_arguments(function.get("arguments"))
            if name == "list_files":
                result = await asyncio.to_thread(
                    list_files,
                    arguments.get("path", "."),
                    workspace_root=self.workspace_root,
                    recursive=bool(arguments.get("recursive", False)),
                    limit=min(int(arguments.get("limit", 500)), 1_000),
                )
            elif name == "read_file":
                result = await asyncio.to_thread(
                    read_file,
                    str(arguments.get("path") or ""),
                    workspace_root=self.workspace_root,
                    max_bytes=500_000,
                )
            elif name == "search_files":
                result = await asyncio.to_thread(
                    search_files,
                    str(arguments.get("query") or ""),
                    str(arguments.get("glob") or "**/*"),
                    workspace_root=self.workspace_root,
                    limit=min(int(arguments.get("limit", 80)), 100),
                )
            else:
                result = {
                    "ok": False,
                    "tool": name,
                    "status": "error",
                    "error": {"code": "tool_not_allowed", "message": "subagent only has read tools"},
                }
        except Exception as exc:
            result = {
                "ok": False,
                "tool": name,
                "status": "error",
                "error": {"code": "tool_failed", "message": str(exc)},
            }

        rendered = json.dumps(result, ensure_ascii=False, default=str)
        if len(rendered) > self.max_result_chars:
            rendered = rendered[: self.max_result_chars] + "...[truncated]"
        return {"role": "tool", "tool_call_id": call_id, "content": rendered}


EXPLORER_PROMPT = """You are a read-only code exploration subagent.
Use only list_files, search_files, and read_file. Never propose edits.
Find relevant files, symbol definitions and calls, request entry points, covering tests,
and modules likely affected by a change. Every claim should cite a path and, when known,
a line number or symbol. Return JSON only with keys: relevant_files,
symbol_definitions, call_sites, entry_points, tests, impacted_modules, uncertainties.
Evidence items use: {"path": str, "line": int|null, "symbol": str|null, "detail": str}.
"""


IMPACT_PROMPT = """You are a read-only change impact analysis subagent.
Use repository evidence, not guesses. Do not write code. Analyze only the assigned focus.
Decide whether APIs, configuration models, database schema/migrations, CLI, service,
storage, callers, tests, or benchmarks must change. Produce concrete independent
workstreams with workspace-relative allowed_files; never use globs or directories.
Return JSON only with keys: api_changes, config_changes, database_changes,
database_migration_required, cli_changes, service_changes, storage_changes,
affected_callers, regression_risks, tests_to_run, workstreams, uncertainties.
Each workstream uses: {id, name, objective, allowed_files, context_files,
validation_commands}. Evidence items use the same shape as the explorer.
"""


IMPLEMENTER_PROMPT = """You are an implementation subagent that can inspect files but cannot write them.
Return a proposal only. Every changed path must be in allowed_files. Preserve existing
style, avoid unrelated refactors, and never weaken tests to hide a product defect.
For each changed file return its complete desired UTF-8 content; use null only for a
required deletion. Do not return a diff yourself: the parent harness will generate the
unified diff from verified snapshots. Return JSON only with keys: summary, changes,
tests_to_run, assumptions, blocked_reason. changes items use {path, content}.
"""


class ExplorerSubagent:
    def __init__(self, qwen: QwenClient, workspace_root: str | Path, *, max_steps: int = 6) -> None:
        self.runtime = StructuredSubagent(
            role="explorer",
            qwen=qwen,
            workspace_root=workspace_root,
            system_prompt=EXPLORER_PROMPT,
            result_type=ExplorationResult,
            max_steps=max_steps,
        )

    async def run(self, objective: str) -> tuple[ExplorationResult, SubagentTrace]:
        return await self.runtime.run({"objective": objective})


class ImpactSubagent:
    def __init__(self, qwen: QwenClient, workspace_root: str | Path, *, max_steps: int = 6) -> None:
        self.runtime = StructuredSubagent(
            role="impact",
            qwen=qwen,
            workspace_root=workspace_root,
            system_prompt=IMPACT_PROMPT,
            result_type=ImpactAnalysisResult,
            max_steps=max_steps,
        )

    async def run(
        self,
        objective: str,
        *,
        focus: str,
        exploration: ExplorationResult,
    ) -> tuple[ImpactAnalysisResult, SubagentTrace]:
        return await self.runtime.run(
            {
                "objective": objective,
                "focus": focus,
                "exploration": exploration.model_dump(mode="json"),
            }
        )


class ImplementerSubagent:
    def __init__(self, qwen: QwenClient, workspace_root: str | Path, *, max_steps: int = 8) -> None:
        self.runtime = StructuredSubagent(
            role="implementer",
            qwen=qwen,
            workspace_root=workspace_root,
            system_prompt=IMPLEMENTER_PROMPT,
            result_type=ImplementationDraft,
            max_steps=max_steps,
        )

    async def run(
        self,
        objective: str,
        assignment: WorkAssignment,
        *,
        exploration: ExplorationResult,
        impact: ImpactAnalysisResult,
        failure_feedback: dict[str, Any] | None = None,
        previous_draft: ImplementationDraft | None = None,
    ) -> tuple[ImplementationDraft, SubagentTrace]:
        return await self.runtime.run(
            {
                "objective": objective,
                "assignment": assignment.model_dump(mode="json"),
                "exploration": exploration.model_dump(mode="json"),
                "impact_summary": {
                    "regression_risks": impact.regression_risks,
                    "tests_to_run": impact.tests_to_run,
                },
                "failure_feedback": failure_feedback,
                "previous_draft": previous_draft.model_dump(mode="json") if previous_draft else None,
            }
        )


def _assistant_message(response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices") or []
    if not choices:
        raise SubagentRuntimeError("model response has no choices")
    raw = choices[0].get("message") or {}
    message: dict[str, Any] = {
        "role": "assistant",
        "content": raw.get("content") or "",
    }
    if raw.get("tool_calls"):
        message["tool_calls"] = raw["tool_calls"]
    return message


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw in (None, ""):
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("tool arguments must be an object")
    return value


def _parse_json_object(content: str) -> dict[str, Any]:
    value = content.strip()
    if value.startswith("```"):
        value = value.strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("subagent response does not contain a JSON object")
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("subagent response must be a JSON object")
    return parsed
