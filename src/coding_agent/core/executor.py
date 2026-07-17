from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from rich.console import Console

from ..tools.shell_tools import ConfirmationPolicy
from .tool_schemas import TOOL_SCHEMAS
from .tool_subagents import ToolExecutionContext, ToolSubagent, default_tool_subagents, index_tool_subagents, tool_error

logger = logging.getLogger(__name__)
ToolMode = Literal["readonly", "write"]


@dataclass(slots=True)
class ToolExecution:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    attempts: int
    retryable: bool = False


@dataclass(slots=True)
class ToolExecutor:
    """Thin policy/retry router over capability-scoped deterministic tool subagents."""

    workspace_root: Path
    mode: ToolMode = "write"
    shell_confirmation: ConfirmationPolicy = "high"
    patch_confirmation: bool = True
    max_file_bytes: int = 500_000
    console: Console | None = None
    patch_transactions: dict[str, Any] = field(default_factory=dict)
    active_tool_names: set[str] | None = None
    subagents: tuple[ToolSubagent, ...] = field(default_factory=default_tool_subagents)
    _by_name: dict[str, ToolSubagent] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).expanduser().resolve()
        self._by_name = index_tool_subagents(self.subagents)

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        disabled = {"run_command", "github_prepare", "apply_patch", "rollback_patch"} if self.mode == "readonly" else set()
        schemas = [schema for schema in TOOL_SCHEMAS if schema["function"]["name"] not in disabled]
        if self.active_tool_names is not None:
            schemas = [schema for schema in schemas if schema["function"]["name"] in self.active_tool_names]
        return schemas

    def set_active_tools(self, tool_names: tuple[str, ...] | None) -> None:
        self.active_tool_names = None if tool_names is None else set(tool_names)

    async def execute(self, name: str, arguments: dict[str, Any], *, max_retries: int = 1) -> ToolExecution:
        attempts = 0
        last_result: dict[str, Any] | None = None
        while attempts <= max_retries:
            attempts += 1
            result = await asyncio.to_thread(self._execute_once, name, arguments)
            last_result = result
            if result.get("ok") or not self._is_retryable(result):
                return ToolExecution(name=name, arguments=arguments, result=result, attempts=attempts)
            logger.info("tool retry name=%s attempt=%s result=%s", name, attempts, result.get("error"))
        assert last_result is not None
        return ToolExecution(
            name=name,
            arguments=arguments,
            result=last_result,
            attempts=attempts,
            retryable=self._is_retryable(last_result),
        )

    def _execute_once(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.active_tool_names is not None and name not in self.active_tool_names:
            return tool_error(name, "tool_not_allowed", f"tool is not enabled for this intent: {name}")
        subagent = self._by_name.get(name)
        if subagent is None:
            return tool_error(name or "unknown", "tool_not_allowed", f"unknown or disallowed tool: {name}")
        context = ToolExecutionContext(
            workspace_root=self.workspace_root,
            mode=self.mode,
            shell_confirmation=self.shell_confirmation,
            patch_confirmation=self.patch_confirmation,
            max_file_bytes=self.max_file_bytes,
            console=self.console,
            patch_transactions=self.patch_transactions,
        )
        return subagent.execute(name, arguments, context)

    @staticmethod
    def _is_retryable(result: dict[str, Any]) -> bool:
        if result.get("ok"):
            return False
        error = result.get("error") or {}
        return error.get("code") in {"timeout", "execution_error", "io_error", "ripgrep_error"}


def parse_tool_arguments(raw_arguments: Any) -> dict[str, Any]:
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if raw_arguments is None or raw_arguments == "":
        return {}
    if not isinstance(raw_arguments, str):
        raise ValueError("tool arguments must be a JSON object")
    value = json.loads(raw_arguments)
    if not isinstance(value, dict):
        raise ValueError("tool arguments must be a JSON object")
    return value
