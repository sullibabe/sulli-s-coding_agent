from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from rich.console import Console

from ...tools.shell_tools import ConfirmationPolicy


@dataclass(slots=True)
class ToolExecutionContext:
    """Per-call capabilities passed to a narrowly scoped tool subagent."""

    workspace_root: Path
    mode: str
    shell_confirmation: ConfirmationPolicy
    patch_confirmation: bool
    max_file_bytes: int
    console: Console | None
    patch_transactions: dict[str, Any]


class ToolSubagent(Protocol):
    """Deterministic capability worker used behind ToolExecutor's policy gate."""

    names: frozenset[str]

    def execute(self, name: str, arguments: dict[str, Any], context: ToolExecutionContext) -> dict[str, Any]:
        ...


def tool_error(tool: str, code: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "tool": tool,
        "status": "error",
        "error": {"code": code, "message": message},
    }
