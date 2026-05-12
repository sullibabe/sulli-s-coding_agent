from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypedDict

ToolStatus = Literal["ok", "error"]


class ToolError(TypedDict):
    code: str
    message: str


class ToolResult(TypedDict, total=False):
    ok: bool
    tool: str
    status: ToolStatus
    data: dict[str, Any]
    error: ToolError


def ok_result(tool: str, data: dict[str, Any]) -> ToolResult:
    return {
        "ok": True,
        "tool": tool,
        "status": "ok",
        "data": data,
    }


def error_result(tool: str, code: str, message: str) -> ToolResult:
    return {
        "ok": False,
        "tool": tool,
        "status": "error",
        "error": {
            "code": code,
            "message": message,
        },
    }


def normalize_workspace(workspace_root: str | Path | None) -> Path:
    return (Path.cwd() if workspace_root is None else Path(workspace_root)).expanduser().resolve()
