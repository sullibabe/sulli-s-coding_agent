from __future__ import annotations

from .base import ToolSubagent
from .filesystem import FilesystemToolSubagent
from .github import GitHubToolSubagent
from .patch import PatchToolSubagent
from .shell import ShellToolSubagent


def default_tool_subagents() -> tuple[ToolSubagent, ...]:
    return (
        FilesystemToolSubagent(),
        ShellToolSubagent(),
        GitHubToolSubagent(),
        PatchToolSubagent(),
    )


def index_tool_subagents(subagents: tuple[ToolSubagent, ...]) -> dict[str, ToolSubagent]:
    indexed: dict[str, ToolSubagent] = {}
    for subagent in subagents:
        for name in subagent.names:
            if name in indexed:
                raise ValueError(f"duplicate tool subagent registration: {name}")
            indexed[name] = subagent
    return indexed
