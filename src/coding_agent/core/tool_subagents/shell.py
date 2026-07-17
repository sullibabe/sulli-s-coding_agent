from __future__ import annotations

from typing import Any

from ...tools.shell_tools import run_command
from .base import ToolExecutionContext, tool_error


class ShellToolSubagent:
    """Docker-backed command capability; confirmation remains in shell_tools."""

    names = frozenset({"run_command"})

    def execute(self, name: str, arguments: dict[str, Any], context: ToolExecutionContext) -> dict[str, Any]:
        if context.mode == "readonly":
            return tool_error(name, "tool_not_allowed", "run_command is disabled in readonly mode")
        command = arguments.get("command")
        if not isinstance(command, str) or not command:
            return tool_error(name, "invalid_arguments", "run_command requires command")
        return dict(
            run_command(
                command,
                workspace_root=context.workspace_root,
                cwd=arguments.get("cwd", "."),
                timeout_seconds=float(arguments.get("timeout_seconds", 30)),
                confirmation=context.shell_confirmation,
                console=context.console,
            )
        )
