from __future__ import annotations

from typing import Any

from ...tools.file_tools import list_files, read_file, search_files
from .base import ToolExecutionContext, tool_error


class FilesystemToolSubagent:
    """Read-only workspace inspection capability."""

    names = frozenset({"list_files", "read_file", "search_files"})

    def execute(self, name: str, arguments: dict[str, Any], context: ToolExecutionContext) -> dict[str, Any]:
        if name == "list_files":
            return dict(
                list_files(
                    arguments.get("path", "."),
                    workspace_root=context.workspace_root,
                    recursive=bool(arguments.get("recursive", False)),
                    limit=int(arguments.get("limit", 1000)),
                )
            )
        if name == "read_file":
            path = arguments.get("path")
            if not isinstance(path, str) or not path:
                return tool_error(name, "invalid_arguments", "read_file requires path")
            return dict(read_file(path, workspace_root=context.workspace_root, max_bytes=context.max_file_bytes))
        query = arguments.get("query")
        if not isinstance(query, str) or not query:
            return tool_error(name, "invalid_arguments", "search_files requires query")
        glob = arguments.get("glob", "**/*")
        return dict(
            search_files(
                query,
                str(glob or "**/*"),
                workspace_root=context.workspace_root,
                limit=int(arguments.get("limit", 80)),
            )
        )
