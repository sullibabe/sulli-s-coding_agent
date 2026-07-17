from __future__ import annotations

from typing import Any


def _tool(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _tool(
        "list_files",
        "List files in the workspace. Read-only and sandboxed.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": "."},
                "recursive": {"type": "boolean", "default": False},
                "limit": {"type": "integer", "default": 1000},
            },
            "additionalProperties": False,
        },
    ),
    _tool(
        "read_file",
        "Read a UTF-8 text file from the workspace. Read-only and sandboxed.",
        {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    _tool(
        "search_files",
        "Search workspace files using ripgrep. Read-only and sandboxed.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "glob": {"type": "string", "default": "**/*"},
                "limit": {"type": "integer", "default": 80},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    _tool(
        "run_command",
        "Run a shell command in the workspace through Docker with risk classification, timeout, and confirmation.",
        {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "cwd": {"type": "string", "default": "."},
                "timeout_seconds": {"type": "number", "default": 30},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    ),
    _tool(
        "github_prepare",
        "Clone a public GitHub repository and generate a Docker run plan without installing or starting it.",
        {
            "type": "object",
            "properties": {"url": {"type": "string"}, "force": {"type": "boolean", "default": False}},
            "required": ["url"],
            "additionalProperties": False,
        },
    ),
    _tool(
        "apply_patch",
        "Apply a confirmed unified diff from before/after snapshots, optionally after isolated Docker validation.",
        {
            "type": "object",
            "properties": {
                "changes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": ["string", "null"]},
                            "anchors": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "path": {"type": "string"},
                                        "line_no": {"type": "integer"},
                                        "line_id": {"type": "string"},
                                        "expected": {"type": "string"},
                                    },
                                    "required": ["path", "line_no", "line_id"],
                                    "additionalProperties": True,
                                },
                            },
                        },
                        "required": ["path", "content"],
                        "additionalProperties": False,
                    },
                },
                "require_confirmation": {"type": "boolean", "default": True},
                "validate_in_temp_workspace": {"type": "boolean", "default": True},
                "validation_commands": {"type": "array", "items": {"type": "string"}},
                "validation_timeout_seconds": {"type": "number", "default": 120},
            },
            "required": ["changes"],
            "additionalProperties": False,
        },
    ),
    _tool(
        "rollback_patch",
        "Rollback a previously applied patch transaction.",
        {
            "type": "object",
            "properties": {
                "transaction_id": {"type": "string"},
                "require_confirmation": {"type": "boolean", "default": True},
            },
            "required": ["transaction_id"],
            "additionalProperties": False,
        },
    ),
]
