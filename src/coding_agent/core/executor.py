from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from rich.console import Console

from ..github import GitHubProjectRunner
from ..github.runner import GitHubRunnerError
from ..sandbox.line_guard import LineGuardError, validate_line_anchors
from ..sandbox.patch_workspace import PatchValidationError, PatchWorkspaceVerifier
from ..tools.file_tools import list_files, read_file, search_files
from ..tools.shell_tools import ConfirmationPolicy, run_command
from ..utils.diff import PatchDeclinedError, apply_patch_set, create_patch_set, rollback_patch

logger = logging.getLogger(__name__)

ToolMode = Literal["readonly", "write"]


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the workspace. Read-only and sandboxed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "recursive": {"type": "boolean", "default": False},
                    "limit": {"type": "integer", "default": 1000},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file from the workspace. Read-only and sandboxed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search workspace files using ripgrep. Read-only and sandboxed.",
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
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the workspace through Docker. If Docker is disabled, this tool asks the user to enable Docker for this command only. Captures stdout/stderr, classifies risk, and may ask for confirmation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string", "default": "."},
                    "timeout_seconds": {"type": "number", "default": 30},
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_prepare",
            "description": "Clone a public GitHub repository and generate a structured Docker run plan without installing or starting it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "force": {"type": "boolean", "default": False},
                },
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Modify files by generating and applying a confirmed unified diff from before/after snapshots. This is the only write tool.",
            "parameters": {
                "type": "object",
                "properties": {
                    "changes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {
                                    "type": ["string", "null"],
                                    "description": "Full desired file content, or null to delete the file.",
                                },
                                "anchors": {
                                    "type": "array",
                                    "description": "Optional LINE#ID anchors from read_file that must still match before applying.",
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
                    "validate_in_temp_workspace": {
                        "type": "boolean",
                        "default": True,
                        "description": "Apply the patch to a copied workspace first, run Docker validation, then apply to the real workspace.",
                    },
                    "validation_commands": {
                        "type": "array",
                        "description": "Optional compile/test commands to run in Docker against the temporary workspace.",
                        "items": {"type": "string"},
                    },
                    "validation_timeout_seconds": {
                        "type": "number",
                        "default": 120,
                        "description": "Timeout for each Docker validation command.",
                    },
                },
                "required": ["changes"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rollback_patch",
            "description": "Rollback a previously applied patch transaction.",
            "parameters": {
                "type": "object",
                "properties": {
                    "transaction_id": {"type": "string"},
                    "require_confirmation": {"type": "boolean", "default": True},
                },
                "required": ["transaction_id"],
                "additionalProperties": False,
            },
        },
    },
]


@dataclass(slots=True)
class ToolExecution:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    attempts: int
    retryable: bool = False


@dataclass(slots=True)
class ToolExecutor:
    workspace_root: Path
    mode: ToolMode = "write"
    shell_confirmation: ConfirmationPolicy = "high"
    patch_confirmation: bool = True
    max_file_bytes: int = 500_000
    console: Console | None = None
    patch_transactions: dict[str, Any] = field(default_factory=dict)
    active_tool_names: set[str] | None = None

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        disabled: set[str] = set()
        if self.mode == "readonly":
            disabled.update({"run_command", "apply_patch", "rollback_patch"})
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
                return ToolExecution(
                    name=name,
                    arguments=arguments,
                    result=result,
                    attempts=attempts,
                    retryable=False,
                )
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
            return self._error(name, "tool_not_allowed", f"tool is not enabled for this intent: {name}")

        if name == "list_files":
            return dict(
                list_files(
                    arguments.get("path", "."),
                    workspace_root=self.workspace_root,
                    recursive=bool(arguments.get("recursive", False)),
                    limit=int(arguments.get("limit", 1000)),
                )
            )

        if name == "read_file":
            path = arguments.get("path")
            if not isinstance(path, str) or not path:
                return self._error(name, "invalid_arguments", "read_file requires path")
            return dict(read_file(path, workspace_root=self.workspace_root, max_bytes=self.max_file_bytes))

        if name == "search_files":
            query = arguments.get("query")
            if not isinstance(query, str) or not query:
                return self._error(name, "invalid_arguments", "search_files requires query")
            glob = arguments.get("glob", "**/*")
            limit = int(arguments.get("limit", 80))
            return dict(search_files(query, str(glob or "**/*"), workspace_root=self.workspace_root, limit=limit))

        if name == "run_command":
            if self.mode == "readonly":
                return self._error(name, "tool_not_allowed", "run_command is disabled in readonly mode")
            command = arguments.get("command")
            if not isinstance(command, str) or not command:
                return self._error(name, "invalid_arguments", "run_command requires command")
            return dict(
                run_command(
                    command,
                    workspace_root=self.workspace_root,
                    cwd=arguments.get("cwd", "."),
                    timeout_seconds=float(arguments.get("timeout_seconds", 30)),
                    confirmation=self.shell_confirmation,
                    console=self.console,
                )
            )

        if name == "github_prepare":
            if self.mode == "readonly":
                return self._error(name, "tool_not_allowed", "github_prepare is disabled in readonly mode")
            url = arguments.get("url")
            if not isinstance(url, str) or not url:
                return self._error(name, "invalid_arguments", "github_prepare requires url")
            try:
                plan = GitHubProjectRunner(self.workspace_root, console=self.console).prepare(
                    url,
                    force=bool(arguments.get("force", False)),
                    confirm=False,
                )
            except GitHubRunnerError as exc:
                return self._error(name, "github_prepare_failed", str(exc))
            except Exception as exc:
                return self._error(name, "github_prepare_failed", str(exc))
            return {
                "ok": True,
                "tool": name,
                "status": "ok",
                "data": _project_run_plan_data(plan),
            }

        if name == "apply_patch":
            if self.mode == "readonly":
                return self._error(name, "tool_not_allowed", "apply_patch is disabled in readonly mode")
            changes = arguments.get("changes")
            if not isinstance(changes, list):
                return self._error(name, "invalid_arguments", "apply_patch requires changes list")

            mapping: dict[str, str | None] = {}
            line_anchors: list[dict[str, object]] = []
            for item in changes:
                if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                    return self._error(name, "invalid_arguments", "each change requires path")
                content = item.get("content")
                if content is not None and not isinstance(content, str):
                    return self._error(name, "invalid_arguments", "content must be string or null")
                mapping[item["path"]] = content
                anchors = item.get("anchors") or []
                if not isinstance(anchors, list):
                    return self._error(name, "invalid_arguments", "anchors must be an array")
                for anchor in anchors:
                    if not isinstance(anchor, dict):
                        return self._error(name, "invalid_arguments", "each anchor must be an object")
                    if "path" not in anchor:
                        anchor = {**anchor, "path": item["path"]}
                    line_anchors.append(anchor)

            try:
                if line_anchors:
                    validate_line_anchors(line_anchors, workspace_root=self.workspace_root)
                patch_set = create_patch_set(mapping, workspace_root=self.workspace_root)
                validation_data: dict[str, object] | None = None
                if bool(arguments.get("validate_in_temp_workspace", True)):
                    raw_commands = arguments.get("validation_commands")
                    if raw_commands is not None and not isinstance(raw_commands, list):
                        return self._error(name, "invalid_arguments", "validation_commands must be an array")
                    validation_commands = (
                        [str(command) for command in raw_commands if str(command).strip()]
                        if isinstance(raw_commands, list)
                        else None
                    )
                    verified = PatchWorkspaceVerifier(
                        self.workspace_root,
                        console=self.console,
                    ).validate_then_apply(
                        patch_set,
                        validation_commands=validation_commands,
                        validation_timeout_seconds=float(arguments.get("validation_timeout_seconds", 120)),
                        require_confirmation=bool(arguments.get("require_confirmation", self.patch_confirmation)),
                    )
                    transaction = verified.transaction
                    validation_data = verified.validation.as_dict()
                else:
                    transaction = apply_patch_set(
                        patch_set,
                        require_confirmation=bool(arguments.get("require_confirmation", self.patch_confirmation)),
                        console=self.console,
                    )
            except PatchDeclinedError as exc:
                return self._error(name, "user_declined", str(exc))
            except LineGuardError as exc:
                return self._error(name, "line_anchor_mismatch", str(exc))
            except PatchValidationError as exc:
                return self._error(name, "patch_validation_failed", str(exc))
            except Exception as exc:
                return self._error(name, "patch_failed", str(exc))

            self.patch_transactions[transaction.id] = transaction
            return {
                "ok": True,
                "tool": name,
                "status": "ok",
                "data": {
                    "transaction_id": transaction.id,
                    "patch_id": patch_set.id,
                    "paths": patch_set.paths(),
                    "diff": patch_set.unified_diff(),
                    "line_anchors_checked": len(line_anchors),
                    "preflight_validation": validation_data,
                },
            }

        if name == "rollback_patch":
            transaction_id = arguments.get("transaction_id")
            if not isinstance(transaction_id, str) or not transaction_id:
                return self._error(name, "invalid_arguments", "rollback_patch requires transaction_id")
            transaction = self.patch_transactions.get(transaction_id)
            if transaction is None:
                return self._error(name, "not_found", f"unknown patch transaction: {transaction_id}")
            try:
                rollback_transaction = rollback_patch(
                    transaction,
                    require_confirmation=bool(arguments.get("require_confirmation", self.patch_confirmation)),
                    console=self.console,
                )
            except PatchDeclinedError as exc:
                return self._error(name, "user_declined", str(exc))
            except Exception as exc:
                return self._error(name, "rollback_failed", str(exc))
            self.patch_transactions[rollback_transaction.id] = rollback_transaction
            return {
                "ok": True,
                "tool": name,
                "status": "ok",
                "data": {
                    "rollback_transaction_id": rollback_transaction.id,
                    "rolled_back_transaction_id": transaction_id,
                },
            }

        return self._error(name or "unknown", "tool_not_allowed", f"unknown or disallowed tool: {name}")

    def _is_retryable(self, result: dict[str, Any]) -> bool:
        if result.get("ok"):
            return False
        error = result.get("error") or {}
        return error.get("code") in {"timeout", "execution_error", "io_error", "ripgrep_error"}

    def _error(self, tool: str, code: str, message: str) -> dict[str, Any]:
        return {
            "ok": False,
            "tool": tool,
            "status": "error",
            "error": {"code": code, "message": message},
        }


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


def _project_run_plan_data(plan: Any) -> dict[str, Any]:
    return {
        "project_key": plan.project_key,
        "full_name": plan.full_name,
        "project_type": plan.project_type,
        "repo_dir": str(plan.repo_dir),
        "plan_path": str(plan.plan_path()),
        "env_file": str(plan.env_local_path()),
        "docker_image": plan.docker_image,
        "install_commands": list(plan.install_commands),
        "build_commands": list(plan.build_commands),
        "start_command": plan.start_command,
        "host_port": plan.host_port,
        "container_port": plan.container_port,
        "required_env": list(plan.required_env),
        "sensitive_env": list(plan.sensitive_env),
        "dependency_services": [service.model_dump(mode="json") for service in plan.dependency_services],
        "warnings": list(plan.warnings),
    }
