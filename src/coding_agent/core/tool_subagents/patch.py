from __future__ import annotations

from typing import Any

from ...sandbox.line_guard import LineGuardError, validate_line_anchors
from ...sandbox.patch_workspace import PatchValidationError, PatchWorkspaceVerifier
from ...utils.diff import PatchDeclinedError, apply_patch_set, create_patch_set, rollback_patch
from .base import ToolExecutionContext, tool_error


class PatchToolSubagent:
    """Patch preparation/validation worker; every real write still requires parent/user policy."""

    names = frozenset({"apply_patch", "rollback_patch"})

    def execute(self, name: str, arguments: dict[str, Any], context: ToolExecutionContext) -> dict[str, Any]:
        if context.mode == "readonly":
            return tool_error(name, "tool_not_allowed", f"{name} is disabled in readonly mode")
        if name == "rollback_patch":
            return self._rollback(arguments, context)
        return self._apply(arguments, context)

    def _apply(self, arguments: dict[str, Any], context: ToolExecutionContext) -> dict[str, Any]:
        name = "apply_patch"
        changes = arguments.get("changes")
        if not isinstance(changes, list):
            return tool_error(name, "invalid_arguments", "apply_patch requires changes list")

        mapping: dict[str, str | None] = {}
        line_anchors: list[dict[str, object]] = []
        for item in changes:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                return tool_error(name, "invalid_arguments", "each change requires path")
            content = item.get("content")
            if content is not None and not isinstance(content, str):
                return tool_error(name, "invalid_arguments", "content must be string or null")
            mapping[item["path"]] = content
            anchors = item.get("anchors") or []
            if not isinstance(anchors, list):
                return tool_error(name, "invalid_arguments", "anchors must be an array")
            for anchor in anchors:
                if not isinstance(anchor, dict):
                    return tool_error(name, "invalid_arguments", "each anchor must be an object")
                line_anchors.append(anchor if "path" in anchor else {**anchor, "path": item["path"]})

        try:
            if line_anchors:
                validate_line_anchors(line_anchors, workspace_root=context.workspace_root)
            patch_set = create_patch_set(mapping, workspace_root=context.workspace_root)
            transaction, validation_data = self._validate_and_apply(patch_set, arguments, context)
        except PatchDeclinedError as exc:
            return tool_error(name, "user_declined", str(exc))
        except LineGuardError as exc:
            return tool_error(name, "line_anchor_mismatch", str(exc))
        except PatchValidationError as exc:
            return tool_error(name, "patch_validation_failed", str(exc))
        except Exception as exc:
            return tool_error(name, "patch_failed", str(exc))

        context.patch_transactions[transaction.id] = transaction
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

    @staticmethod
    def _validate_and_apply(patch_set: Any, arguments: dict[str, Any], context: ToolExecutionContext) -> tuple[Any, Any]:
        require_confirmation = bool(arguments.get("require_confirmation", context.patch_confirmation))
        if not bool(arguments.get("validate_in_temp_workspace", True)):
            return (
                apply_patch_set(patch_set, require_confirmation=require_confirmation, console=context.console),
                None,
            )
        raw_commands = arguments.get("validation_commands")
        if raw_commands is not None and not isinstance(raw_commands, list):
            raise ValueError("validation_commands must be an array")
        commands = [str(command) for command in raw_commands or [] if str(command).strip()]
        verified = PatchWorkspaceVerifier(context.workspace_root, console=context.console).validate_then_apply(
            patch_set,
            validation_commands=commands or None,
            validation_timeout_seconds=float(arguments.get("validation_timeout_seconds", 120)),
            require_confirmation=require_confirmation,
        )
        return verified.transaction, verified.validation.as_dict()

    @staticmethod
    def _rollback(arguments: dict[str, Any], context: ToolExecutionContext) -> dict[str, Any]:
        name = "rollback_patch"
        transaction_id = arguments.get("transaction_id")
        if not isinstance(transaction_id, str) or not transaction_id:
            return tool_error(name, "invalid_arguments", "rollback_patch requires transaction_id")
        transaction = context.patch_transactions.get(transaction_id)
        if transaction is None:
            return tool_error(name, "not_found", f"unknown patch transaction: {transaction_id}")
        try:
            rollback_transaction = rollback_patch(
                transaction,
                require_confirmation=bool(arguments.get("require_confirmation", context.patch_confirmation)),
                console=context.console,
            )
        except PatchDeclinedError as exc:
            return tool_error(name, "user_declined", str(exc))
        except Exception as exc:
            return tool_error(name, "rollback_failed", str(exc))
        context.patch_transactions[rollback_transaction.id] = rollback_transaction
        return {
            "ok": True,
            "tool": name,
            "status": "ok",
            "data": {
                "rollback_transaction_id": rollback_transaction.id,
                "rolled_back_transaction_id": transaction_id,
            },
        }
