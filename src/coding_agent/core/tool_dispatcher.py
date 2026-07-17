from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from .context_manager import ChatMessage, ContextManager
from .executor import ToolExecutor, parse_tool_arguments
from .subagents.gateway import ParentSubagentGateway
from .tool_result_store import ToolResultArtifact, ToolResultStore

EventEmitter = Callable[[int, str, dict[str, Any]], None]


@dataclass(slots=True)
class ToolCallDispatcher:
    """Parse, route, log, and persist tool calls without owning any tool capability."""

    executor: ToolExecutor
    subagent_gateway: ParentSubagentGateway
    context_manager: ContextManager
    result_store: ToolResultStore
    emit: EventEmitter
    run_id: str = ""

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return [*self.executor.tool_schemas, *self.subagent_gateway.schemas]

    async def execute(
        self,
        tool_call: dict[str, Any],
        *,
        step: int,
        max_retries: int,
    ) -> tuple[ChatMessage, dict[str, Any]]:
        tool_call_id = str(tool_call.get("id") or "")
        function = tool_call.get("function") or {}
        name = str(function.get("name") or "")
        try:
            arguments = parse_tool_arguments(function.get("arguments"))
        except Exception as exc:
            result = _error(name or "unknown", "invalid_arguments", str(exc))
            self.emit(step, "tool_arguments_error", {"tool": name, "error": str(exc)})
            artifact = self._persist(tool_call_id, name or "unknown", {}, result, step)
            return self._message(tool_call_id, name, result, artifact), result

        self.emit(step, "tool_start", {"tool": name, "arguments": _redact_large(arguments)})
        if name in self.subagent_gateway.names:
            result = await self.subagent_gateway.execute(name, arguments)
            attempts = 1
        else:
            execution = await self.executor.execute(name, arguments, max_retries=max_retries)
            result = execution.result
            attempts = execution.attempts
        self.emit(
            step,
            "tool_finish",
            {"tool": name, "ok": result.get("ok"), "attempts": attempts, "error": result.get("error")},
        )
        artifact = self._persist(tool_call_id, name, arguments, result, step)
        return self._message(tool_call_id, name, result, artifact), result

    def _message(
        self,
        tool_call_id: str,
        name: str,
        result: dict[str, Any],
        artifact: ToolResultArtifact | None,
    ) -> ChatMessage:
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": self.context_manager.compact_tool_result(
                name,
                result,
                artifact=artifact.as_dict() if artifact else None,
            ),
        }

    def _persist(
        self,
        tool_call_id: str,
        name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        step: int,
    ) -> ToolResultArtifact | None:
        try:
            artifact = self.result_store.save(
                run_id=self.run_id or uuid.uuid4().hex,
                tool_call_id=tool_call_id,
                tool_name=name,
                arguments=arguments,
                result=result,
            )
            self.emit(step, "tool_result_stored", artifact.as_dict())
            return artifact
        except (OSError, ValueError) as exc:
            self.emit(step, "tool_result_store_failed", {"tool": name, "error": str(exc)})
            return None


def _error(tool: str, code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "tool": tool, "status": "error", "error": {"code": code, "message": message}}


def _redact_large(value: dict[str, Any]) -> dict[str, Any]:
    rendered = json.dumps(value, ensure_ascii=False, default=str)
    return value if len(rendered) <= 2_000 else {"_truncated": True, "chars": len(rendered)}
