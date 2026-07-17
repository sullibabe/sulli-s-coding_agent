from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ...models.qwen import QwenClient
from ..context_manager import ChatMessage, ContextManager
from ..planner import Plan, Planner
from ..reflector import Reflection, Reflector

EventEmitter = Callable[[int, str, dict[str, Any]], None]


@dataclass(slots=True)
class PlannerSubagent:
    """Bounded planning role with its own retry/fallback policy."""

    planner: Planner
    emit: EventEmitter

    async def run(self, *, user_request: str, workspace_root: Path, max_retries: int) -> Plan:
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 2):
            try:
                return await self.planner.generate_plan(user_request=user_request, workspace_root=workspace_root)
            except Exception as exc:
                last_exc = exc
                self.emit(0, "plan_retry", {"attempt": attempt, "error": str(exc)})
                await asyncio.sleep(min(2 ** (attempt - 1), 5))
        self.emit(0, "plan_failed", {"error": str(last_exc)})
        return Plan(
            goal=user_request,
            steps=("Proceed with tool-assisted investigation and completion.",),
            risks=(f"Planner failed: {last_exc}",),
            done_when="The user request has been handled.",
        )


@dataclass(slots=True)
class ActionSubagent:
    """Chooses the next tool call or response from the currently allowed tool surface."""

    qwen: QwenClient
    context_manager: ContextManager
    emit: EventEmitter

    async def run(
        self,
        *,
        messages: list[ChatMessage],
        tool_schemas: list[dict[str, Any]],
        step: int,
        max_retries: int,
    ) -> ChatMessage:
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 2):
            try:
                trimmed = self.context_manager.trim_messages(messages)
                self.emit(
                    step,
                    "llm_request",
                    {
                        "subagent": "action",
                        "attempt": attempt,
                        "messages": len(trimmed),
                        "estimated_tokens": self.context_manager.estimate_messages_tokens(trimmed),
                    },
                )
                response = await self.qwen.chat(
                    messages=trimmed,
                    tools=tool_schemas or None,
                    tool_choice="auto" if tool_schemas else None,
                    temperature=0.2,
                    max_tokens=1_800,
                )
                return assistant_message(response)
            except Exception as exc:
                last_exc = exc
                self.emit(step, "llm_retry", {"subagent": "action", "attempt": attempt, "error": str(exc)})
                await asyncio.sleep(min(2 ** (attempt - 1), 5))
        return {"role": "assistant", "content": f"I could not continue because the action subagent failed: {last_exc}"}


@dataclass(slots=True)
class ReflectorSubagent:
    """Observes one execution step and decides whether to continue or finish."""

    reflector: Reflector
    emit: EventEmitter

    async def run(
        self,
        *,
        messages: list[ChatMessage],
        tool_results: list[dict[str, Any]],
        step: int,
        max_retries: int,
    ) -> Reflection:
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 2):
            try:
                return await self.reflector.reflect(messages=messages, last_tool_results=tool_results, step=step)
            except Exception as exc:
                last_exc = exc
                self.emit(step, "reflection_retry", {"attempt": attempt, "error": str(exc)})
                await asyncio.sleep(min(2 ** (attempt - 1), 5))
        return Reflection(decision="continue", reason=f"Reflector subagent failed: {last_exc}")


@dataclass(slots=True)
class FinalizerSubagent:
    """Produces the final user-facing answer without access to tools."""

    qwen: QwenClient
    context_manager: ContextManager

    async def run(self, messages: list[ChatMessage]) -> str:
        final_messages = [
            *messages,
            {
                "role": "user",
                "content": "Finish now. Summarize what you did, mention verification, and note any remaining issues.",
            },
        ]
        try:
            response = await self.qwen.chat(
                messages=self.context_manager.trim_messages(final_messages),
                tools=None,
                tool_choice=None,
                temperature=0.2,
                max_tokens=1_200,
            )
            return str(assistant_message(response).get("content") or "")
        except Exception as exc:
            return f"Stopped after running the agent loop, but finalizer subagent failed: {exc}"


def assistant_message(response: dict[str, Any]) -> ChatMessage:
    choices = response.get("choices") or []
    if not choices:
        raise RuntimeError(f"model response did not contain choices: {response}")
    raw_message = choices[0].get("message") or {}
    message: ChatMessage = {
        "role": raw_message.get("role", "assistant"),
        "content": raw_message.get("content") or "",
    }
    if raw_message.get("tool_calls"):
        message["tool_calls"] = raw_message["tool_calls"]
    return message
