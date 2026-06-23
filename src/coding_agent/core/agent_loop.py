from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from rich.console import Console

from ..models.qwen import QwenClient
from .completion_loop import CompletionPolicy, RalphCompletionLoop
from .context_manager import ChatMessage, ContextManager
from .executor import ToolExecutor, ToolMode, parse_tool_arguments
from .mcp_manager import MCPOnDemandManager, MCPSession
from .planner import Plan, Planner
from .reflector import Reflection, Reflector
from .tool_router import ToolProfile

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a pragmatic coding agent operating in a local workspace.

Loop:
1. Follow the plan.
2. Choose one or more tools when you need evidence or need to act.
3. Observe tool results.
4. Continue, retry with adjusted arguments, or finish.

Rules:
- Use tool calling for filesystem inspection, shell commands, and patches.
- Never invent file contents. Read/search before modifying.
- File writes are only allowed through apply_patch, which shows a unified diff and uses snapshots.
- Ask for tools only when needed; provide a final answer when the request is complete.
- If a tool fails, observe the error and choose a different approach before retrying.
"""


@dataclass(slots=True)
class AgentEvent:
    step: int
    event: str
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"step": self.step, "event": self.event, "detail": self.detail}


@dataclass(frozen=True, slots=True)
class AgentRunRequest:
    user_request: str
    workspace_root: Path
    mode: ToolMode = "write"
    tool_profile: ToolProfile | None = None
    completion_policy: CompletionPolicy | None = None
    max_steps: int = 12
    max_tool_retries: int = 1
    max_model_retries: int = 2


class CodingAgent:
    def __init__(
        self,
        *,
        workspace_root: str | Path | None = None,
        qwen: QwenClient | None = None,
        context_manager: ContextManager | None = None,
        mode: ToolMode = "write",
        max_steps: int = 12,
        max_tool_retries: int = 1,
        max_model_retries: int = 2,
        completion_policy: CompletionPolicy | None = None,
        console: Console | None = None,
        log_sink: Callable[[AgentEvent], None] | None = None,
    ) -> None:
        self.workspace_root = (Path.cwd() if workspace_root is None else Path(workspace_root)).expanduser().resolve()
        self.qwen = qwen or QwenClient()
        self.context_manager = context_manager or ContextManager()
        self.mode = mode
        self.max_steps = max_steps
        self.max_tool_retries = max_tool_retries
        self.max_model_retries = max_model_retries
        self.completion_loop = RalphCompletionLoop(completion_policy)
        self.console = console
        self.log_sink = log_sink
        self.planner = Planner(self.qwen)
        self.executor = ToolExecutor(
            workspace_root=self.workspace_root,
            mode=self.mode,
            console=self.console,
        )
        self.mcp_manager = MCPOnDemandManager(
            self.workspace_root,
            console=self.console,
        )
        self.reflector = Reflector(self.qwen, self.context_manager)
        self._events: list[AgentEvent] = []

    async def run(
        self,
        user_request: str,
        *,
        tool_profile: ToolProfile | None = None,
        completion_policy: CompletionPolicy | None = None,
    ) -> dict[str, Any]:
        request = AgentRunRequest(
            user_request=user_request,
            workspace_root=self.workspace_root,
            mode=self.mode,
            tool_profile=tool_profile,
            completion_policy=completion_policy,
            max_steps=self.max_steps,
            max_tool_retries=self.max_tool_retries,
            max_model_retries=self.max_model_retries,
        )
        return await self._run_request(request)

    async def _run_request(self, request: AgentRunRequest) -> dict[str, Any]:
        with self.mcp_manager.profile_session(request.tool_profile) as mcp_session:
            return await self._run_request_with_mcp(request, mcp_session)

    async def _run_request_with_mcp(self, request: AgentRunRequest, mcp_session: MCPSession) -> dict[str, Any]:
        self._events = []
        if request.completion_policy is not None:
            self.completion_loop = RalphCompletionLoop(request.completion_policy)
        self.executor.set_active_tools(request.tool_profile.tools if request.tool_profile else None)
        self._log(
            0,
            "agent_start",
            {
                "workspace": str(request.workspace_root),
                "mode": request.mode,
                "tool_profile": request.tool_profile.as_dict() if request.tool_profile else None,
                "mcp_session": mcp_session.as_dict(),
                "completion_policy": self.completion_loop.policy.as_dict(),
            },
        )

        plan = await self._generate_plan_with_retry(request)
        self._log(0, "plan_generated", plan.as_dict())

        messages: list[ChatMessage] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"User request:\n{request.user_request}\n\n"
                    f"Plan:\n{json.dumps(plan.as_dict(), ensure_ascii=False, indent=2)}"
                ),
            },
        ]

        reflections: list[dict[str, str]] = []
        all_tool_results: list[dict[str, Any]] = []
        final_answer = ""

        for step in range(1, request.max_steps + 1):
            self._log(step, "step_start", {"step": step})
            assistant_message = await self._model_step_with_retry(messages, step)
            messages.append(assistant_message)

            tool_calls = assistant_message.get("tool_calls") or []
            self._log(
                step,
                "assistant_message",
                {
                    "content_chars": len(assistant_message.get("content") or ""),
                    "tool_calls": [self._tool_name(call) for call in tool_calls],
                },
            )

            if not tool_calls:
                final_answer = str(assistant_message.get("content") or "")
                if final_answer.strip():
                    completion = self._assess_completion(
                        request=request,
                        plan=plan,
                        all_tool_results=all_tool_results,
                        last_tool_results=[],
                    )
                    self._log(step, "completion_assessment", completion.as_dict())
                    if completion.continue_required:
                        messages.append(self._completion_message(completion))
                        continue
                    self._log(step, "agent_done", {"reason": "assistant returned final answer"})
                    return self._result(
                        ok=True,
                        answer=final_answer,
                        plan=plan,
                        messages=messages,
                        reflections=reflections,
                    )

                reflection = Reflection(decision="continue", reason="Assistant returned empty message without tools.")
                reflections.append(reflection.as_dict())
                messages.append(self._reflection_message(reflection))
                continue

            tool_results: list[dict[str, Any]] = []
            for tool_call in tool_calls:
                tool_message, result = await self._execute_tool_call(tool_call, step, request)
                messages.append(tool_message)
                tool_results.append(result)
                all_tool_results.append(result)

            reflection = await self._reflect_with_retry(messages, tool_results, step)
            reflections.append(reflection.as_dict())
            self._log(step, "reflection", reflection.as_dict())

            if reflection.decision == "finish":
                completion = self._assess_completion(
                    request=request,
                    plan=plan,
                    all_tool_results=all_tool_results,
                    last_tool_results=tool_results,
                )
                self._log(step, "completion_assessment", completion.as_dict())
                if completion.continue_required:
                    messages.append(self._completion_message(completion))
                    continue
                final_answer = await self._finalize(messages, request)
                messages.append({"role": "assistant", "content": final_answer})
                self._log(step, "agent_done", {"reason": reflection.reason})
                return self._result(
                    ok=True,
                    answer=final_answer,
                    plan=plan,
                    messages=messages,
                    reflections=reflections,
                )

            messages.append(self._reflection_message(reflection))

        self._log(request.max_steps, "max_steps_reached", {"max_steps": request.max_steps})
        final_answer = await self._finalize(messages, request)
        messages.append({"role": "assistant", "content": final_answer})
        return self._result(ok=True, answer=final_answer, plan=plan, messages=messages, reflections=reflections)

    def _assess_completion(
        self,
        *,
        request: AgentRunRequest,
        plan: Plan,
        all_tool_results: list[dict[str, Any]],
        last_tool_results: list[dict[str, Any]],
    ):
        return self.completion_loop.assess_finish(
            user_request=request.user_request,
            plan=plan.as_dict(),
            all_tool_results=all_tool_results,
            last_tool_results=last_tool_results,
        )

    def _completion_message(self, completion: Any) -> ChatMessage:
        return {
            "role": "user",
            "content": (
                "Ralph completion self-check: do not finish yet.\n"
                f"completion={completion.completion_percent}%\n"
                f"iteration={completion.iteration}\n"
                f"remaining_gaps={list(completion.remaining_gaps)}\n"
                "Continue by addressing the remaining gaps. If a gap is impossible, explain why and provide evidence."
            ),
        }

    async def _generate_plan_with_retry(self, request: AgentRunRequest) -> Plan:
        last_exc: Exception | None = None
        for attempt in range(1, request.max_model_retries + 2):
            try:
                return await self.planner.generate_plan(
                    user_request=request.user_request,
                    workspace_root=request.workspace_root,
                )
            except Exception as exc:
                last_exc = exc
                self._log(0, "plan_retry", {"attempt": attempt, "error": str(exc)})
                await asyncio.sleep(min(2 ** (attempt - 1), 5))

        assert last_exc is not None
        self._log(0, "plan_failed", {"error": str(last_exc)})
        return Plan(
            goal=request.user_request,
            steps=("Proceed with tool-assisted investigation and completion.",),
            risks=(f"Planner failed: {last_exc}",),
            done_when="The user request has been handled.",
        )

    async def _model_step_with_retry(self, messages: list[ChatMessage], step: int) -> ChatMessage:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_model_retries + 2):
            try:
                trimmed = self.context_manager.trim_messages(messages)
                self._log(
                    step,
                    "llm_request",
                    {
                        "attempt": attempt,
                        "messages": len(trimmed),
                        "estimated_tokens": self.context_manager.estimate_messages_tokens(trimmed),
                    },
                )
                response = await self.qwen.chat(
                    messages=trimmed,
                    tools=self.executor.tool_schemas,
                    tool_choice="auto",
                    temperature=0.2,
                    max_tokens=1_800,
                )
                return self._assistant_message(response)
            except Exception as exc:
                last_exc = exc
                self._log(step, "llm_retry", {"attempt": attempt, "error": str(exc)})
                await asyncio.sleep(min(2 ** (attempt - 1), 5))

        assert last_exc is not None
        return {
            "role": "assistant",
            "content": f"I could not continue because the model call failed: {last_exc}",
        }

    async def _execute_tool_call(
        self,
        tool_call: dict[str, Any],
        step: int,
        request: AgentRunRequest,
    ) -> tuple[ChatMessage, dict[str, Any]]:
        tool_call_id = str(tool_call.get("id") or "")
        function = tool_call.get("function") or {}
        name = str(function.get("name") or "")

        try:
            arguments = parse_tool_arguments(function.get("arguments"))
        except Exception as exc:
            result = self._tool_error(name or "unknown", "invalid_arguments", str(exc))
            self._log(step, "tool_arguments_error", {"tool": name, "error": str(exc)})
            return self._tool_message(tool_call_id, name, result), result

        self._log(step, "tool_start", {"tool": name, "arguments": self._redact_large(arguments)})
        execution = await self.executor.execute(name, arguments, max_retries=request.max_tool_retries)
        result = execution.result
        self._log(
            step,
            "tool_finish",
            {
                "tool": name,
                "ok": result.get("ok"),
                "attempts": execution.attempts,
                "error": result.get("error"),
            },
        )
        return self._tool_message(tool_call_id, name, result), result

    async def _reflect_with_retry(
        self,
        messages: list[ChatMessage],
        tool_results: list[dict[str, Any]],
        step: int,
    ) -> Reflection:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_model_retries + 2):
            try:
                return await self.reflector.reflect(messages=messages, last_tool_results=tool_results, step=step)
            except Exception as exc:
                last_exc = exc
                self._log(step, "reflection_retry", {"attempt": attempt, "error": str(exc)})
                await asyncio.sleep(min(2 ** (attempt - 1), 5))

        return Reflection(decision="continue", reason=f"Reflector failed: {last_exc}")

    async def _finalize(self, messages: list[ChatMessage], request: AgentRunRequest) -> str:
        final_messages = [
            *messages,
            {
                "role": "user",
                "content": "Finish now. Summarize what you did, mention verification, and note any remaining issues.",
            },
        ]
        trimmed = self.context_manager.trim_messages(final_messages)
        try:
            response = await self.qwen.chat(messages=trimmed, tools=None, tool_choice=None, temperature=0.2, max_tokens=1_200)
            return str(self._assistant_message(response).get("content") or "")
        except Exception as exc:
            return f"Stopped after running the agent loop, but final summarization failed: {exc}"

    def _assistant_message(self, response: dict[str, Any]) -> ChatMessage:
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

    def _tool_message(self, tool_call_id: str, name: str, result: dict[str, Any]) -> ChatMessage:
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": self.context_manager.compact_tool_result(name, result),
        }

    def _reflection_message(self, reflection: Reflection) -> ChatMessage:
        return {
            "role": "user",
            "content": (
                "Reflection:\n"
                f"decision={reflection.decision}\n"
                f"reason={reflection.reason}\n"
                f"next_step={reflection.next_step or 'Continue according to the plan.'}"
            ),
        }

    def _tool_name(self, tool_call: dict[str, Any]) -> str:
        return str((tool_call.get("function") or {}).get("name") or "")

    def _tool_error(self, tool: str, code: str, message: str) -> dict[str, Any]:
        return {"ok": False, "tool": tool, "status": "error", "error": {"code": code, "message": message}}

    def _result(
        self,
        *,
        ok: bool,
        answer: str,
        plan: Plan,
        messages: list[ChatMessage],
        reflections: list[dict[str, str]],
    ) -> dict[str, Any]:
        return {
            "ok": ok,
            "answer": answer,
            "plan": plan.as_dict(),
            "logs": [event.as_dict() for event in self._events],
            "reflections": reflections,
            "steps": max((event.step for event in self._events), default=0),
            "messages": messages,
        }

    def _log(self, step: int, event: str, detail: dict[str, Any] | None = None) -> None:
        agent_event = AgentEvent(step=step, event=event, detail=detail or {})
        self._events.append(agent_event)
        logger.info("coding_agent.%s step=%s detail=%s", event, step, agent_event.detail)
        if self.log_sink is not None:
            self.log_sink(agent_event)

    def _redact_large(self, value: dict[str, Any]) -> dict[str, Any]:
        rendered = json.dumps(value, ensure_ascii=False, default=str)
        if len(rendered) <= 2_000:
            return value
        return {"_truncated": True, "chars": len(rendered)}


class ReadOnlyAgent(CodingAgent):
    def __init__(self, **kwargs: Any) -> None:
        kwargs["mode"] = "readonly"
        super().__init__(**kwargs)

    async def ask(self, question: str) -> dict[str, Any]:
        return await self.run(question)


async def answer_question(
    question: str,
    *,
    workspace_root: str | Path | None = None,
    qwen: QwenClient | None = None,
    context_manager: ContextManager | None = None,
    mode: ToolMode = "readonly",
) -> dict[str, Any]:
    agent = CodingAgent(
        workspace_root=workspace_root,
        qwen=qwen,
        context_manager=context_manager,
        mode=mode,
    )
    return await agent.run(question)
