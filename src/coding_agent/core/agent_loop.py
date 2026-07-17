from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from rich.console import Console

from ..config.loader import ConfigError, ContextConfig, SubagentsConfig, load_config
from ..models.qwen import QwenClient
from .completion_loop import CompletionPolicy, RalphCompletionLoop
from .context_manager import ChatMessage, ContextManager
from .executor import ToolExecutor, ToolMode
from .mcp_manager import MCPOnDemandManager, MCPSession
from .planner import Plan, Planner
from .reflector import Reflection, Reflector
from .subagents import (
    ActionSubagent,
    FinalizerSubagent,
    ParentSubagentGateway,
    PlannerSubagent,
    ReflectorSubagent,
    SubagentOrchestrator,
)
from .tool_dispatcher import ToolCallDispatcher
from .tool_result_store import ToolResultStore
from .tool_router import ToolProfile

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a pragmatic coding agent operating in a local workspace.

The parent harness coordinates four bounded roles:
1. Planner creates the execution plan.
2. Action chooses the next allowed tool or produces an answer.
3. Executor routes calls to capability-scoped tool/subagents.
4. Reflector evaluates observations and decides whether to continue.

Rules:
- Use tool calling for filesystem inspection, shell commands, and patches.
- Never invent file contents. Read/search before modifying.
- File writes are only allowed through parent-owned patch tools, which show a unified diff and use snapshots.
- For multi-file changes, prefer delegate_change. It returns a candidate diff without modifying the real workspace.
- For broad read-only repository questions, delegate_analysis returns structured code and impact evidence.
- A delegated candidate can only reach the real workspace through apply_candidate_patch, owned by the parent
  harness and guarded by validation, security review, snapshots, and user confirmation.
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
    """Thin Planner/Action/Executor/Reflector state machine."""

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
        subagents_enabled: bool | None = None,
        subagent_orchestrator: SubagentOrchestrator | None = None,
        console: Console | None = None,
        log_sink: Callable[[AgentEvent], None] | None = None,
    ) -> None:
        self.workspace_root = (Path.cwd() if workspace_root is None else Path(workspace_root)).expanduser().resolve()
        self.qwen = qwen or QwenClient()
        context_config = _load_context_config(self.workspace_root)
        self.context_manager = context_manager or ContextManager(
            max_context_tokens=context_config.max_context_tokens,
            recent_tool_results_to_keep=context_config.recent_tool_results_to_keep,
        )
        self.mode = mode
        self.max_steps = max_steps
        self.max_tool_retries = max_tool_retries
        self.max_model_retries = max_model_retries
        self.completion_loop = RalphCompletionLoop(completion_policy)
        self.console = console
        self.log_sink = log_sink
        self._events: list[AgentEvent] = []
        self._active_run_id = ""

        self.planner = Planner(self.qwen)
        self.reflector = Reflector(self.qwen, self.context_manager)
        self.planner_subagent = PlannerSubagent(self.planner, self._log)
        self.action_subagent = ActionSubagent(self.qwen, self.context_manager, self._log)
        self.reflector_subagent = ReflectorSubagent(self.reflector, self._log)
        self.finalizer_subagent = FinalizerSubagent(self.qwen, self.context_manager)

        self.executor = ToolExecutor(workspace_root=self.workspace_root, mode=mode, console=console)
        self.mcp_manager = MCPOnDemandManager(self.workspace_root, console=console)
        subagent_config = _load_subagent_config(self.workspace_root)
        enabled = subagent_config.enabled if subagents_enabled is None else subagents_enabled
        self.subagent_orchestrator = subagent_orchestrator
        if self.subagent_orchestrator is None and enabled:
            self.subagent_orchestrator = _create_repository_orchestrator(
                qwen=self.qwen,
                workspace_root=self.workspace_root,
                config=subagent_config,
                console=console,
            )
        self.subagent_gateway = ParentSubagentGateway(
            workspace_root=self.workspace_root,
            executor=self.executor,
            mode=mode,
            orchestrator=self.subagent_orchestrator,
            console=console,
        )
        self.tool_dispatcher = ToolCallDispatcher(
            executor=self.executor,
            subagent_gateway=self.subagent_gateway,
            context_manager=self.context_manager,
            result_store=ToolResultStore(self.workspace_root, context_config.tool_results_dir),
            emit=self._log,
        )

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

    def set_mode(self, mode: ToolMode) -> None:
        self.mode = mode
        self.executor.mode = mode
        self.subagent_gateway.mode = mode
        if mode == "write" and self.subagent_orchestrator is None:
            config = _load_subagent_config(self.workspace_root)
            if config.enabled:
                self.subagent_orchestrator = _create_repository_orchestrator(
                    qwen=self.qwen,
                    workspace_root=self.workspace_root,
                    config=config,
                    console=self.console,
                )
                self.subagent_gateway.orchestrator = self.subagent_orchestrator

    async def _run_request(self, request: AgentRunRequest) -> dict[str, Any]:
        with self.mcp_manager.profile_session(request.tool_profile) as mcp_session:
            return await self._run_request_with_mcp(request, mcp_session)

    async def _run_request_with_mcp(self, request: AgentRunRequest, mcp_session: MCPSession) -> dict[str, Any]:
        self._events = []
        self._active_run_id = uuid.uuid4().hex
        self.tool_dispatcher.run_id = self._active_run_id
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
        plan = await self.planner_subagent.run(
            user_request=request.user_request,
            workspace_root=request.workspace_root,
            max_retries=request.max_model_retries,
        )
        self._log(0, "plan_generated", plan.as_dict())
        messages = _initial_messages(request.user_request, plan)
        reflections: list[dict[str, str]] = []
        all_tool_results: list[dict[str, Any]] = []

        for step in range(1, request.max_steps + 1):
            self._log(step, "step_start", {"step": step})
            assistant_message = await self.action_subagent.run(
                messages=messages,
                tool_schemas=self.tool_dispatcher.schemas,
                step=step,
                max_retries=request.max_model_retries,
            )
            messages.append(assistant_message)
            tool_calls = assistant_message.get("tool_calls") or []
            self._log(
                step,
                "assistant_message",
                {
                    "content_chars": len(assistant_message.get("content") or ""),
                    "tool_calls": [_tool_name(call) for call in tool_calls],
                },
            )
            if not tool_calls:
                final_answer = str(assistant_message.get("content") or "")
                if final_answer.strip():
                    completion = self._assess_completion(request, plan, all_tool_results, [])
                    self._log(step, "completion_assessment", completion.as_dict())
                    if completion.continue_required:
                        messages.append(_completion_message(completion))
                        continue
                    self._log(step, "agent_done", {"reason": "action subagent returned final answer"})
                    return self._result(True, final_answer, plan, messages, reflections)
                reflection = Reflection(decision="continue", reason="Action subagent returned an empty message.")
                reflections.append(reflection.as_dict())
                messages.append(_reflection_message(reflection))
                continue

            tool_results: list[dict[str, Any]] = []
            for tool_call in tool_calls:
                tool_message, result = await self._execute_tool_call(tool_call, step, request)
                messages.append(tool_message)
                tool_results.append(result)
                all_tool_results.append(result)
            reflection = await self.reflector_subagent.run(
                messages=messages,
                tool_results=tool_results,
                step=step,
                max_retries=request.max_model_retries,
            )
            reflections.append(reflection.as_dict())
            self._log(step, "reflection", reflection.as_dict())
            if reflection.decision == "finish":
                completion = self._assess_completion(request, plan, all_tool_results, tool_results)
                self._log(step, "completion_assessment", completion.as_dict())
                if completion.continue_required:
                    messages.append(_completion_message(completion))
                    continue
                final_answer = await self.finalizer_subagent.run(messages)
                messages.append({"role": "assistant", "content": final_answer})
                self._log(step, "agent_done", {"reason": reflection.reason})
                return self._result(True, final_answer, plan, messages, reflections)
            messages.append(_reflection_message(reflection))

        self._log(request.max_steps, "max_steps_reached", {"max_steps": request.max_steps})
        final_answer = await self.finalizer_subagent.run(messages)
        messages.append({"role": "assistant", "content": final_answer})
        return self._result(True, final_answer, plan, messages, reflections)

    async def _execute_tool_call(
        self,
        tool_call: dict[str, Any],
        step: int,
        request: AgentRunRequest,
    ) -> tuple[ChatMessage, dict[str, Any]]:
        self.tool_dispatcher.run_id = self._active_run_id or self.tool_dispatcher.run_id
        return await self.tool_dispatcher.execute(tool_call, step=step, max_retries=request.max_tool_retries)

    def _tool_schemas(self) -> list[dict[str, Any]]:
        return self.tool_dispatcher.schemas

    def _assess_completion(
        self,
        request: AgentRunRequest,
        plan: Plan,
        all_tool_results: list[dict[str, Any]],
        last_tool_results: list[dict[str, Any]],
    ) -> Any:
        return self.completion_loop.assess_finish(
            user_request=request.user_request,
            plan=plan.as_dict(),
            all_tool_results=all_tool_results,
            last_tool_results=last_tool_results,
        )

    def _result(
        self,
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


class ReadOnlyAgent(CodingAgent):
    def __init__(self, **kwargs: Any) -> None:
        kwargs["mode"] = "readonly"
        super().__init__(**kwargs)

    async def ask(self, question: str) -> dict[str, Any]:
        return await self.run(question)


def _initial_messages(user_request: str, plan: Plan) -> list[ChatMessage]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"User request:\n{user_request}\n\nPlan:\n{json.dumps(plan.as_dict(), ensure_ascii=False, indent=2)}",
        },
    ]


def _completion_message(completion: Any) -> ChatMessage:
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


def _reflection_message(reflection: Reflection) -> ChatMessage:
    return {
        "role": "user",
        "content": (
            "Reflection:\n"
            f"decision={reflection.decision}\n"
            f"reason={reflection.reason}\n"
            f"next_step={reflection.next_step or 'Continue according to the plan.'}"
        ),
    }


def _tool_name(tool_call: dict[str, Any]) -> str:
    return str((tool_call.get("function") or {}).get("name") or "")


def _create_repository_orchestrator(
    *,
    qwen: QwenClient,
    workspace_root: Path,
    config: SubagentsConfig,
    console: Console | None,
) -> SubagentOrchestrator:
    return SubagentOrchestrator(
        qwen=qwen,
        workspace_root=workspace_root,
        max_parallel=config.max_parallel,
        max_steps=config.max_steps,
        max_rework_rounds=config.max_rework_rounds,
        validation_timeout_seconds=config.validation_timeout_seconds,
        max_output_chars=config.max_output_chars,
        console=console,
    )


def _load_subagent_config(workspace_root: Path) -> SubagentsConfig:
    try:
        return load_config(workspace_root).subagents
    except ConfigError:
        return SubagentsConfig()


def _load_context_config(workspace_root: Path) -> ContextConfig:
    try:
        return load_config(workspace_root).context
    except ConfigError:
        return ContextConfig()


async def answer_question(
    question: str,
    *,
    workspace_root: str | Path | None = None,
    qwen: QwenClient | None = None,
    context_manager: ContextManager | None = None,
    mode: ToolMode = "readonly",
) -> dict[str, Any]:
    agent = CodingAgent(workspace_root=workspace_root, qwen=qwen, context_manager=context_manager, mode=mode)
    return await agent.run(question)
