from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from rich.console import Console

from ..config.loader import ConfigError, ContextConfig, SubagentsConfig, load_config
from ..models.qwen import QwenClient
from ..utils.diff import PatchDeclinedError, apply_patch_set
from ..sandbox.rollback import RollbackManager, SnapshotError
from .completion_loop import CompletionPolicy, RalphCompletionLoop
from .context_manager import ChatMessage, ContextManager
from .executor import ToolExecutor, ToolMode, parse_tool_arguments
from .mcp_manager import MCPOnDemandManager, MCPSession
from .planner import Plan, Planner
from .reflector import Reflection, Reflector
from .subagents import SUBAGENT_TOOL_SCHEMAS, CandidatePatch, SubagentOrchestrator, SubagentOrchestratorError
from .tool_router import ToolProfile
from .tool_result_store import ToolResultArtifact, ToolResultStore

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
- File writes are only allowed through parent-owned patch tools, which show a unified diff and use snapshots.
- For multi-file changes, prefer delegate_change. It creates ephemeral read/analysis/implementation/review
  workers and returns a candidate diff without modifying the real workspace.
- For broad read-only repository questions, delegate_analysis returns structured code and impact evidence.
- A delegated candidate can only reach the real workspace through apply_candidate_patch, owned by the
  parent agent and guarded by validation, security review, snapshots, and user confirmation.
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
        self.tool_result_store = ToolResultStore(self.workspace_root, context_config.tool_results_dir)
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
        subagent_config = _load_subagent_config(self.workspace_root)
        enabled = subagent_config.enabled if subagents_enabled is None else subagents_enabled
        self.subagent_orchestrator = subagent_orchestrator
        if self.subagent_orchestrator is None and enabled:
            self.subagent_orchestrator = SubagentOrchestrator(
                qwen=self.qwen,
                workspace_root=self.workspace_root,
                max_parallel=subagent_config.max_parallel,
                max_steps=subagent_config.max_steps,
                max_rework_rounds=subagent_config.max_rework_rounds,
                validation_timeout_seconds=subagent_config.validation_timeout_seconds,
                max_output_chars=subagent_config.max_output_chars,
                console=self.console,
            )
        self._candidate_patches: dict[str, CandidatePatch] = {}
        self._events: list[AgentEvent] = []
        self._active_run_id = ""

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
        if mode == "write" and self.subagent_orchestrator is None:
            config = _load_subagent_config(self.workspace_root)
            if config.enabled:
                self.subagent_orchestrator = SubagentOrchestrator(
                    qwen=self.qwen,
                    workspace_root=self.workspace_root,
                    max_parallel=config.max_parallel,
                    max_steps=config.max_steps,
                    max_rework_rounds=config.max_rework_rounds,
                    validation_timeout_seconds=config.validation_timeout_seconds,
                    max_output_chars=config.max_output_chars,
                    console=self.console,
                )

    async def _run_request(self, request: AgentRunRequest) -> dict[str, Any]:
        with self.mcp_manager.profile_session(request.tool_profile) as mcp_session:
            return await self._run_request_with_mcp(request, mcp_session)

    async def _run_request_with_mcp(self, request: AgentRunRequest, mcp_session: MCPSession) -> dict[str, Any]:
        self._events = []
        self._active_run_id = uuid.uuid4().hex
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
                tool_schemas = self._tool_schemas()
                response = await self.qwen.chat(
                    messages=trimmed,
                    tools=tool_schemas or None,
                    tool_choice="auto" if tool_schemas else None,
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
            artifact = self._persist_tool_result(tool_call_id, name or "unknown", {}, result, step)
            return self._tool_message(tool_call_id, name, result, artifact), result

        self._log(step, "tool_start", {"tool": name, "arguments": self._redact_large(arguments)})
        if name == "delegate_analysis":
            result = await self._delegate_analysis(arguments)
            attempts = 1
        elif name == "delegate_change":
            result = await self._delegate_change(arguments)
            attempts = 1
        elif name == "apply_candidate_patch":
            result = await self._apply_candidate_patch(arguments)
            attempts = 1
        else:
            execution = await self.executor.execute(name, arguments, max_retries=request.max_tool_retries)
            result = execution.result
            attempts = execution.attempts
        self._log(
            step,
            "tool_finish",
            {
                "tool": name,
                "ok": result.get("ok"),
                "attempts": attempts,
                "error": result.get("error"),
            },
        )
        artifact = self._persist_tool_result(tool_call_id, name, arguments, result, step)
        return self._tool_message(tool_call_id, name, result, artifact), result

    def _tool_schemas(self) -> list[dict[str, Any]]:
        schemas = list(self.executor.tool_schemas)
        if self.subagent_orchestrator is None:
            return schemas
        active = self.executor.active_tool_names
        schemas.extend(
            schema
            for schema in SUBAGENT_TOOL_SCHEMAS
            if (active is None or schema["function"]["name"] in active)
            and (self.mode == "write" or schema["function"]["name"] == "delegate_analysis")
        )
        return schemas

    async def _delegate_analysis(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self._special_tool_allowed("delegate_analysis"):
            return self._tool_error(
                "delegate_analysis",
                "tool_not_allowed",
                "read-only subagent analysis is not enabled for this intent",
            )
        objective = arguments.get("objective")
        if not isinstance(objective, str) or not objective.strip():
            return self._tool_error("delegate_analysis", "invalid_arguments", "objective is required")
        try:
            assert self.subagent_orchestrator is not None
            analysis = await self.subagent_orchestrator.run_analysis(
                objective,
                include_impact=bool(arguments.get("include_impact", True)),
            )
        except Exception as exc:
            return self._tool_error("delegate_analysis", "delegation_failed", str(exc))
        return {
            "ok": True,
            "tool": "delegate_analysis",
            "status": "ok",
            "data": analysis.as_dict(),
        }

    async def _delegate_change(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self._special_tool_allowed("delegate_change"):
            return self._tool_error(
                "delegate_change",
                "tool_not_allowed",
                "subagent delegation is not enabled for this intent or mode",
            )
        objective = arguments.get("objective")
        if not isinstance(objective, str) or not objective.strip():
            return self._tool_error("delegate_change", "invalid_arguments", "objective is required")
        raw_commands = arguments.get("validation_commands")
        if raw_commands is not None and not isinstance(raw_commands, list):
            return self._tool_error(
                "delegate_change",
                "invalid_arguments",
                "validation_commands must be an array",
            )
        commands = [str(command) for command in (raw_commands or []) if str(command).strip()]
        try:
            assert self.subagent_orchestrator is not None
            candidate = await self.subagent_orchestrator.run_change(
                objective,
                validation_commands=commands,
            )
        except SubagentOrchestratorError as exc:
            return self._tool_error("delegate_change", "delegation_failed", str(exc))
        except Exception as exc:
            return self._tool_error("delegate_change", "delegation_failed", str(exc))

        self._candidate_patches[candidate.id] = candidate
        return {
            "ok": True,
            "tool": "delegate_change",
            "status": "ok",
            "data": candidate.as_dict(),
        }

    async def _apply_candidate_patch(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self._special_tool_allowed("apply_candidate_patch"):
            return self._tool_error(
                "apply_candidate_patch",
                "tool_not_allowed",
                "candidate application is not enabled for this intent or mode",
            )
        candidate_id = arguments.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            return self._tool_error(
                "apply_candidate_patch",
                "invalid_arguments",
                "candidate_id is required",
            )
        candidate = self._candidate_patches.get(candidate_id)
        if candidate is None:
            return self._tool_error(
                "apply_candidate_patch",
                "not_found",
                f"unknown candidate patch: {candidate_id}",
            )
        if not candidate.ready_to_apply:
            return self._tool_error(
                "apply_candidate_patch",
                "candidate_not_ready",
                (
                    f"security={candidate.security.verdict}, validation_ok={candidate.validation.ok}, "
                    f"validation_skipped={candidate.validation.skipped}"
                ),
            )

        active_console = self.console or Console()
        try:
            RollbackManager(self.workspace_root).verify_matches(candidate.validation_snapshot)
        except SnapshotError as exc:
            return self._tool_error(
                "apply_candidate_patch",
                "candidate_stale",
                f"workspace dependencies changed after validation; delegate and validate again: {exc}",
            )
        active_console.print(f"[bold]Subagent security verdict:[/bold] {candidate.security.verdict}")
        for finding in candidate.security.findings:
            active_console.print(
                f"[{finding.severity}] {finding.category}: {finding.description}"
            )
        active_console.print("[bold]Final authorization remains with the parent agent and user.[/bold]")
        try:
            transaction = await asyncio.to_thread(
                apply_patch_set,
                candidate.patch_set,
                require_confirmation=True,
                show_diff=True,
                console=active_console,
            )
        except PatchDeclinedError as exc:
            return self._tool_error("apply_candidate_patch", "user_declined", str(exc))
        except Exception as exc:
            return self._tool_error("apply_candidate_patch", "patch_failed", str(exc))

        self.executor.patch_transactions[transaction.id] = transaction
        return {
            "ok": True,
            "tool": "apply_candidate_patch",
            "status": "ok",
            "data": {
                "candidate_id": candidate.id,
                "transaction_id": transaction.id,
                "patch_id": candidate.patch_set.id,
                "paths": candidate.patch_set.paths(),
                "diff": candidate.patch_set.unified_diff(),
                "preflight_validation": candidate.validation.model_dump(mode="json"),
                "security": candidate.security.model_dump(mode="json"),
            },
        }

    def _special_tool_allowed(self, name: str) -> bool:
        if self.subagent_orchestrator is None:
            return False
        if self.mode == "readonly" and name != "delegate_analysis":
            return False
        active = self.executor.active_tool_names
        return active is None or name in active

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

    def _tool_message(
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

    def _persist_tool_result(
        self,
        tool_call_id: str,
        name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        step: int,
    ) -> ToolResultArtifact | None:
        try:
            artifact = self.tool_result_store.save(
                run_id=self._active_run_id or uuid.uuid4().hex,
                tool_call_id=tool_call_id,
                tool_name=name,
                arguments=arguments,
                result=result,
            )
            self._log(step, "tool_result_stored", artifact.as_dict())
            return artifact
        except OSError as exc:
            self._log(step, "tool_result_store_failed", {"tool": name, "error": str(exc)})
            return None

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
    agent = CodingAgent(
        workspace_root=workspace_root,
        qwen=qwen,
        context_manager=context_manager,
        mode=mode,
    )
    return await agent.run(question)
