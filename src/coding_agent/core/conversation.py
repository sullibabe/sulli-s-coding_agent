from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from rich.console import Console

from ..models.qwen import QwenClient
from .agent_loop import AgentEvent, CodingAgent
from .completion_loop import CompletionPolicy
from .context_manager import ContextManager
from .executor import ToolMode
from .intent_gateway import IntentDecision, IntentGateway
from .planning_gate import ExecutionPlan, PlanningGate, is_plan_confirmation
from .tool_router import ToolProfile, ToolRouter

ConversationRole = Literal["user", "assistant"]


@dataclass(slots=True)
class ConversationTurn:
    """One user/assistant exchange kept as lightweight conversation memory."""

    role: ConversationRole
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(slots=True)
class ConversationResult:
    """Structured result returned to the CLI after each conversational turn."""

    answer: str
    turn_index: int
    mode: ToolMode
    agent_result: dict[str, Any]
    intent: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "turn_index": self.turn_index,
            "mode": self.mode,
            "agent_result": self.agent_result,
            "intent": self.intent,
        }


@dataclass(slots=True)
class ConversationalCodingAgent:
    """Stateful conversational wrapper around the existing single-task CodingAgent.

    The lower-level CodingAgent still owns planning, tool calling, confirmation,
    patch application, Docker execution, and rollback. This class adds only the
    conversation state needed for a terminal chat experience.
    """

    workspace_root: Path
    mode: ToolMode = "write"
    qwen: QwenClient | None = None
    context_manager: ContextManager | None = None
    console: Console | None = None
    log_sink: Callable[[AgentEvent], None] | None = None
    max_history_turns: int = 8
    max_history_chars: int = 6_000
    max_steps: int = 12
    completion_policy: CompletionPolicy = field(default_factory=CompletionPolicy)
    turns: list[ConversationTurn] = field(default_factory=list)
    intent_gateway: IntentGateway = field(default_factory=IntentGateway)
    planning_gate: PlanningGate = field(default_factory=PlanningGate)
    tool_router: ToolRouter = field(default_factory=ToolRouter)
    pending_plan: ExecutionPlan | None = None
    pending_intent: IntentDecision | None = None
    pending_message: str | None = None
    _agent: CodingAgent | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).expanduser().resolve()

    async def ask(self, message: str) -> ConversationResult:
        """Run one conversational turn and append both user input and answer."""

        message = message.strip()
        if not message:
            raise ValueError("message must not be empty")

        if self.pending_plan is not None:
            if is_plan_confirmation(message):
                original_message = self.pending_message or message
                plan = self.pending_plan
                intent = self.pending_intent or self.intent_gateway.analyze(original_message)
                self.pending_plan = None
                self.pending_intent = None
                self.pending_message = None
                return await self._execute_after_gate(original_message, intent, plan)

            answer = "已保留上一轮计划，但还没有执行。请回复“确认执行”，或重新描述你的需求以替换计划。"
            self.turns.append(ConversationTurn(role="user", content=message))
            self.turns.append(ConversationTurn(role="assistant", content=answer))
            self._trim_turns()
            return ConversationResult(
                answer=answer,
                turn_index=len([turn for turn in self.turns if turn.role == "user"]),
                mode=self.mode,
                agent_result={
                    "ok": False,
                    "status": "waiting_for_plan_confirmation",
                    "plan": self.pending_plan.as_dict(),
                },
                intent=self.pending_intent.as_dict() if self.pending_intent else None,
            )

        intent = self.intent_gateway.analyze(message)
        if intent.requires_user_clarification:
            answer = self._clarification_answer(intent)
            self.turns.append(ConversationTurn(role="user", content=message))
            self.turns.append(ConversationTurn(role="assistant", content=answer))
            self._trim_turns()
            return ConversationResult(
                answer=answer,
                turn_index=len([turn for turn in self.turns if turn.role == "user"]),
                mode=self.mode,
                agent_result={
                    "ok": False,
                    "status": "needs_clarification",
                    "intent": intent.as_dict(),
                },
                intent=intent.as_dict(),
            )

        if intent.requires_plan:
            plan = self.planning_gate.create_plan(message, intent)
            self.pending_plan = plan
            self.pending_intent = intent
            self.pending_message = message
            answer = self.planning_gate.render_for_confirmation(plan, intent)
            self.turns.append(ConversationTurn(role="user", content=message))
            self.turns.append(ConversationTurn(role="assistant", content=answer))
            self._trim_turns()
            return ConversationResult(
                answer=answer,
                turn_index=len([turn for turn in self.turns if turn.role == "user"]),
                mode=self.mode,
                agent_result={
                    "ok": False,
                    "status": "waiting_for_plan_confirmation",
                    "intent": intent.as_dict(),
                    "plan": plan.as_dict(),
                },
                intent=intent.as_dict(),
            )

        return await self._execute_after_gate(message, intent, None)

    async def _execute_after_gate(
        self,
        message: str,
        intent: IntentDecision,
        plan: ExecutionPlan | None,
    ) -> ConversationResult:
        tool_profile = self.tool_router.select(intent)
        contextual_request = self._build_contextual_request(message, approved_plan=plan)
        agent_result = await self._get_agent().run(
            contextual_request,
            tool_profile=tool_profile,
            completion_policy=self.completion_policy,
        )
        answer = str(agent_result.get("answer") or "").strip()

        self.turns.append(ConversationTurn(role="user", content=message))
        self.turns.append(ConversationTurn(role="assistant", content=answer))
        self._trim_turns()

        return ConversationResult(
            answer=answer,
            turn_index=len([turn for turn in self.turns if turn.role == "user"]),
            mode=self.mode,
            agent_result=agent_result,
            intent=intent.as_dict(),
        )

    def set_mode(self, mode: ToolMode) -> None:
        """Switch permissions for later turns without losing conversation memory."""

        self.mode = mode
        if self._agent is not None:
            self._agent.mode = mode
            self._agent.executor.mode = mode

    def clear(self) -> None:
        """Clear only conversation memory; tool state such as patch transactions stays alive."""

        self.turns.clear()

    def history(self) -> list[dict[str, str]]:
        return [turn.as_dict() for turn in self.turns]

    def _get_agent(self) -> CodingAgent:
        """Create the lower-level agent only when a real LLM turn is needed."""

        if self._agent is None:
            self._agent = CodingAgent(
                workspace_root=self.workspace_root,
                qwen=self.qwen,
                context_manager=self.context_manager,
                mode=self.mode,
                max_steps=self.max_steps,
                console=self.console,
                log_sink=self.log_sink,
                completion_policy=self.completion_policy,
            )
        return self._agent

    def _build_contextual_request(self, message: str, *, approved_plan: ExecutionPlan | None = None) -> str:
        history = self._render_history()
        plan_text = ""
        if approved_plan is not None:
            plan_text = (
                "The user approved this execution plan. Stay within it unless new evidence requires stopping.\n"
                f"Approved plan:\n{approved_plan.as_dict()}\n\n"
            )

        if not history:
            return plan_text + message

        return (
            "This is a multi-turn coding-agent conversation.\n"
            "Use the recent conversation only as context. The current user request is authoritative.\n\n"
            f"{plan_text}"
            f"Recent conversation:\n{history}\n\n"
            f"Current user request:\n{message}"
        )

    def _render_history(self) -> str:
        recent = self.turns[-self.max_history_turns * 2 :]
        lines: list[str] = []
        total = 0

        for turn in recent:
            content = _compact_text(turn.content, limit=1_200)
            line = f"{turn.role.title()}: {content}"
            total += len(line)
            if total > self.max_history_chars:
                break
            lines.append(line)

        return "\n".join(lines)

    def _trim_turns(self) -> None:
        max_items = self.max_history_turns * 2
        if len(self.turns) > max_items:
            del self.turns[: len(self.turns) - max_items]

    def _clarification_answer(self, intent: IntentDecision) -> str:
        questions = "\n".join(f"- {question}" for question in intent.clarification_questions)
        return (
            "我需要先澄清需求，暂时不会读取、执行或修改项目。\n\n"
            f"识别到的意图：{intent.intent}\n"
            f"风险等级：{intent.risk_level}\n"
            f"原因：{intent.reason}\n\n"
            f"请确认：\n{questions}"
        )


def _compact_text(value: str, *, limit: int) -> str:
    value = " ".join(value.split())
    if len(value) <= limit:
        return value
    return value[: max(limit - 18, 0)] + "...[truncated]"
