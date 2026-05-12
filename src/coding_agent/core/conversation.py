from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from rich.console import Console

from ..models.qwen import QwenClient
from .agent_loop import AgentEvent, CodingAgent
from .context_manager import ContextManager
from .executor import ToolMode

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

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "turn_index": self.turn_index,
            "mode": self.mode,
            "agent_result": self.agent_result,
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
    turns: list[ConversationTurn] = field(default_factory=list)
    _agent: CodingAgent | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).expanduser().resolve()

    async def ask(self, message: str) -> ConversationResult:
        """Run one conversational turn and append both user input and answer."""

        message = message.strip()
        if not message:
            raise ValueError("message must not be empty")

        contextual_request = self._build_contextual_request(message)
        agent_result = await self._get_agent().run(contextual_request)
        answer = str(agent_result.get("answer") or "").strip()

        self.turns.append(ConversationTurn(role="user", content=message))
        self.turns.append(ConversationTurn(role="assistant", content=answer))
        self._trim_turns()

        return ConversationResult(
            answer=answer,
            turn_index=len([turn for turn in self.turns if turn.role == "user"]),
            mode=self.mode,
            agent_result=agent_result,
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
            )
        return self._agent

    def _build_contextual_request(self, message: str) -> str:
        history = self._render_history()
        if not history:
            return message

        return (
            "This is a multi-turn coding-agent conversation.\n"
            "Use the recent conversation only as context. The current user request is authoritative.\n\n"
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


def _compact_text(value: str, *, limit: int) -> str:
    value = " ".join(value.split())
    if len(value) <= limit:
        return value
    return value[: max(limit - 18, 0)] + "...[truncated]"
