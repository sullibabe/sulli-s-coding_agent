from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal
from uuid import uuid4

from rich.console import Console

from ..config.loader import AgentConfig, ConfigError, ContextConfig, IntentConfig, load_config
from ..models.qwen import QwenClient
from ..improvement.collector import FailureCollector
from ..improvement.locking import user_run_activity
from ..improvement.store import ImprovementStore
from .agent_loop import AgentEvent, CodingAgent
from .completion_loop import CompletionPolicy
from .context_manager import ContextManager
from .executor import ToolMode
from .intent_gateway import IntentDecision, IntentGateway
from .memory import ConversationMemoryStore, ConversationSummarizer, PersistedConversationContext
from .planning_gate import ExecutionPlan, PlanningGate, is_plan_confirmation
from .tokenizer import Tokenizer, default_tokenizer
from .tool_router import ToolRouter

logger = logging.getLogger(__name__)
ConversationRole = Literal["user", "assistant"]


@dataclass(slots=True)
class ConversationTurn:
    role: ConversationRole
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(slots=True)
class ConversationResult:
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
    """Conversation gateway with LLM intent routing and persistent 256K-token memory."""

    workspace_root: Path
    mode: ToolMode = "write"
    qwen: QwenClient | None = None
    context_manager: ContextManager | None = None
    console: Console | None = None
    log_sink: Callable[[AgentEvent], None] | None = None
    max_history_turns: int = 1_000
    max_steps: int = 12
    completion_policy: CompletionPolicy = field(default_factory=CompletionPolicy)
    turns: list[ConversationTurn] = field(default_factory=list)
    intent_gateway: IntentGateway | None = None
    planning_gate: PlanningGate = field(default_factory=PlanningGate)
    tool_router: ToolRouter = field(default_factory=ToolRouter)
    memory_store: ConversationMemoryStore | None = None
    conversation_key: str = "default"
    pending_plan: ExecutionPlan | None = None
    pending_intent: IntentDecision | None = None
    pending_message: str | None = None
    pending_clarification_message: str | None = None
    _agent: CodingAgent | None = field(default=None, init=False, repr=False)
    _config: AgentConfig | None = field(default=None, init=False, repr=False)
    _context_config: ContextConfig = field(default_factory=ContextConfig, init=False, repr=False)
    _intent_config: IntentConfig = field(default_factory=IntentConfig, init=False, repr=False)
    _tokenizer: Tokenizer = field(default_factory=default_tokenizer, init=False, repr=False)
    _summarizer: ConversationSummarizer | None = field(default=None, init=False, repr=False)
    _conversation_id: int | None = field(default=None, init=False, repr=False)
    _memory_ready: bool = field(default=False, init=False, repr=False)
    _memory_disabled: bool = field(default=False, init=False, repr=False)
    _persisted_context: PersistedConversationContext = field(
        default_factory=lambda: PersistedConversationContext(summary_text="", recent_messages=[]),
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).expanduser().resolve()
        try:
            self._config = load_config(self.workspace_root)
            self._context_config = self._config.context
            self._intent_config = self._config.intent
        except ConfigError:
            self._config = None

        if self.context_manager is None:
            self.context_manager = ContextManager(
                max_context_tokens=self._context_config.max_context_tokens,
                recent_tool_results_to_keep=self._context_config.recent_tool_results_to_keep,
                tokenizer=self._tokenizer,
            )
        if self.qwen is None:
            try:
                self.qwen = QwenClient()
            except Exception:
                # Read-only/offline commands can still use the deterministic intent fallback.
                self.qwen = None
        if self.intent_gateway is None:
            examples_path = self._intent_config.examples_path
            if not examples_path.is_absolute():
                examples_path = self.workspace_root / examples_path
            self.intent_gateway = IntentGateway(
                self.qwen,
                model=self._intent_config.model,
                timeout_seconds=self._intent_config.timeout_seconds,
                enabled=self._intent_config.enabled,
                fallback_to_rules=self._intent_config.fallback_to_rules,
                vector_threshold=self._intent_config.vector_threshold,
                classifier_min_similarity=self._intent_config.classifier_min_similarity,
                classifier_confidence_threshold=self._intent_config.classifier_confidence_threshold,
                embedding_dimensions=self._intent_config.embedding_dimensions,
                examples_path=examples_path,
            )
        if self.qwen is not None:
            summary_client = self.qwen.for_model(self._context_config.summary_model)
            self._summarizer = ConversationSummarizer(
                summary_client,
                tokenizer=self._tokenizer,
                max_summary_tokens=self._context_config.max_summary_tokens,
            )

    async def ask(self, message: str) -> ConversationResult:
        message = message.strip()
        if not message:
            raise ValueError("message must not be empty")
        await self._ensure_memory()

        if self.pending_plan is not None:
            if is_plan_confirmation(message):
                original_message = self.pending_message or message
                plan = self.pending_plan
                intent = self.pending_intent or await self._analyze_intent(original_message)
                self.pending_plan = None
                self.pending_intent = None
                self.pending_message = None
                return await self._execute_after_gate(
                    original_message,
                    intent,
                    plan,
                    displayed_user_message=message,
                )
            # A non-confirmation is treated as a replacement request, matching the CLI prompt.
            self.pending_plan = None
            self.pending_intent = None
            self.pending_message = None

        effective_message = message
        if self.pending_clarification_message:
            effective_message = (
                f"Original request: {self.pending_clarification_message}\n"
                f"User clarification: {message}"
            )
            self.pending_clarification_message = None

        intent = await self._analyze_intent(effective_message)
        if intent.requires_user_clarification:
            self.pending_clarification_message = effective_message
            answer = self._clarification_answer(intent)
            await self._record_exchange(message, answer, intent=intent)
            return self._result(answer, {"ok": False, "status": "needs_clarification", "intent": intent.as_dict()}, intent)

        if intent.requires_plan:
            plan = self.planning_gate.create_plan(effective_message, intent)
            self.pending_plan = plan
            self.pending_intent = intent
            self.pending_message = effective_message
            answer = self.planning_gate.render_for_confirmation(plan, intent)
            await self._record_exchange(message, answer, intent=intent)
            return self._result(
                answer,
                {"ok": False, "status": "waiting_for_plan_confirmation", "intent": intent.as_dict(), "plan": plan.as_dict()},
                intent,
            )

        return await self._execute_after_gate(effective_message, intent, None, displayed_user_message=message)

    async def _execute_after_gate(
        self,
        message: str,
        intent: IntentDecision,
        plan: ExecutionPlan | None,
        *,
        displayed_user_message: str | None = None,
    ) -> ConversationResult:
        tool_profile = self.tool_router.select(intent)
        contextual_request = self._build_contextual_request(message, approved_plan=plan)
        request_id = str(uuid4())
        improvement_store = self._improvement_store()
        if improvement_store is None:
            agent_result = await self._get_agent().run(
                contextual_request,
                tool_profile=tool_profile,
                completion_policy=self.completion_policy,
            )
        else:
            # A filesystem activity marker keeps scheduled improvement cycles
            # from competing with a foreground user request in another process.
            with user_run_activity(improvement_store):
                agent_result = await self._get_agent().run(
                    contextual_request,
                    tool_profile=tool_profile,
                    completion_policy=self.completion_policy,
                )
            if self._config is not None and self._config.improvement.auto_collect:
                try:
                    FailureCollector(str(self.workspace_root), store=improvement_store).collect_runtime_result(
                        agent_result,
                        request_id=request_id,
                        intent=intent.intent,
                    )
                except Exception:
                    logger.exception("failed to persist runtime improvement evidence")
        answer = str(agent_result.get("answer") or "").strip()
        await self._record_exchange(displayed_user_message or message, answer, intent=intent)
        return self._result(answer, agent_result, intent)

    def _improvement_store(self) -> ImprovementStore | None:
        if self._config is None or not self._config.improvement.enabled:
            return None
        return ImprovementStore(self.workspace_root, self._config.improvement.data_dir)

    def _result(self, answer: str, agent_result: dict[str, Any], intent: IntentDecision) -> ConversationResult:
        return ConversationResult(
            answer=answer,
            turn_index=len([turn for turn in self.turns if turn.role == "user"]),
            mode=self.mode,
            agent_result=agent_result,
            intent=intent.as_dict(),
        )

    async def _analyze_intent(self, message: str) -> IntentDecision:
        assert self.intent_gateway is not None
        history = self._intent_history()
        return await self.intent_gateway.analyze_async(message, recent_messages=history)

    def _intent_history(self) -> list[dict[str, str]]:
        count = self._intent_config.history_turns * 2
        if count <= 0:
            return []
        if self._persisted_context.recent_messages:
            messages = self._persisted_context.recent_messages[-count:]
        else:
            messages = [turn.as_dict() for turn in self.turns[-count:]]
        return [
            {"role": item["role"], "content": _truncate_for_intent(item["content"])}
            for item in messages
        ]

    async def _ensure_memory(self) -> None:
        if self._memory_ready or self._memory_disabled:
            return
        if self.memory_store is None:
            if self._config is None:
                self._memory_disabled = True
                return
            self.memory_store = ConversationMemoryStore(
                database=self._config.database,
                workspace_root=self.workspace_root,
                conversation_key=self.conversation_key,
                tokenizer=self._tokenizer,
            )
        try:
            await self.memory_store.ensure_schema()
            conversation = await self.memory_store.get_or_create_conversation(mode=self.mode)
            self._conversation_id = conversation.id
            await self._reload_persisted_context()
            self._memory_ready = True
        except Exception as exc:
            logger.warning("conversation persistence unavailable; using in-memory history: %s", exc)
            self._memory_disabled = True

    async def _record_exchange(self, user_message: str, answer: str, *, intent: IntentDecision) -> None:
        self.turns.append(ConversationTurn(role="user", content=user_message))
        self.turns.append(ConversationTurn(role="assistant", content=answer))
        self._trim_turns()
        if not self._memory_ready or self.memory_store is None or self._conversation_id is None:
            return
        try:
            await self.memory_store.append_message(
                conversation_id=self._conversation_id,
                role="user",
                content=user_message,
                metadata={"intent": intent.as_dict()},
            )
            await self.memory_store.append_message(
                conversation_id=self._conversation_id,
                role="assistant",
                content=answer,
                metadata={},
            )
            await self._compact_memory_if_needed()
            await self._reload_persisted_context()
        except Exception as exc:
            logger.warning("failed to persist conversation turn: %s", exc)

    async def _compact_memory_if_needed(self) -> None:
        if self.memory_store is None or self._conversation_id is None or self._summarizer is None:
            return
        token_count = await self.memory_store.context_token_count(self._conversation_id)
        if token_count <= self._context_config.compression_trigger_tokens:
            return

        keep_messages = self._context_config.recent_turns_to_keep * 2
        candidates = await self.memory_store.messages_for_compaction(
            self._conversation_id,
            keep_recent_messages=keep_messages,
        )
        if not candidates:
            return
        previous = await self.memory_store.latest_summary(self._conversation_id)
        summary = await self._summarizer.summarize(
            previous_summary=previous.summary_text if previous else "",
            messages=candidates,
        )
        await self.memory_store.save_summary(
            conversation_id=self._conversation_id,
            up_to_message_id=candidates[-1].id,
            summary=summary,
        )

    async def _reload_persisted_context(self) -> None:
        if self.memory_store is None or self._conversation_id is None:
            return
        self._persisted_context = await self.memory_store.persisted_context(
            self._conversation_id,
            recent_limit=100_000,
        )

    def set_mode(self, mode: ToolMode) -> None:
        self.mode = mode
        if self._agent is not None:
            self._agent.set_mode(mode)

    def clear(self) -> None:
        self.turns.clear()
        self.pending_plan = None
        self.pending_intent = None
        self.pending_message = None
        self.pending_clarification_message = None
        self._persisted_context = PersistedConversationContext(summary_text="", recent_messages=[])

    async def clear_persisted(self) -> None:
        self.clear()
        await self._ensure_memory()
        if self.memory_store is not None and self._conversation_id is not None and self._memory_ready:
            await self.memory_store.clear_conversation(self._conversation_id)

    async def close(self) -> None:
        if self.memory_store is not None:
            await self.memory_store.close()

    def history(self) -> list[dict[str, str]]:
        return [turn.as_dict() for turn in self.turns]

    def _get_agent(self) -> CodingAgent:
        if self._agent is None:
            if self.qwen is None:
                self.qwen = QwenClient()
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
        history = self._persisted_context.render() if self._memory_ready else self._render_history()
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
            "Use the persisted summary and recent messages only as context. The current request is authoritative.\n\n"
            f"{plan_text}Conversation memory:\n{history}\n\nCurrent user request:\n{message}"
        )

    def _render_history(self) -> str:
        messages = [turn.as_dict() for turn in self.turns]
        assert self.context_manager is not None
        while messages and self.context_manager.estimate_messages_tokens(messages) > self._context_config.max_context_tokens:
            messages.pop(0)
        return "\n".join(f"{item['role'].title()}: {item['content']}" for item in messages)

    def _trim_turns(self) -> None:
        max_items = self.max_history_turns * 2
        if len(self.turns) > max_items:
            del self.turns[: len(self.turns) - max_items]

    @staticmethod
    def _clarification_answer(intent: IntentDecision) -> str:
        questions = "\n".join(f"- {question}" for question in intent.clarification_questions)
        return (
            "我需要先澄清需求，暂时不会读取、执行或修改项目。\n\n"
            f"识别到的意图：{intent.intent}\n"
            f"识别来源：{intent.source}\n"
            f"风险等级：{intent.risk_level}\n"
            f"原因：{intent.reason}\n\n请确认：\n{questions}"
        )


def _truncate_for_intent(value: str, limit: int = 4_000) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 18] + "...[truncated]"
