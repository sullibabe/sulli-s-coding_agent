from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..models.qwen import QwenClient

logger = logging.getLogger(__name__)

IntentType = Literal[
    "answer_only",
    "code_review",
    "read_only_analysis",
    "modify_code",
    "run_command",
    "github_run",
    "index_build",
    "unknown",
]
IntentRisk = Literal["low", "medium", "high"]
IntentSource = Literal["llm", "rule_fallback"]


@dataclass(frozen=True, slots=True)
class IntentDecision:
    intent: IntentType
    confidence: float
    risk_level: IntentRisk
    requires_plan: bool
    requires_user_clarification: bool
    clarification_questions: tuple[str, ...] = field(default_factory=tuple)
    allowed_modes: tuple[str, ...] = field(default_factory=tuple)
    reason: str = ""
    secondary_intents: tuple[IntentType, ...] = field(default_factory=tuple)
    source: IntentSource = "rule_fallback"

    def as_dict(self) -> dict[str, object]:
        return {
            "intent": self.intent,
            "secondary_intents": list(self.secondary_intents),
            "confidence": self.confidence,
            "risk_level": self.risk_level,
            "requires_plan": self.requires_plan,
            "requires_user_clarification": self.requires_user_clarification,
            "clarification_questions": list(self.clarification_questions),
            "allowed_modes": list(self.allowed_modes),
            "reason": self.reason,
            "source": self.source,
        }


class _IntentPayload(BaseModel):
    """Strict schema for the model response; policy fields are not model-controlled."""

    model_config = ConfigDict(extra="forbid")

    intent: IntentType
    secondary_intents: list[IntentType] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    requires_user_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list, max_length=3)
    reason: str = Field(min_length=1, max_length=500)


_POLICY: dict[IntentType, tuple[IntentRisk, bool, tuple[str, ...]]] = {
    "answer_only": ("low", False, ("readonly", "write")),
    "code_review": ("low", False, ("readonly", "write")),
    "read_only_analysis": ("low", False, ("readonly", "write")),
    "modify_code": ("high", True, ("write",)),
    "run_command": ("high", True, ("write",)),
    "github_run": ("high", True, ("write",)),
    "index_build": ("medium", True, ("readonly", "write")),
    "unknown": ("medium", True, ("readonly", "write")),
}
_CAPABILITY_RANK: dict[IntentType, int] = {
    "unknown": 0,
    "answer_only": 1,
    "read_only_analysis": 2,
    "code_review": 2,
    "index_build": 3,
    "run_command": 4,
    "modify_code": 5,
    "github_run": 6,
}

_SYSTEM_PROMPT = """You are an intent router for a local coding agent.
Classify the current user request using recent conversation only as disambiguating context.

Intent labels:
- answer_only: general answer that does not require inspecting the workspace.
- code_review: inspect code for bugs, quality, or security without changing it.
- read_only_analysis: inspect/explain the workspace without modifying files or running commands.
- modify_code: create, edit, delete, refactor, or fix project files. A request to propose a change but explicitly not apply it is read_only_analysis.
- run_command: run tests, builds, shell commands, or services without a primary code change.
- github_run: clone, prepare, install, or start a public GitHub repository. Merely explaining a GitHub URL is read_only_analysis.
- index_build: build or query the code embedding/pgvector index.
- unknown: materially ambiguous and unsafe to infer.

For compound requests choose the action with the greatest required capability as intent and list the others in secondary_intents.
Respect negation such as 'do not modify', 'only analyze', and 'do not run'.
Ask clarification only when the missing information changes permissions, target, or safety; do not ask merely because tests were not specified.
Return one JSON object only with keys: intent, secondary_intents, confidence, requires_user_clarification, clarification_questions, reason.
"""


class IntentGateway:
    """Use a lightweight LLM for intent semantics, with deterministic safety policy and fallback."""

    def __init__(
        self,
        qwen: QwenClient | None = None,
        *,
        model: str = "qwen3.6-flash",
        timeout_seconds: float = 20.0,
        enabled: bool = True,
        fallback_to_rules: bool = True,
    ) -> None:
        self.qwen = qwen.for_model(model, timeout_seconds=timeout_seconds) if qwen is not None else None
        self.enabled = enabled
        self.fallback_to_rules = fallback_to_rules

    async def analyze_async(
        self,
        message: str,
        *,
        recent_messages: list[dict[str, str]] | None = None,
    ) -> IntentDecision:
        text = " ".join(message.strip().split())
        if not text:
            return self._unknown(("请说明你希望 Agent 做什么。",), "empty request", source="rule_fallback")

        if self.enabled and self.qwen is not None:
            try:
                payload = {
                    "recent_conversation": recent_messages or [],
                    "current_request": text,
                }
                response = await self.qwen.chat(
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                    tools=None,
                    tool_choice=None,
                    temperature=0.0,
                    max_tokens=500,
                )
                content = str(((response.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                raw_payload = _parse_json_object(content)
                # Small instruction-tuned models commonly encode an empty optional
                # array as null. Normalize only those two optional fields before the
                # strict schema validates every permission-relevant value.
                for key in ("secondary_intents", "clarification_questions"):
                    if raw_payload.get(key) is None:
                        raw_payload[key] = []
                return self._decision_from_payload(_IntentPayload.model_validate(raw_payload))
            except Exception as exc:
                logger.warning("intent LLM failed; using deterministic fallback: %s", exc)
                if not self.fallback_to_rules:
                    return self._unknown(
                        ("意图模型暂时不可用，请明确说明只读分析、修改代码或执行命令。",),
                        f"intent model failed: {exc}",
                        source="rule_fallback",
                    )

        return self.analyze(message)

    def analyze(self, message: str) -> IntentDecision:
        """Deterministic fallback used when the lightweight model is unavailable and by offline benchmarks."""

        text = " ".join(message.strip().split())
        lower = text.lower()
        if not text:
            return self._unknown(("请说明你希望 Agent 做什么。",), "empty request", source="rule_fallback")

        readonly_negation = _contains_any(
            lower,
            (
                "只分析",
                "仅分析",
                "不要修改",
                "先不要",
                "不要改",
                "只解释",
                "do not modify",
                "don't modify",
                "do not edit",
                "only analyze",
                "only explain",
            ),
        )
        if _contains_github_url(lower) and not readonly_negation and _contains_any(
            lower, ("运行", "启动", "下载", "拉取", "clone", "install", "配置环境")
        ):
            return self._build("github_run", 0.88, "request asks to prepare or run a GitHub repository")
        if not readonly_negation and _contains_any(
            lower,
            (
                "修改",
                "实现",
                "新增",
                "删除",
                "重构",
                "修复",
                "改成",
                "写入",
                "apply patch",
                "modify",
                "implement",
                "refactor",
                "fix",
            ),
        ):
            secondary: tuple[IntentType, ...] = ("run_command",) if _contains_any(lower, ("测试", "编译", "运行验证")) else ()
            return self._build("modify_code", 0.82, "request appears to change project files", secondary)
        if _contains_any(
            lower,
            ("执行命令", "运行命令", "run command", "shell command", "shell 命令", "启动服务", "启动项目", "docker run", "docker exec", "运行测试", "编译项目"),
        ):
            return self._build("run_command", 0.78, "request may execute local commands")
        if _contains_any(lower, ("索引", "embedding", "pgvector", "retrieve", "index build")):
            return self._build("index_build", 0.74, "request relates to code index or retrieval workflow")
        if _contains_any(lower, ("review", "审查", "检查代码", "找 bug", "风险")):
            return self._build("code_review", 0.76, "request asks for review or risk analysis")
        if readonly_negation or _contains_any(
            lower,
            ("解释", "讲一下", "分析", "总结", "怎样", "为什么", "是什么", "流程", "analyze", "explain", "how", "why"),
        ):
            return self._build("read_only_analysis", 0.74, "request appears to be read-only analysis")
        if _contains_any(lower, ("你好", "谢谢", "你是谁", "hello", "thanks")):
            return self._build("answer_only", 0.72, "request can be answered without workspace tools")
        return self._unknown(
            ("你希望我只解释/分析，还是可以修改代码或执行命令？",),
            "fallback rules could not classify the request confidently",
            source="rule_fallback",
        )

    def _decision_from_payload(self, payload: _IntentPayload) -> IntentDecision:
        questions = tuple(question.strip() for question in payload.clarification_questions if question.strip())
        intents = [payload.intent, *payload.secondary_intents]
        primary = max(intents, key=lambda item: _CAPABILITY_RANK[item])
        secondary = tuple(item for item in intents if item != primary)
        low_confidence = payload.confidence < 0.6
        if (primary == "unknown" or low_confidence) and not questions:
            questions = ("请明确说明希望只读分析、修改代码，还是执行命令。",)
        return self._build(
            primary,
            payload.confidence,
            payload.reason,
            secondary,
            requires_clarification=payload.requires_user_clarification or primary == "unknown" or low_confidence,
            questions=questions,
            source="llm",
        )

    def _build(
        self,
        intent: IntentType,
        confidence: float,
        reason: str,
        secondary: tuple[IntentType, ...] = (),
        *,
        requires_clarification: bool = False,
        questions: tuple[str, ...] = (),
        source: IntentSource = "rule_fallback",
    ) -> IntentDecision:
        risk, requires_plan, modes = _POLICY[intent]
        return IntentDecision(
            intent=intent,
            secondary_intents=tuple(dict.fromkeys(secondary)),
            confidence=confidence,
            risk_level=risk,
            requires_plan=requires_plan,
            requires_user_clarification=requires_clarification,
            clarification_questions=questions,
            allowed_modes=modes,
            reason=reason,
            source=source,
        )

    def _unknown(self, questions: tuple[str, ...], reason: str, *, source: IntentSource) -> IntentDecision:
        return self._build(
            "unknown",
            0.3,
            reason,
            requires_clarification=True,
            questions=questions,
            source=source,
        )


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


def _contains_github_url(text: str) -> bool:
    return bool(re.search(r"https?://github\.com/[^/\s]+/[^/\s]+", text))


def _parse_json_object(value: str) -> dict[str, Any]:
    value = value.strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("intent response did not contain a JSON object")
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("intent response must be a JSON object")
    return parsed
