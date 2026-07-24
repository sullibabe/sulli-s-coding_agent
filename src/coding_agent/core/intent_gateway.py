from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..models.qwen import QwenClient
from .intent_catalog import load_intent_examples
from .intent_local import (
    FastTextStyleIntentClassifier,
    HardRuleRouter,
    IntentVectorIndex,
    SubwordEmbeddingEncoder,
    extract_intent_slots,
    normalize_intent_text,
)
from .intent_schema import (
    CAPABILITY_RANK,
    IntentDecision,
    IntentRisk,
    IntentSource,
    IntentType,
    build_intent_decision,
)

logger = logging.getLogger(__name__)


class _IntentPayload(BaseModel):
    """Strict LLM semantic output; permission policy remains local."""

    model_config = ConfigDict(extra="forbid")

    intent: IntentType
    secondary_intents: list[IntentType] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    requires_user_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list, max_length=3)
    slots: dict[str, str] = Field(default_factory=dict)
    reason: str = Field(min_length=1, max_length=500)


@dataclass(slots=True)
class IntentRoutingMetrics:
    """In-process counters used to verify how much traffic avoids the LLM."""

    _counts: Counter[str] = field(default_factory=Counter)
    _total_latency_ms: float = 0.0
    _llm_calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, source: IntentSource, latency_ms: float, *, llm_called: bool) -> None:
        with self._lock:
            self._counts[source] += 1
            self._total_latency_ms += latency_ms
            self._llm_calls += int(llm_called)

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            total = sum(self._counts.values())
            return {
                "total_requests": total,
                "layer_hits": dict(self._counts),
                "llm_calls": self._llm_calls,
                "llm_avoidance_rate": round((total - self._llm_calls) / total, 4) if total else 0.0,
                "average_latency_ms": round(self._total_latency_ms / total, 3) if total else 0.0,
            }


_SYSTEM_PROMPT = """You are the long-tail semantic parser for a local coding agent.
The request already failed deterministic rules, vector retrieval, and a local classifier.
Parse the user's operation, target, constraints, repository URL, path, and command, then
map the operation to one intent label.

Intent labels:
- answer_only: answer without inspecting the workspace.
- code_review: inspect code for defects or security without changing it.
- read_only_analysis: inspect or explain workspace content without writes or commands.
- modify_code: create, edit, delete, refactor, or fix project files.
- run_command: run tests, builds, commands, or services without a primary code change.
- github_run: clone, prepare, install, or start a public GitHub repository.
- index_build: build or query the code/pgvector index.
- unknown: the requested capability is materially ambiguous.

Respect negation and compound requests. Put extracted values in slots using short keys
such as target, path, command, repository_url, constraint, and desired_outcome.
Return one JSON object with keys: intent, secondary_intents, confidence,
requires_user_clarification, clarification_questions, slots, reason.
The output never grants tools, write access, network access, or command authorization.
"""


class IntentGateway:
    """Four-layer cascade; every permission decision remains deterministic and local."""

    def __init__(
        self,
        qwen: QwenClient | None = None,
        *,
        model: str = "qwen2.5-7b-instruct",
        timeout_seconds: float = 20.0,
        enabled: bool = True,
        fallback_to_rules: bool = True,
        vector_threshold: float = 0.92,
        classifier_min_similarity: float = 0.70,
        classifier_confidence_threshold: float = 0.60,
        embedding_dimensions: int = 1024,
        examples_path: str | Path | None = None,
    ) -> None:
        if not 0.0 <= classifier_min_similarity <= vector_threshold <= 1.0:
            raise ValueError("intent thresholds must satisfy 0 <= classifier_min_similarity <= vector_threshold <= 1")
        if not 0.0 <= classifier_confidence_threshold <= 1.0:
            raise ValueError("classifier_confidence_threshold must be between 0 and 1")
        self.qwen = qwen.for_model(model, timeout_seconds=timeout_seconds) if qwen is not None else None
        self.enabled = enabled
        self.fallback_to_rules = fallback_to_rules
        self.vector_threshold = vector_threshold
        self.classifier_min_similarity = classifier_min_similarity
        self.classifier_confidence_threshold = classifier_confidence_threshold
        self.metrics = IntentRoutingMetrics()

        examples = load_intent_examples(examples_path)
        encoder = SubwordEmbeddingEncoder(embedding_dimensions)
        self.hard_rules = HardRuleRouter()
        self.vector_index = IntentVectorIndex(examples, encoder)
        self.classifier = FastTextStyleIntentClassifier(examples, encoder)

    async def analyze_async(
        self,
        message: str,
        *,
        recent_messages: list[dict[str, str]] | None = None,
    ) -> IntentDecision:
        started = time.perf_counter()
        text = normalize_intent_text(message)
        if not text:
            return self._finish(
                self._unknown(("请说明你希望 Agent 做什么。",), "empty request", source="hard_rule"),
                started,
                llm_called=False,
            )

        local = self._analyze_local(text)
        if local is not None:
            return self._finish(local, started, llm_called=False)

        llm_called = False
        if self.enabled and self.qwen is not None:
            llm_called = True
            try:
                payload = {"recent_conversation": recent_messages or [], "current_request": text}
                response = await self.qwen.chat(
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                    tools=None,
                    tool_choice=None,
                    temperature=0.0,
                    max_tokens=600,
                )
                content = str(((response.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                raw_payload = _parse_json_object(content)
                for key, empty_value in (
                    ("secondary_intents", []),
                    ("clarification_questions", []),
                    ("slots", {}),
                ):
                    if raw_payload.get(key) is None:
                        raw_payload[key] = empty_value
                decision = self._decision_from_payload(_IntentPayload.model_validate(raw_payload))
                return self._finish(decision, started, llm_called=True)
            except Exception as exc:
                logger.warning("long-tail intent LLM failed; using deterministic fallback: %s", exc)
                if not self.fallback_to_rules:
                    decision = self._unknown(
                        ("意图解析模型暂时不可用，请明确说明只读分析、修改代码或执行命令。",),
                        f"intent model failed: {exc}",
                        source="rule_fallback",
                    )
                    return self._finish(decision, started, llm_called=True)

        return self._finish(self._fallback_rules(text), started, llm_called=llm_called)

    def analyze(self, message: str) -> IntentDecision:
        """Run the same local cascade synchronously for offline benchmarks."""

        started = time.perf_counter()
        text = normalize_intent_text(message)
        if not text:
            decision = self._unknown(("请说明你希望 Agent 做什么。",), "empty request", source="hard_rule")
        else:
            decision = self._analyze_local(text) or self._fallback_rules(text)
        return self._finish(decision, started, llm_called=False)

    def metrics_snapshot(self) -> dict[str, object]:
        return self.metrics.snapshot()

    def _analyze_local(self, text: str) -> IntentDecision | None:
        hard_match = self.hard_rules.match(text)
        if hard_match is not None:
            return hard_match

        matches = self.vector_index.search(text)
        if not matches:
            return None
        best = matches[0]
        slots = {**best.example.slots, **extract_intent_slots(text)}
        if best.similarity >= self.vector_threshold:
            return build_intent_decision(
                best.example.intent,
                best.similarity,
                f"matched reviewed intent example with cosine={best.similarity:.3f}",
                _secondary_intents(text, best.example.intent),
                slots=slots,
                source="vector_index",
            )
        if best.similarity >= self.classifier_min_similarity:
            prediction = self.classifier.predict(text)
            if prediction.intent != "unknown" and prediction.confidence >= self.classifier_confidence_threshold:
                confidence = min(0.91, max(best.similarity, prediction.confidence))
                return build_intent_decision(
                    prediction.intent,
                    confidence,
                    (
                        "local subword classifier matched fuzzy request "
                        f"with probability={prediction.confidence:.3f}, margin={prediction.margin:.3f}"
                    ),
                    _secondary_intents(text, prediction.intent),
                    slots=extract_intent_slots(text),
                    source="local_classifier",
                )
        return None

    def _decision_from_payload(self, payload: _IntentPayload) -> IntentDecision:
        questions = tuple(question.strip() for question in payload.clarification_questions if question.strip())
        intents = [payload.intent, *payload.secondary_intents]
        primary = max(intents, key=lambda item: CAPABILITY_RANK[item])
        secondary = tuple(item for item in intents if item != primary)
        low_confidence = payload.confidence < 0.6
        if (primary == "unknown" or low_confidence) and not questions:
            questions = ("请明确说明希望只读分析、修改代码，还是执行命令。",)
        return build_intent_decision(
            primary,
            payload.confidence,
            payload.reason,
            secondary,
            requires_clarification=payload.requires_user_clarification or primary == "unknown" or low_confidence,
            questions=questions,
            slots=payload.slots,
            source="llm",
        )

    def _fallback_rules(self, text: str) -> IntentDecision:
        lower = text.lower()
        slots = extract_intent_slots(text)
        if _contains_any(lower, ("review", "审查", "检查代码", "找 bug", "风险")):
            return build_intent_decision("code_review", 0.66, "fallback review keywords", slots=slots, source="rule_fallback")
        if _contains_any(
            lower,
            ("解释", "讲一下", "分析", "总结", "怎样", "为什么", "是什么", "流程", "analyze", "explain", "how", "why"),
        ):
            return build_intent_decision(
                "read_only_analysis", 0.64, "fallback analysis keywords", slots=slots, source="rule_fallback"
            )
        if _contains_any(lower, ("你好", "谢谢", "你是谁", "hello", "thanks")):
            return build_intent_decision("answer_only", 0.64, "fallback conversation keywords", slots=slots, source="rule_fallback")
        return self._unknown(
            ("你希望我只解释/分析，还是可以修改代码或执行命令？",),
            "all intent layers remained below confidence threshold",
            source="rule_fallback",
        )

    def _unknown(self, questions: tuple[str, ...], reason: str, *, source: IntentSource) -> IntentDecision:
        return build_intent_decision(
            "unknown", 0.3, reason, requires_clarification=True, questions=questions, source=source
        )

    def _finish(self, decision: IntentDecision, started: float, *, llm_called: bool) -> IntentDecision:
        latency_ms = (time.perf_counter() - started) * 1_000
        result = replace(decision, latency_ms=round(latency_ms, 3))
        self.metrics.record(result.source, latency_ms, llm_called=llm_called)
        return result


def _secondary_intents(text: str, primary: IntentType) -> tuple[IntentType, ...]:
    lower = text.lower()
    if primary == "modify_code" and _contains_any(lower, ("测试", "编译", "运行验证", "verify", "test")):
        return ("run_command",)
    return ()


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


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


__all__ = [
    "IntentDecision",
    "IntentGateway",
    "IntentRisk",
    "IntentRoutingMetrics",
    "IntentSource",
    "IntentType",
]
