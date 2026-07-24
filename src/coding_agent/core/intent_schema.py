from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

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
IntentSource = Literal[
    "hard_rule",
    "vector_index",
    "local_classifier",
    "llm",
    "rule_fallback",
]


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
    slots: dict[str, str] = field(default_factory=dict)
    source: IntentSource = "rule_fallback"
    latency_ms: float = 0.0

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
            "slots": dict(self.slots),
            "reason": self.reason,
            "source": self.source,
            "latency_ms": self.latency_ms,
        }


POLICY: dict[IntentType, tuple[IntentRisk, bool, tuple[str, ...]]] = {
    "answer_only": ("low", False, ("readonly", "write")),
    "code_review": ("low", False, ("readonly", "write")),
    "read_only_analysis": ("low", False, ("readonly", "write")),
    "modify_code": ("high", True, ("write",)),
    "run_command": ("high", True, ("write",)),
    "github_run": ("high", True, ("write",)),
    "index_build": ("medium", True, ("readonly", "write")),
    "unknown": ("medium", True, ("readonly", "write")),
}

CAPABILITY_RANK: dict[IntentType, int] = {
    "unknown": 0,
    "answer_only": 1,
    "read_only_analysis": 2,
    "code_review": 2,
    "index_build": 3,
    "run_command": 4,
    "modify_code": 5,
    "github_run": 6,
}


def build_intent_decision(
    intent: IntentType,
    confidence: float,
    reason: str,
    secondary: tuple[IntentType, ...] = (),
    *,
    requires_clarification: bool = False,
    questions: tuple[str, ...] = (),
    slots: dict[str, str] | None = None,
    source: IntentSource = "rule_fallback",
) -> IntentDecision:
    """Apply deterministic permission policy to a semantic intent result."""

    risk, requires_plan, modes = POLICY[intent]
    return IntentDecision(
        intent=intent,
        secondary_intents=tuple(dict.fromkeys(secondary)),
        confidence=max(0.0, min(1.0, confidence)),
        risk_level=risk,
        requires_plan=requires_plan,
        requires_user_clarification=requires_clarification,
        clarification_questions=questions,
        allowed_modes=modes,
        slots=dict(slots or {}),
        reason=reason,
        source=source,
    )

