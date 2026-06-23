from __future__ import annotations

import re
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

    def as_dict(self) -> dict[str, object]:
        return {
            "intent": self.intent,
            "confidence": self.confidence,
            "risk_level": self.risk_level,
            "requires_plan": self.requires_plan,
            "requires_user_clarification": self.requires_user_clarification,
            "clarification_questions": list(self.clarification_questions),
            "allowed_modes": list(self.allowed_modes),
            "reason": self.reason,
        }


class IntentGateway:
    """Classify a user request before the agent is allowed to act.

    This gateway is intentionally conservative. It does not try to solve the
    request; it only decides whether the request is read-only, mutating,
    command-running, or too ambiguous to execute safely.
    """

    def analyze(self, message: str) -> IntentDecision:
        text = " ".join(message.strip().split())
        lower = text.lower()
        if not text:
            return self._unknown(("请说明你希望 Agent 做什么。",), "empty request")

        if _contains_github_url(lower) and not _contains_any(lower, ("只分析", "解释", "讲一下", "review")):
            return IntentDecision(
                intent="github_run",
                confidence=0.9,
                risk_level="high",
                requires_plan=True,
                requires_user_clarification=False,
                allowed_modes=("write",),
                reason="request asks to download or run a GitHub project",
            )

        if _contains_any(lower, ("修改", "实现", "新增", "删除", "重构", "修复", "改成", "写入", "apply patch")):
            questions = _modification_clarifications(lower)
            return IntentDecision(
                intent="modify_code",
                confidence=0.86,
                risk_level="high",
                requires_plan=True,
                requires_user_clarification=bool(questions),
                clarification_questions=tuple(questions),
                allowed_modes=("write",),
                reason="request appears to change project files",
            )

        if _contains_any(
            lower,
            (
                "执行命令",
                "运行命令",
                "run command",
                "shell command",
                "shell 命令",
                "启动服务",
                "启动项目",
                "docker run",
                "docker exec",
            ),
        ):
            return IntentDecision(
                intent="run_command",
                confidence=0.82,
                risk_level="high",
                requires_plan=True,
                requires_user_clarification=False,
                allowed_modes=("write",),
                reason="request may execute local commands",
            )

        if _contains_any(lower, ("索引", "embedding", "pgvector", "retrieve", "index build")):
            return IntentDecision(
                intent="index_build",
                confidence=0.76,
                risk_level="medium",
                requires_plan=True,
                requires_user_clarification=False,
                allowed_modes=("readonly", "write"),
                reason="request relates to code index or retrieval workflow",
            )

        if _contains_any(lower, ("review", "审查", "检查代码", "找 bug", "风险")):
            return IntentDecision(
                intent="code_review",
                confidence=0.8,
                risk_level="low",
                requires_plan=False,
                requires_user_clarification=False,
                allowed_modes=("readonly",),
                reason="request asks for review or risk analysis",
            )

        if _contains_any(lower, ("解释", "讲一下", "分析", "总结", "怎样", "为什么", "是什么", "流程")):
            return IntentDecision(
                intent="read_only_analysis",
                confidence=0.78,
                risk_level="low",
                requires_plan=False,
                requires_user_clarification=False,
                allowed_modes=("readonly",),
                reason="request appears to be read-only analysis or explanation",
            )

        return self._unknown(
            (
                "你希望我只解释/分析，还是可以修改项目代码？",
                "如果需要修改，请说明目标文件范围、期望行为和验证方式。",
            ),
            "intent could not be classified confidently",
        )

    def _unknown(self, questions: tuple[str, ...], reason: str) -> IntentDecision:
        return IntentDecision(
            intent="unknown",
            confidence=0.3,
            risk_level="medium",
            requires_plan=True,
            requires_user_clarification=True,
            clarification_questions=questions,
            allowed_modes=("readonly",),
            reason=reason,
        )


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


def _contains_github_url(text: str) -> bool:
    return bool(re.search(r"https?://github\.com/[^/\s]+/[^/\s]+", text))


def _modification_clarifications(text: str) -> list[str]:
    questions: list[str] = []
    if "不要修改" in text or "先不要" in text or "不要改" in text:
        questions.append("你这次是只要方案分析，还是确认可以开始修改代码？")
    if _contains_any(text, ("新增", "实现", "修复", "修改")) and not _contains_any(
        text,
        ("验证", "测试", "命令", "怎么验", "如何验"),
    ):
        questions.append("这次改动完成后希望用什么方式验证？如果没有指定，我会先用语法检查和相关 CLI smoke test。")
    return questions
