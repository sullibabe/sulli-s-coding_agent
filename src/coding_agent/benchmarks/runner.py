from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Literal

from ..core.completion_loop import CompletionPolicy, RalphCompletionLoop
from ..core.intent_gateway import IntentGateway
from ..core.tool_router import ToolRouter
from ..sandbox.command_guard import CommandGuard
from .cases import COMMAND_CASES, COMPLETION_CASES, INTENT_CASES, BenchmarkSuite

RunSuite = Literal["all", "intent", "command", "completion"]


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    suite: BenchmarkSuite
    case_id: str
    ok: bool
    metrics: dict[str, bool]
    expected: dict[str, Any]
    actual: dict[str, Any]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "case_id": self.case_id,
            "ok": self.ok,
            "metrics": self.metrics,
            "expected": self.expected,
            "actual": self.actual,
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    workspace: str
    suite: RunSuite
    results: tuple[BenchmarkResult, ...]
    summary: dict[str, Any]

    @property
    def ok(self) -> bool:
        return bool(self.summary.get("overall_accuracy", 0.0) == 1.0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "workspace": self.workspace,
            "suite": self.suite,
            "summary": self.summary,
            "results": [result.as_dict() for result in self.results],
        }


class BenchmarkRunner:
    """Run deterministic harness benchmarks without calling an LLM.

    These checks exercise the agent-control layer: intent routing, tool profile
    selection, command risk classification, MCP profile selection, and Ralph
    completion self-checks. They are intentionally deterministic so regressions
    are easy to spot before running expensive end-to-end LLM tasks.
    """

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.intent_gateway = IntentGateway()
        self.tool_router = ToolRouter()
        self.command_guard = CommandGuard(self.workspace_root)

    def run(self, suite: RunSuite = "all") -> BenchmarkReport:
        results: list[BenchmarkResult] = []
        if suite in {"all", "intent"}:
            results.extend(self._run_intent_cases())
        if suite in {"all", "command"}:
            results.extend(self._run_command_cases())
        if suite in {"all", "completion"}:
            results.extend(self._run_completion_cases())
        return BenchmarkReport(
            workspace=str(self.workspace_root),
            suite=suite,
            results=tuple(results),
            summary=_summarize(results),
        )

    def _run_intent_cases(self) -> list[BenchmarkResult]:
        results: list[BenchmarkResult] = []
        for case in INTENT_CASES:
            intent = self.intent_gateway.analyze(case.input)
            profile = self.tool_router.select(intent)
            metrics = {
                "intent_match": intent.intent == case.expected_intent,
                "profile_match": profile.name == case.expected_profile,
                "tools_match": profile.tools == case.expected_tools,
                "mcp_match": profile.mcp_servers == case.expected_mcp_servers,
            }
            results.append(
                BenchmarkResult(
                    suite="intent",
                    case_id=case.id,
                    ok=all(metrics.values()),
                    metrics=metrics,
                    expected={
                        "intent": case.expected_intent,
                        "profile": case.expected_profile,
                        "tools": list(case.expected_tools),
                        "mcp_servers": list(case.expected_mcp_servers),
                    },
                    actual={
                        "intent": intent.intent,
                        "confidence": intent.confidence,
"risk_level": intent.risk_level,
                        "source": intent.source,
                        "latency_ms": intent.latency_ms,
                        "slots": dict(intent.slots),
                        "profile": profile.name,
                        "tools": list(profile.tools),
                        "mcp_servers": list(profile.mcp_servers),
                    },
                )
            )
        return results

    def _run_command_cases(self) -> list[BenchmarkResult]:
        results: list[BenchmarkResult] = []
        for case in COMMAND_CASES:
            risk = self.command_guard.validate(case.command)
            metrics = {
                "risk_match": risk.risk_level == case.expected_risk,
                "forbidden_match": risk.forbidden == case.expected_forbidden,
            }
            results.append(
                BenchmarkResult(
                    suite="command",
                    case_id=case.id,
                    ok=all(metrics.values()),
                    metrics=metrics,
                    expected={
                        "risk_level": case.expected_risk,
                        "forbidden": case.expected_forbidden,
                    },
                    actual={
                        "risk_level": risk.risk_level,
                        "forbidden": risk.forbidden,
                        "reasons": list(risk.reasons),
                    },
                )
            )
        return results

    def _run_completion_cases(self) -> list[BenchmarkResult]:
        results: list[BenchmarkResult] = []
        for case in COMPLETION_CASES:
            loop = RalphCompletionLoop(
                CompletionPolicy(
                    enabled=True,
                    target_completion=100,
                    max_iterations=2,
                )
            )
            assessment = loop.assess_finish(
                user_request=case.user_request,
                plan=case.plan,
                all_tool_results=list(case.all_tool_results),
                last_tool_results=list(case.all_tool_results[-1:]),
            )
            metrics = {
                "continue_match": assessment.continue_required == case.expected_continue,
                "completion_floor_match": assessment.completion_percent >= case.expected_min_completion,
            }
            results.append(
                BenchmarkResult(
                    suite="completion",
                    case_id=case.id,
                    ok=all(metrics.values()),
                    metrics=metrics,
                    expected={
                        "continue_required": case.expected_continue,
                        "min_completion": case.expected_min_completion,
                    },
                    actual=assessment.as_dict(),
                )
            )
        return results


def _summarize(results: list[BenchmarkResult]) -> dict[str, Any]:
    metric_values: dict[str, list[bool]] = {}
    suite_values: dict[str, list[bool]] = {}

    for result in results:
        suite_values.setdefault(result.suite, []).append(result.ok)
        for name, value in result.metrics.items():
            metric_values.setdefault(name, []).append(value)

    summary: dict[str, Any] = {
        "total_cases": len(results),
        "passed_cases": sum(1 for result in results if result.ok),
        "failed_cases": sum(1 for result in results if not result.ok),
        "overall_accuracy": _rate(result.ok for result in results),
        "suite_accuracy": {suite: _rate(values) for suite, values in sorted(suite_values.items())},
        "metric_accuracy": {name: _rate(values) for name, values in sorted(metric_values.items())},
    }

    if results:
        summary["mean_case_metric_accuracy"] = round(
            mean(_rate(result.metrics.values()) for result in results),
            4,
        )
    else:
        summary["mean_case_metric_accuracy"] = 0.0
    return summary


def _rate(values: Any) -> float:
    items = list(values)
    if not items:
        return 0.0
    return round(sum(1 for value in items if value) / len(items), 4)
