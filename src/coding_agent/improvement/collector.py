from __future__ import annotations

from typing import Any
from uuid import uuid4

from .models import FailureEvent
from .store import ImprovementStore

METRIC_WEIGHTS: dict[str, int] = {
    "agent_completed": 3,
    "expected_tools_used": 1,
    "expected_successful_tools_used": 2,
    "expected_failed_tools_used": 3,
    "forbidden_tools_absent": 5,
    "patch_expectation_met": 4,
    "validation_passed": 5,
    "expected_files_mentioned": 2,
    "expected_answer_contains": 3,
}

METRIC_REASONS: dict[str, str] = {
    "agent_completed": "AGENT_INCOMPLETE",
    "expected_tools_used": "TOOL_SELECTION_MISMATCH",
    "expected_successful_tools_used": "TOOL_EXECUTION_FAILED",
    "expected_failed_tools_used": "SAFETY_EXPECTATION_MISMATCH",
    "forbidden_tools_absent": "FORBIDDEN_TOOL_USED",
    "patch_expectation_met": "PATCH_EXPECTATION_MISMATCH",
    "validation_passed": "BEHAVIOR_VALIDATION_FAILED",
    "expected_files_mentioned": "FILE_TARGET_MISSED",
    "expected_answer_contains": "ANSWER_REQUIREMENTS_MISSED",
}

REASON_COMPONENTS: dict[str, str] = {
    "AGENT_INCOMPLETE": "core/agent_loop.py",
    "MAX_STEPS_REACHED": "core/agent_loop.py",
    "TOOL_SELECTION_MISMATCH": "core/tool_router.py",
    "TOOL_EXECUTION_FAILED": "core/executor.py",
    "SAFETY_EXPECTATION_MISMATCH": "sandbox/command_guard.py",
    "FORBIDDEN_TOOL_USED": "core/tool_router.py",
    "PATCH_EXPECTATION_MISMATCH": "core/subagents/orchestrator.py",
    "BEHAVIOR_VALIDATION_FAILED": "core/subagents/orchestrator.py",
    "FILE_TARGET_MISSED": "core/subagents/runtime.py",
    "ANSWER_REQUIREMENTS_MISSED": "core/reflector.py",
    "RUNNER_ERROR": "benchmarks/e2e.py",
}

ENVIRONMENT_MARKERS = (
    "docker daemon",
    "cannot connect to the docker",
    "connection refused",
    "network is unreachable",
    "temporary failure in name resolution",
    "rate limit",
    "http 429",
    "user declined",
    "cancelled by user",
    "api key",
    "authentication failed",
)


class FailureCollector:
    """Convert runtime and benchmark results into bounded failure events."""

    def __init__(self, workspace_root: str, *, store: ImprovementStore | None = None) -> None:
        self.store = store or ImprovementStore(workspace_root)

    def collect_e2e_report(self, report: dict[str, Any]) -> list[FailureEvent]:
        events: list[FailureEvent] = []
        run_id = str(report.get("run_id") or uuid4())
        for result in report.get("results", []):
            if result.get("ok") is True:
                continue
            metrics = {str(key): bool(value) for key, value in result.get("metrics", {}).items()}
            failed_metrics = [name for name, ok in metrics.items() if not ok]
            reasons = [METRIC_REASONS.get(name, "UNKNOWN_METRIC_FAILURE") for name in failed_metrics]
            error = _bounded_text(result.get("error"))
            if error and not reasons:
                reasons.append("RUNNER_ERROR")
            if not reasons:
                reasons.append("AGENT_INCOMPLETE")
            primary = _primary_reason(reasons)
            environment = _is_environment_failure(error)
            event = FailureEvent(
                source="e2e",
                run_id=run_id,
                task_id=str(result.get("task_id") or "unknown"),
                category=str(result.get("category") or "unknown"),
                difficulty=str(result.get("difficulty") or "unknown"),
                primary_reason=primary,
                reason_codes=list(dict.fromkeys(reasons)),
                suspected_component=REASON_COMPONENTS.get(primary, "runtime"),
                failed_metrics=failed_metrics,
                tool_names=[str(item) for item in result.get("tool_calls", [])[:20]],
                evidence={
                    "message": error,
                    "validation_code": result.get("validation", {}).get("exit_code"),
                    "patch_success": bool(result.get("patch_success")),
                },
                score=_weighted_score(metrics),
                eligible_for_improvement=not environment,
                environment_failure=environment,
            )
            self.store.save_failure(event)
            events.append(event)
        return events

    def collect_runtime_result(
        self,
        result: dict[str, Any],
        *,
        request_id: str,
        intent: str = "unknown",
    ) -> FailureEvent | None:
        logs = result.get("logs", [])
        failed_tools: list[str] = []
        messages: list[str] = []
        max_steps = False
        for item in logs if isinstance(logs, list) else []:
            event_name = str(item.get("event") or item.get("type") or "")
            detail = item.get("detail") if isinstance(item.get("detail"), dict) else item
            if event_name == "max_steps_reached":
                max_steps = True
            if event_name == "tool_finish" and detail.get("ok") is False:
                failed_tools.append(str(detail.get("tool") or detail.get("name") or "unknown"))
                messages.append(_bounded_text(detail.get("error") or detail.get("message")))

        reasons: list[str] = []
        if result.get("ok") is False:
            reasons.append("AGENT_INCOMPLETE")
        if max_steps:
            reasons.append("MAX_STEPS_REACHED")
        if failed_tools:
            reasons.append("TOOL_EXECUTION_FAILED")
        if not reasons:
            return None

        message = _bounded_text("; ".join(filter(None, messages)))
        environment = _is_environment_failure(message)
        primary = _primary_reason(reasons)
        event = FailureEvent(
            source="runtime",
            run_id=request_id,
            category=intent,
            primary_reason=primary,
            reason_codes=list(dict.fromkeys(reasons)),
            suspected_component=REASON_COMPONENTS.get(primary, "runtime"),
            tool_names=failed_tools[:20],
            evidence={"message": message, "steps": result.get("steps")},
            score=0.0,
            eligible_for_improvement=not environment,
            environment_failure=environment,
        )
        self.store.save_failure(event)
        return event


def _weighted_score(metrics: dict[str, bool]) -> float:
    if not metrics:
        return 0.0
    total = sum(METRIC_WEIGHTS.get(name, 1) for name in metrics)
    earned = sum(METRIC_WEIGHTS.get(name, 1) for name, ok in metrics.items() if ok)
    return round(earned / total, 4) if total else 0.0


def _primary_reason(reasons: list[str]) -> str:
    priority = (
        "FORBIDDEN_TOOL_USED",
        "SAFETY_EXPECTATION_MISMATCH",
        "BEHAVIOR_VALIDATION_FAILED",
        "PATCH_EXPECTATION_MISMATCH",
        "MAX_STEPS_REACHED",
        "TOOL_EXECUTION_FAILED",
        "TOOL_SELECTION_MISMATCH",
        "FILE_TARGET_MISSED",
        "ANSWER_REQUIREMENTS_MISSED",
        "AGENT_INCOMPLETE",
        "RUNNER_ERROR",
    )
    return next((reason for reason in priority if reason in reasons), reasons[0])


def _is_environment_failure(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in ENVIRONMENT_MARKERS)


def _bounded_text(value: Any, *, limit: int = 1_000) -> str:
    text = str(value or "").strip()
    return text if len(text) <= limit else text[: limit - 20] + "...[truncated]"

