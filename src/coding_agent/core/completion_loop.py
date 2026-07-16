from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class CompletionPolicy:
    enabled: bool = False
    target_completion: int = 100
    max_iterations: int = 8
    allow_user_interrupt: bool = True

    def as_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "target_completion": self.target_completion,
            "max_iterations": self.max_iterations,
            "allow_user_interrupt": self.allow_user_interrupt,
        }


@dataclass(frozen=True, slots=True)
class CompletionAssessment:
    completion_percent: int
    remaining_gaps: tuple[str, ...] = field(default_factory=tuple)
    checked_items: tuple[str, ...] = field(default_factory=tuple)
    continue_required: bool = False
    stop_reason: str = ""
    iteration: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "completion_percent": self.completion_percent,
            "remaining_gaps": list(self.remaining_gaps),
            "checked_items": list(self.checked_items),
            "continue_required": self.continue_required,
            "stop_reason": self.stop_reason,
            "iteration": self.iteration,
        }


class RalphCompletionLoop:
    """Optional self-check loop before the agent is allowed to stop.

    The loop is deliberately conservative and bounded. It does not claim true
    mathematical completion; it prevents obvious premature stopping when recent
    tool calls failed or the requested target completion has not been reached.
    """

    def __init__(self, policy: CompletionPolicy | None = None) -> None:
        self.policy = policy or CompletionPolicy()
        self.iterations = 0

    def assess_finish(
        self,
        *,
        user_request: str,
        plan: dict[str, Any] | None,
        all_tool_results: list[dict[str, Any]],
        last_tool_results: list[dict[str, Any]] | None = None,
    ) -> CompletionAssessment:
        if not self.policy.enabled:
            return CompletionAssessment(
                completion_percent=100,
                continue_required=False,
                stop_reason="completion loop disabled",
            )

        gaps, checked_items = self._remaining_gaps(
            user_request=user_request,
            plan=plan,
            all_tool_results=all_tool_results,
            last_tool_results=last_tool_results or [],
        )
        completion = self._estimate_completion(gaps)
        if self.iterations >= self.policy.max_iterations:
            return CompletionAssessment(
                completion_percent=completion,
                remaining_gaps=tuple(gaps),
                checked_items=tuple(checked_items),
                continue_required=False,
                stop_reason="max completion iterations reached",
                iteration=self.iterations,
            )

        continue_required = bool(gaps) and completion < self.policy.target_completion
        if continue_required:
            self.iterations += 1

        return CompletionAssessment(
            completion_percent=completion,
            remaining_gaps=tuple(gaps),
            checked_items=tuple(checked_items),
            continue_required=continue_required,
            stop_reason="target completion reached" if not continue_required else "",
            iteration=self.iterations,
        )

    def _remaining_gaps(
        self,
        *,
        user_request: str,
        plan: dict[str, Any] | None,
        all_tool_results: list[dict[str, Any]],
        last_tool_results: list[dict[str, Any]],
    ) -> tuple[list[str], list[str]]:
        gaps: list[str] = []
        checked_items = [
            "recent tool failures",
            "request intent keywords",
            "patch application status",
            "verification status",
        ]

        for result in all_tool_results:
            if result.get("ok"):
                continue
            error = result.get("error") or {}
            code = error.get("code") or "unknown_error"
            message = error.get("message") or ""
            gaps.append(f"tool {result.get('tool') or 'unknown'} failed with {code}: {message}")

        request_text = user_request.lower()
        tool_names = [str(result.get("tool") or "") for result in all_tool_results]
        ok_tool_names = [str(result.get("tool") or "") for result in all_tool_results if result.get("ok")]
        requires_code_change = _contains_any(
            request_text,
            ("修改", "实现", "新增", "删除", "重构", "修复", "改成", "写入", "apply patch"),
        )
        requires_verification = _contains_any(
            request_text,
            ("验证", "测试", "编译", "运行", "test", "compile", "verify", "build"),
        )

        if requires_code_change:
            if not any(name in {"read_file", "search_files", "list_files"} for name in tool_names):
                gaps.append("code-change request reached finish without inspecting workspace files")
            if not any(name in {"apply_patch", "apply_candidate_patch"} for name in ok_tool_names):
                gaps.append("code-change request reached finish without a successful apply_patch")

        if requires_verification and not _has_successful_verification(all_tool_results):
            gaps.append("request mentions verification/build/test but no successful verification result was observed")

        for result in all_tool_results:
            if result.get("tool") not in {"apply_patch", "apply_candidate_patch"} or not result.get("ok"):
                continue
            data = result.get("data") or {}
            validation = data.get("preflight_validation")
            if isinstance(validation, dict):
                if validation.get("ok") is False:
                    gaps.append("patch preflight validation did not pass")
                elif validation.get("skipped") and requires_verification:
                    gaps.append(f"patch validation was skipped: {validation.get('skip_reason') or 'unknown reason'}")

        if not all_tool_results and _plan_mentions_action(plan):
            gaps.append("plan contains action steps, but no tool execution was observed")

        return _dedupe(gaps), checked_items

    def _estimate_completion(self, gaps: list[str]) -> int:
        if not gaps:
            return 100
        return max(40, 100 - min(len(gaps) * 20, 60))


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


def _has_successful_verification(results: list[dict[str, Any]]) -> bool:
    for result in results:
        if not result.get("ok"):
            continue
        if result.get("tool") == "run_command":
            return True
        if result.get("tool") in {"apply_patch", "apply_candidate_patch"}:
            validation = (result.get("data") or {}).get("preflight_validation")
            if isinstance(validation, dict) and validation.get("ok") and not validation.get("skipped"):
                return True
    return False


def _plan_mentions_action(plan: dict[str, Any] | None) -> bool:
    if not plan:
        return False
    rendered = str(plan).lower()
    return _contains_any(rendered, ("tool", "read", "search", "patch", "command", "修改", "执行", "验证"))


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result
