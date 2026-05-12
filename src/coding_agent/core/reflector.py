from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Literal

from ..models.qwen import QwenClient
from .context_manager import ChatMessage, ContextManager

logger = logging.getLogger(__name__)

Decision = Literal["continue", "retry", "finish"]

REFLECTOR_PROMPT = """You are the reflector for a coding agent.

Decide whether the agent should continue, retry, or finish.
Return JSON only:
{
  "decision": "continue" | "retry" | "finish",
  "reason": "short reason",
  "next_step": "short instruction"
}

Choose retry only when the last tool failed in a way that another attempt may fix.
Choose finish when the user request is satisfied or when further tool use is not useful.
"""


@dataclass(frozen=True, slots=True)
class Reflection:
    decision: Decision
    reason: str
    next_step: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "decision": self.decision,
            "reason": self.reason,
            "next_step": self.next_step,
        }


class Reflector:
    def __init__(self, qwen: QwenClient, context_manager: ContextManager) -> None:
        self.qwen = qwen
        self.context_manager = context_manager

    async def reflect(
        self,
        *,
        messages: list[ChatMessage],
        last_tool_results: list[dict[str, Any]],
        step: int,
    ) -> Reflection:
        heuristic = self._heuristic(last_tool_results)
        if heuristic is not None:
            return heuristic

        compact_messages = self.context_manager.trim_messages(messages)
        response = await self.qwen.chat(
            messages=[
                {"role": "system", "content": REFLECTOR_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "step": step,
                            "recent_messages": compact_messages[-8:],
                            "last_tool_results": last_tool_results,
                        },
                        ensure_ascii=False,
                        default=str,
                    ),
                },
            ],
            tools=None,
            tool_choice=None,
            temperature=0.1,
            max_tokens=500,
        )
        parsed = _parse_json_object(_assistant_content(response))
        if parsed is None:
            return Reflection(decision="continue", reason="Reflector returned non-JSON output.")

        decision = str(parsed.get("decision") or "continue")
        if decision not in {"continue", "retry", "finish"}:
            decision = "continue"
        return Reflection(
            decision=decision,  # type: ignore[arg-type]
            reason=str(parsed.get("reason") or ""),
            next_step=str(parsed.get("next_step") or ""),
        )

    def _heuristic(self, last_tool_results: list[dict[str, Any]]) -> Reflection | None:
        if not last_tool_results:
            return None

        if all(result.get("ok") for result in last_tool_results):
            return Reflection(decision="continue", reason="Last tool calls succeeded.")

        retryable_codes = {"timeout", "execution_error", "io_error", "ripgrep_error"}
        for result in last_tool_results:
            error = result.get("error") or {}
            if error.get("code") in retryable_codes:
                return Reflection(decision="retry", reason=f"Retryable tool failure: {error.get('code')}")

        return Reflection(decision="continue", reason="Non-retryable tool failure should be observed by the model.")


def _assistant_content(response: dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "")


def _parse_json_object(content: str) -> dict[str, Any] | None:
    content = content.strip()
    if not content:
        return None
    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            value = json.loads(content[start : end + 1])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None
