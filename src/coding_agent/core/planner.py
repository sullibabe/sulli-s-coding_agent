from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..models.qwen import QwenClient

logger = logging.getLogger(__name__)

PLANNER_PROMPT = """You are the planner for a coding agent.

Create a concise execution plan for the user's request.
Return JSON only, with this shape:
{
  "goal": "short goal",
  "steps": ["step 1", "step 2"],
  "risks": ["risk 1"],
  "done_when": "completion criteria"
}

Do not call tools. Do not include markdown.
"""


@dataclass(frozen=True, slots=True)
class Plan:
    goal: str
    steps: tuple[str, ...]
    risks: tuple[str, ...] = field(default_factory=tuple)
    done_when: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "steps": list(self.steps),
            "risks": list(self.risks),
            "done_when": self.done_when,
        }


class Planner:
    def __init__(self, qwen: QwenClient) -> None:
        self.qwen = qwen

    async def generate_plan(self, *, user_request: str, workspace_root: str | Path) -> Plan:
        response = await self.qwen.chat(
            messages=[
                {"role": "system", "content": PLANNER_PROMPT},
                {
                    "role": "user",
                    "content": f"Workspace: {Path(workspace_root).resolve()}\n\nUser request:\n{user_request}",
                },
            ],
            tools=None,
            tool_choice=None,
            temperature=0.1,
            max_tokens=900,
        )
        content = _assistant_content(response)
        parsed = _parse_json_object(content)
        if parsed is None:
            logger.warning("planner returned non-json response; falling back to one-step plan")
            return Plan(
                goal=user_request.strip(),
                steps=("Inspect the workspace and complete the request.",),
                risks=("Planner returned non-JSON output.",),
                done_when="The user request has been answered or implemented.",
            )

        steps = parsed.get("steps")
        risks = parsed.get("risks", [])
        return Plan(
            goal=str(parsed.get("goal") or user_request.strip()),
            steps=tuple(str(step) for step in steps) if isinstance(steps, list) and steps else ("Complete the request.",),
            risks=tuple(str(risk) for risk in risks) if isinstance(risks, list) else (),
            done_when=str(parsed.get("done_when") or "The user request is satisfied."),
        )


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
