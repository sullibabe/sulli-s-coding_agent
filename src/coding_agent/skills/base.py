from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

SkillLevel = Literal["ok", "warn", "error"]


@dataclass(frozen=True, slots=True)
class SkillContext:
    """Runtime context shared by all skills.

    A skill should not guess the workspace from random process state once the
    caller has provided it. Keeping the workspace explicit makes the same skill
    usable from CLI, HTTP, tests, and future agent-loop integrations.
    """

    workspace_root: Path
    dry_run: bool = False

    @classmethod
    def from_workspace(cls, workspace_root: str | Path, *, dry_run: bool = False) -> "SkillContext":
        return cls(workspace_root=Path(workspace_root).expanduser().resolve(), dry_run=dry_run)


@dataclass(frozen=True, slots=True)
class SkillCheck:
    """One observable step in a skill run.

    Skills intentionally return checks instead of only raising exceptions. This
    is useful for troubleshooting flows: a failed database connection should be
    shown together with the config path, URL driver, and next recommended fix.
    """

    name: str
    level: SkillLevel
    message: str
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.level == "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "level": self.level,
            "message": self.message,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class SkillResult:
    """Structured skill output that can be printed, logged, or fed to an agent."""

    skill: str
    ok: bool
    checks: list[SkillCheck]
    data: dict[str, Any] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "skill": self.skill,
            "ok": self.ok,
            "checks": [check.as_dict() for check in self.checks],
            "data": self.data,
            "recommendations": self.recommendations,
        }


class Skill(Protocol):
    """Minimal protocol for reusable task procedures.

    Tool functions are atomic actions such as read_file or run_command. A skill
    is a named procedure that coordinates several actions into a stable workflow,
    for example "diagnose database" or "build code index".
    """

    name: str
    description: str

    async def run(self, context: SkillContext) -> SkillResult:
        ...
