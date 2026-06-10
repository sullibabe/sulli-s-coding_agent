from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .base import Skill, SkillContext, SkillResult
from .db_diagnostics import DatabaseDiagnosticsSkill
from .index_build import CodeIndexBuildSkill


@dataclass(frozen=True, slots=True)
class SkillSpec:
    """Metadata exposed to the LLM and enforced before a skill runs."""

    name: str
    description: str
    required_mode: str = "readonly"


class SkillRegistry:
    """Small in-process registry for skills that can be exposed as one tool.

    The registry keeps the LLM surface area small: the model sees one `run_skill`
    tool plus a list of allowed skill names, while Python owns construction and
    permission checks for each workflow.
    """

    def __init__(self) -> None:
        self._specs: dict[str, SkillSpec] = {}

    @classmethod
    def default(cls) -> "SkillRegistry":
        registry = cls()
        registry.register(
            SkillSpec(
                name=DatabaseDiagnosticsSkill.name,
                description=DatabaseDiagnosticsSkill.description,
                required_mode="readonly",
            )
        )
        registry.register(
            SkillSpec(
                name=CodeIndexBuildSkill.name,
                description=CodeIndexBuildSkill.description,
                required_mode="write",
            )
        )
        return registry

    def register(self, spec: SkillSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"duplicate skill: {spec.name}")
        self._specs[spec.name] = spec

    def specs(self) -> list[SkillSpec]:
        return list(self._specs.values())

    def names(self) -> list[str]:
        return sorted(self._specs)

    def spec(self, name: str) -> SkillSpec | None:
        return self._specs.get(name)

    async def run(self, name: str, context: SkillContext, *, arguments: dict[str, Any] | None = None) -> SkillResult:
        arguments = arguments or {}
        if name == DatabaseDiagnosticsSkill.name:
            return await DatabaseDiagnosticsSkill().run(context)
        if name == CodeIndexBuildSkill.name:
            return await CodeIndexBuildSkill(
                use_local_embedder=bool(arguments.get("use_local_embedder", False)),
                verify_query=str(arguments.get("verify_query") or "Where is the file search tool implemented?"),
            ).run(context)
        raise KeyError(f"unknown skill: {name}")
