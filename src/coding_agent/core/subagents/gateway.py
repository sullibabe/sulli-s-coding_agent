from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console

from ...sandbox.rollback import RollbackManager, SnapshotError
from ...utils.diff import PatchDeclinedError, apply_patch_set
from ..executor import ToolExecutor, ToolMode
from .orchestrator import SUBAGENT_TOOL_SCHEMAS, CandidatePatch, SubagentOrchestrator, SubagentOrchestratorError


@dataclass(slots=True)
class ParentSubagentGateway:
    """Expose delegated workers while retaining candidate registry and final authorization in the parent."""

    workspace_root: Path
    executor: ToolExecutor
    mode: ToolMode
    orchestrator: SubagentOrchestrator | None = None
    console: Console | None = None
    candidates: dict[str, CandidatePatch] = field(default_factory=dict)

    names = frozenset({"delegate_analysis", "delegate_change", "apply_candidate_patch"})

    @property
    def schemas(self) -> list[dict[str, Any]]:
        if self.orchestrator is None:
            return []
        active = self.executor.active_tool_names
        return [
            schema
            for schema in SUBAGENT_TOOL_SCHEMAS
            if (active is None or schema["function"]["name"] in active)
            and (self.mode == "write" or schema["function"]["name"] == "delegate_analysis")
        ]

    async def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self._allowed(name):
            return _error(name, "tool_not_allowed", "subagent capability is not enabled for this intent or mode")
        if name == "delegate_analysis":
            return await self._analysis(arguments)
        if name == "delegate_change":
            return await self._change(arguments)
        return await self._apply_candidate(arguments)

    def _allowed(self, name: str) -> bool:
        if self.orchestrator is None or name not in self.names:
            return False
        if self.mode == "readonly" and name != "delegate_analysis":
            return False
        active = self.executor.active_tool_names
        return active is None or name in active

    async def _analysis(self, arguments: dict[str, Any]) -> dict[str, Any]:
        objective = arguments.get("objective")
        if not isinstance(objective, str) or not objective.strip():
            return _error("delegate_analysis", "invalid_arguments", "objective is required")
        try:
            assert self.orchestrator is not None
            analysis = await self.orchestrator.run_analysis(
                objective,
                include_impact=bool(arguments.get("include_impact", True)),
            )
        except Exception as exc:
            return _error("delegate_analysis", "delegation_failed", str(exc))
        return {"ok": True, "tool": "delegate_analysis", "status": "ok", "data": analysis.as_dict()}

    async def _change(self, arguments: dict[str, Any]) -> dict[str, Any]:
        objective = arguments.get("objective")
        if not isinstance(objective, str) or not objective.strip():
            return _error("delegate_change", "invalid_arguments", "objective is required")
        raw_commands = arguments.get("validation_commands")
        if raw_commands is not None and not isinstance(raw_commands, list):
            return _error("delegate_change", "invalid_arguments", "validation_commands must be an array")
        commands = [str(command) for command in raw_commands or [] if str(command).strip()]
        try:
            assert self.orchestrator is not None
            candidate = await self.orchestrator.run_change(objective, validation_commands=commands)
        except SubagentOrchestratorError as exc:
            return _error("delegate_change", "delegation_failed", str(exc))
        except Exception as exc:
            return _error("delegate_change", "delegation_failed", str(exc))
        self.candidates[candidate.id] = candidate
        return {"ok": True, "tool": "delegate_change", "status": "ok", "data": candidate.as_dict()}

    async def _apply_candidate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        candidate_id = arguments.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            return _error("apply_candidate_patch", "invalid_arguments", "candidate_id is required")
        candidate = self.candidates.get(candidate_id)
        if candidate is None:
            return _error("apply_candidate_patch", "not_found", f"unknown candidate patch: {candidate_id}")
        if not candidate.ready_to_apply:
            return _error(
                "apply_candidate_patch",
                "candidate_not_ready",
                f"security={candidate.security.verdict}, validation_ok={candidate.validation.ok}, validation_skipped={candidate.validation.skipped}",
            )
        try:
            RollbackManager(self.workspace_root).verify_matches(candidate.validation_snapshot)
        except SnapshotError as exc:
            return _error(
                "apply_candidate_patch",
                "candidate_stale",
                f"workspace dependencies changed after validation; delegate and validate again: {exc}",
            )

        active_console = self.console or Console()
        active_console.print(f"[bold]Subagent security verdict:[/bold] {candidate.security.verdict}")
        for finding in candidate.security.findings:
            active_console.print(f"[{finding.severity}] {finding.category}: {finding.description}")
        active_console.print("[bold]Final authorization remains with the parent agent and user.[/bold]")
        try:
            transaction = await asyncio.to_thread(
                apply_patch_set,
                candidate.patch_set,
                require_confirmation=True,
                show_diff=True,
                console=active_console,
            )
        except PatchDeclinedError as exc:
            return _error("apply_candidate_patch", "user_declined", str(exc))
        except Exception as exc:
            return _error("apply_candidate_patch", "patch_failed", str(exc))
        self.executor.patch_transactions[transaction.id] = transaction
        return {
            "ok": True,
            "tool": "apply_candidate_patch",
            "status": "ok",
            "data": {
                "candidate_id": candidate.id,
                "transaction_id": transaction.id,
                "patch_id": candidate.patch_set.id,
                "paths": candidate.patch_set.paths(),
                "diff": candidate.patch_set.unified_diff(),
                "preflight_validation": candidate.validation.model_dump(mode="json"),
                "security": candidate.security.model_dump(mode="json"),
            },
        }


def _error(tool: str, code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "tool": tool, "status": "error", "error": {"code": code, "message": message}}
