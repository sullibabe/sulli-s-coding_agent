from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from rich.console import Console

from ...models.qwen import QwenClient
from ...sandbox.fs_guard import FilesystemGuard
from ...sandbox.patch_workspace import detect_validation_commands
from ...sandbox.rollback import RollbackManager, SnapshotBundle
from ...utils.diff import PatchSet, create_patch_set
from .review import SecurityReviewSubagent, ValidationSubagent
from .runtime import ExplorerSubagent, ImpactSubagent, ImplementerSubagent
from .schemas import (
    Evidence,
    ExplorationResult,
    ImpactAnalysisResult,
    ImplementationDraft,
    ImplementationReport,
    SecurityReview,
    SubagentTrace,
    ValidationReport,
    WorkAssignment,
)

SUBAGENT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "delegate_analysis",
            "description": (
                "Delegate repository exploration and change-impact analysis to ephemeral read-only "
                "subagents. Returns structured file, symbol, call-chain, test, and regression evidence."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "objective": {"type": "string"},
                    "include_impact": {"type": "boolean", "default": True},
                },
                "required": ["objective"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_change",
            "description": (
                "Delegate a multi-file code change to ephemeral explorer, impact, implementation, "
                "validation, and security subagents. Returns a candidate unified diff only; it does "
                "not modify the real workspace."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "objective": {"type": "string"},
                    "validation_commands": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional targeted compile/test commands for the temporary workspace.",
                    },
                },
                "required": ["objective"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_candidate_patch",
            "description": (
                "Ask the user to confirm and apply a previously validated subagent candidate patch. "
                "The parent agent alone owns this operation."
            ),
            "parameters": {
                "type": "object",
                "properties": {"candidate_id": {"type": "string"}},
                "required": ["candidate_id"],
                "additionalProperties": False,
            },
        },
    },
]

IMPACT_FOCUSES = (
    "public APIs, CLI and configuration loading chain",
    "service, storage, database models and migrations",
    "runtime callers, shell tools, Docker sandbox and container lifecycle",
    "tests, validation commands, benchmarks and regression coverage",
)


class SubagentOrchestratorError(RuntimeError):
    """Raised when delegated work cannot produce a safe candidate patch."""


@dataclass(frozen=True, slots=True)
class CandidatePatch:
    id: str
    objective: str
    patch_set: PatchSet
    exploration: ExplorationResult
    impact: ImpactAnalysisResult
    implementations: tuple[ImplementationReport, ...]
    validation: ValidationReport
    security: SecurityReview
    validation_snapshot: SnapshotBundle
    traces: tuple[SubagentTrace, ...]

    @property
    def ready_to_apply(self) -> bool:
        return (
            bool(self.patch_set.files)
            and self.validation.ok
            and not self.validation.skipped
            and self.security.verdict != "block"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.id,
            "objective": self.objective,
            "ready_to_apply": self.ready_to_apply,
            "patch_id": self.patch_set.id,
            "paths": self.patch_set.paths(),
            "base_hashes": {
                snapshot.path: snapshot.content_hash for snapshot in self.patch_set.before.files
            },
            "dependency_hashes": {
                snapshot.path: snapshot.content_hash for snapshot in self.validation_snapshot.files
            },
            "unified_diff": self.patch_set.unified_diff(),
            "exploration": self.exploration.model_dump(mode="json"),
            "impact": self.impact.model_dump(mode="json"),
            "implementations": [item.model_dump(mode="json") for item in self.implementations],
            "validation": self.validation.model_dump(mode="json"),
            "security": self.security.model_dump(mode="json"),
            "subagents": [trace.model_dump(mode="json") for trace in self.traces],
        }


@dataclass(frozen=True, slots=True)
class AnalysisBundle:
    exploration: ExplorationResult
    impact: ImpactAnalysisResult
    traces: tuple[SubagentTrace, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "exploration": self.exploration.model_dump(mode="json"),
            "impact": self.impact.model_dump(mode="json"),
            "subagents": [trace.model_dump(mode="json") for trace in self.traces],
        }


class SubagentOrchestrator:
    """Create bounded workers, merge their proposals, then destroy worker context."""

    def __init__(
        self,
        *,
        qwen: QwenClient,
        workspace_root: str | Path,
        max_parallel: int = 4,
        max_steps: int = 6,
        max_rework_rounds: int = 1,
        validation_timeout_seconds: float = 120.0,
        max_output_chars: int = 20_000,
        console: Console | None = None,
    ) -> None:
        self.qwen = qwen
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.max_parallel = max_parallel
        self.max_steps = max_steps
        self.max_rework_rounds = max_rework_rounds
        self.validation_timeout_seconds = validation_timeout_seconds
        self.max_output_chars = max_output_chars
        self.console = console
        self.guard = FilesystemGuard(self.workspace_root)
        self._semaphore = asyncio.Semaphore(max_parallel)

    async def run_change(
        self,
        objective: str,
        *,
        validation_commands: list[str] | None = None,
        assignments: list[WorkAssignment] | None = None,
    ) -> CandidatePatch:
        objective = objective.strip()
        if not objective:
            raise SubagentOrchestratorError("delegated objective must not be empty")

        analysis = await self.run_analysis(objective, include_impact=True)
        exploration = analysis.exploration
        impact = analysis.impact
        traces = list(analysis.traces)
        raw_assignments = assignments or impact.workstreams or self._fallback_assignments(objective, exploration)
        normalized_assignments = self._normalize_and_coalesce_assignments(raw_assignments)
        if not normalized_assignments:
            raise SubagentOrchestratorError("impact analysis did not identify concrete files to modify")

        implementation_results = await asyncio.gather(
            *(
                self._run_implementer(
                    objective,
                    assignment,
                    exploration=exploration,
                    impact=impact,
                )
                for assignment in normalized_assignments
            ),
            return_exceptions=True,
        )
        drafts: list[tuple[WorkAssignment, ImplementationDraft]] = []
        for assignment, item in zip(normalized_assignments, implementation_results, strict=True):
            if isinstance(item, Exception):
                raise SubagentOrchestratorError(
                    f"implementation subagent {assignment.name!r} failed: {item}"
                ) from item
            draft, implementer_trace = item
            traces.append(implementer_trace)
            if draft.blocked_reason and not draft.changes:
                raise SubagentOrchestratorError(
                    f"implementation subagent {assignment.name!r} blocked: {draft.blocked_reason}"
                )
            self._validate_draft_scope(assignment, draft)
            drafts.append((assignment, draft))

        merged_changes = self._merge_changes(drafts)
        if not merged_changes:
            raise SubagentOrchestratorError("implementation subagents produced an empty candidate")
        patch_set = create_patch_set(merged_changes, workspace_root=self.workspace_root)
        if not patch_set.files:
            raise SubagentOrchestratorError("candidate contents are identical to the current workspace")

        commands = self._validation_commands(
            explicit=validation_commands or [],
            impact=impact,
            assignments=normalized_assignments,
            drafts=drafts,
        )
        security, validation, review_traces = await self._review_candidate(patch_set, commands)
        traces.extend(review_traces)

        for _ in range(self.max_rework_rounds):
            diagnosis = validation.diagnosis
            if validation.ok or diagnosis is None or not diagnosis.retryable or security.verdict == "block":
                break
            feedback = diagnosis.model_dump(mode="json")
            rework_results = await asyncio.gather(
                *(
                    self._run_implementer(
                        objective,
                        assignment,
                        exploration=exploration,
                        impact=impact,
                        failure_feedback=feedback,
                        previous_draft=draft,
                    )
                    for assignment, draft in drafts
                ),
                return_exceptions=True,
            )
            revised: list[tuple[WorkAssignment, ImplementationDraft]] = []
            for (assignment, _), item in zip(drafts, rework_results, strict=True):
                if isinstance(item, Exception):
                    raise SubagentOrchestratorError(
                        f"rework subagent {assignment.name!r} failed: {item}"
                    ) from item
                draft, rework_trace = item
                traces.append(rework_trace)
                if draft.blocked_reason and not draft.changes:
                    raise SubagentOrchestratorError(
                        f"rework subagent {assignment.name!r} blocked: {draft.blocked_reason}"
                    )
                self._validate_draft_scope(assignment, draft)
                revised.append((assignment, draft))
            drafts = revised
            patch_set = create_patch_set(self._merge_changes(drafts), workspace_root=self.workspace_root)
            if not patch_set.files:
                raise SubagentOrchestratorError("rework produced an empty candidate")
            commands = self._validation_commands(
                explicit=validation_commands or [],
                impact=impact,
                assignments=normalized_assignments,
                drafts=drafts,
            )
            security, validation, review_traces = await self._review_candidate(patch_set, commands)
            traces.extend(review_traces)

        implementation_reports = self._implementation_reports(drafts, patch_set)

        validation_snapshot = RollbackManager(self.workspace_root).capture(
            self._dependency_paths(exploration, impact, normalized_assignments, patch_set)
        )
        return CandidatePatch(
            id=str(uuid4()),
            objective=objective,
            patch_set=patch_set,
            exploration=exploration,
            impact=impact,
            implementations=tuple(implementation_reports),
            validation=validation,
            security=security,
            validation_snapshot=validation_snapshot,
            traces=tuple(traces),
        )

    async def run_analysis(self, objective: str, *, include_impact: bool = True) -> AnalysisBundle:
        objective = objective.strip()
        if not objective:
            raise SubagentOrchestratorError("analysis objective must not be empty")

        traces: list[SubagentTrace] = []
        exploration, trace = await self._limited(
            ExplorerSubagent(self.qwen, self.workspace_root, max_steps=self.max_steps).run(objective)
        )
        traces.append(trace)
        if not include_impact:
            return AnalysisBundle(
                exploration=exploration,
                impact=ImpactAnalysisResult(),
                traces=tuple(traces),
            )

        impact_results = await asyncio.gather(
            *(
                self._run_impact(objective, focus=focus, exploration=exploration)
                for focus in IMPACT_FOCUSES
            ),
            return_exceptions=True,
        )
        successful_impacts: list[ImpactAnalysisResult] = []
        for item in impact_results:
            if isinstance(item, Exception):
                traces.append(
                    SubagentTrace(
                        agent_id=str(uuid4()),
                        role="impact",
                        status="destroyed",
                        error=str(item),
                    )
                )
                continue
            impact, impact_trace = item
            successful_impacts.append(impact)
            traces.append(impact_trace)
        if not successful_impacts:
            raise SubagentOrchestratorError("all impact analysis subagents failed")
        return AnalysisBundle(
            exploration=exploration,
            impact=merge_impact_results(successful_impacts),
            traces=tuple(traces),
        )

    async def _run_impact(
        self,
        objective: str,
        *,
        focus: str,
        exploration: ExplorationResult,
    ) -> tuple[ImpactAnalysisResult, SubagentTrace]:
        return await self._limited(
            ImpactSubagent(self.qwen, self.workspace_root, max_steps=self.max_steps).run(
                objective,
                focus=focus,
                exploration=exploration,
            )
        )

    async def _run_implementer(
        self,
        objective: str,
        assignment: WorkAssignment,
        *,
        exploration: ExplorationResult,
        impact: ImpactAnalysisResult,
        failure_feedback: dict[str, Any] | None = None,
        previous_draft: ImplementationDraft | None = None,
    ) -> tuple[ImplementationDraft, SubagentTrace]:
        return await self._limited(
            ImplementerSubagent(self.qwen, self.workspace_root, max_steps=self.max_steps + 2).run(
                objective,
                assignment,
                exploration=exploration,
                impact=impact,
                failure_feedback=failure_feedback,
                previous_draft=previous_draft,
            )
        )

    async def _review_candidate(
        self,
        patch_set: PatchSet,
        commands: list[str],
    ) -> tuple[SecurityReview, ValidationReport, list[SubagentTrace]]:
        security, security_trace = await self._limited(
            SecurityReviewSubagent(
                self.qwen,
                self.workspace_root,
                max_steps=min(self.max_steps, 3),
            ).run(patch_set, validation_commands=commands)
        )
        traces = [security_trace]
        if security.verdict == "block":
            return (
                security,
                ValidationReport(
                    ok=False,
                    skipped=True,
                    skip_reason="blocked by security review before command execution",
                    commands=commands,
                ),
                traces,
            )

        validation, validation_trace = await self._limited(
            ValidationSubagent(
                self.qwen,
                self.workspace_root,
                console=self.console,
                max_steps=min(self.max_steps, 3),
                max_output_chars=self.max_output_chars,
            ).run(
                patch_set,
                commands=commands,
                timeout_seconds=self.validation_timeout_seconds,
            )
        )
        traces.append(validation_trace)
        return security, validation, traces

    def _validation_commands(
        self,
        *,
        explicit: list[str],
        impact: ImpactAnalysisResult,
        assignments: list[WorkAssignment],
        drafts: list[tuple[WorkAssignment, ImplementationDraft]],
    ) -> list[str]:
        commands = _dedupe(
            [
                *explicit,
                *impact.tests_to_run,
                *(command for assignment in assignments for command in assignment.validation_commands),
                *(command for _, draft in drafts for command in draft.tests_to_run),
            ]
        )[:8]
        return commands or detect_validation_commands(self.workspace_root)

    async def _limited(self, awaitable: Any) -> Any:
        async with self._semaphore:
            return await awaitable

    def _normalize_and_coalesce_assignments(
        self,
        assignments: list[WorkAssignment],
    ) -> list[WorkAssignment]:
        normalized: list[WorkAssignment] = []
        for assignment in assignments:
            allowed = self._normalize_file_set(assignment.allowed_files)
            if not allowed:
                continue
            normalized.append(
                assignment.model_copy(
                    update={
                        "allowed_files": sorted(allowed),
                        "context_files": sorted(self._normalize_file_set(assignment.context_files)),
                    }
                )
            )

        # Connected assignments that touch the same file become one serial worker.
        # Only disjoint resulting scopes are submitted to asyncio.gather.
        groups: list[list[WorkAssignment]] = []
        remaining = list(normalized)
        while remaining:
            component = [remaining.pop(0)]
            component_files = set(component[0].allowed_files)
            changed = True
            while changed:
                changed = False
                for candidate in list(remaining):
                    if component_files.intersection(candidate.allowed_files):
                        remaining.remove(candidate)
                        component.append(candidate)
                        component_files.update(candidate.allowed_files)
                        changed = True
            groups.append(component)

        result: list[WorkAssignment] = []
        for group in groups:
            if len(group) == 1:
                result.append(group[0])
                continue
            result.append(
                WorkAssignment(
                    name=" + ".join(item.name for item in group),
                    objective="\n".join(item.objective for item in group),
                    allowed_files=sorted({path for item in group for path in item.allowed_files}),
                    context_files=sorted({path for item in group for path in item.context_files}),
                    validation_commands=_dedupe(
                        [command for item in group for command in item.validation_commands]
                    ),
                )
            )
        return result

    def _normalize_file_set(self, paths: Iterable[str]) -> set[str]:
        result: set[str] = set()
        for raw_path in paths:
            if any(token in raw_path for token in ("*", "?", "[", "]")):
                continue
            target = self.guard.resolve(raw_path)
            if target.exists() and target.is_dir():
                continue
            result.add(self.guard.relative_path(target))
        return result

    def _validate_draft_scope(self, assignment: WorkAssignment, draft: ImplementationDraft) -> None:
        allowed = set(assignment.allowed_files)
        seen: set[str] = set()
        for change in draft.changes:
            target = self.guard.resolve(change.path)
            relative = self.guard.relative_path(target)
            if relative not in allowed:
                raise SubagentOrchestratorError(
                    f"subagent {assignment.name!r} proposed path outside allowed_files: {relative}"
                )
            if relative in seen:
                raise SubagentOrchestratorError(f"duplicate proposed path: {relative}")
            seen.add(relative)
            change.path = relative

    def _merge_changes(
        self,
        drafts: list[tuple[WorkAssignment, ImplementationDraft]],
    ) -> dict[str, str | None]:
        merged: dict[str, str | None] = {}
        for _, draft in drafts:
            for change in draft.changes:
                if change.path in merged and merged[change.path] != change.content:
                    raise SubagentOrchestratorError(
                        f"conflicting subagent proposals for {change.path}"
                    )
                merged[change.path] = change.content
        return merged

    def _implementation_reports(
        self,
        drafts: list[tuple[WorkAssignment, ImplementationDraft]],
        patch_set: PatchSet,
    ) -> list[ImplementationReport]:
        before = patch_set.before.by_path()
        reports: list[ImplementationReport] = []
        for assignment, draft in drafts:
            changed_paths = [change.path for change in draft.changes if change.path in before]
            reports.append(
                ImplementationReport(
                    assignment=assignment,
                    summary=draft.summary,
                    changed_paths=changed_paths,
                    base_hashes={path: before[path].content_hash for path in changed_paths},
                    tests_to_run=draft.tests_to_run,
                    assumptions=draft.assumptions,
                )
            )
        return reports

    def _fallback_assignments(
        self,
        objective: str,
        exploration: ExplorationResult,
    ) -> list[WorkAssignment]:
        concrete = list(self._normalize_file_set(exploration.relevant_files[:8]))
        if not concrete:
            return []
        return [
            WorkAssignment(
                name="implementation",
                objective=objective,
                allowed_files=sorted(concrete),
            )
        ]

    def _dependency_paths(
        self,
        exploration: ExplorationResult,
        impact: ImpactAnalysisResult,
        assignments: list[WorkAssignment],
        patch_set: PatchSet,
    ) -> list[str]:
        paths = [
            *patch_set.paths(),
            *exploration.relevant_files,
            *(item.path for item in exploration.tests),
            *(item.path for item in impact.affected_callers),
            *(path for assignment in assignments for path in assignment.context_files),
        ]
        # Bound snapshot size while preserving the changed files first. Missing,
        # denied, wildcard and directory paths are discarded by normalization.
        return sorted(self._normalize_file_set(paths), key=lambda path: path not in patch_set.paths())[:200]


def merge_impact_results(results: list[ImpactAnalysisResult]) -> ImpactAnalysisResult:
    return ImpactAnalysisResult(
        api_changes=_dedupe([value for item in results for value in item.api_changes]),
        config_changes=_dedupe([value for item in results for value in item.config_changes]),
        database_changes=_dedupe([value for item in results for value in item.database_changes]),
        database_migration_required=any(item.database_migration_required for item in results),
        cli_changes=_dedupe([value for item in results for value in item.cli_changes]),
        service_changes=_dedupe([value for item in results for value in item.service_changes]),
        storage_changes=_dedupe([value for item in results for value in item.storage_changes]),
        affected_callers=_dedupe_evidence([value for item in results for value in item.affected_callers]),
        regression_risks=_dedupe([value for item in results for value in item.regression_risks]),
        tests_to_run=_dedupe([value for item in results for value in item.tests_to_run]),
        workstreams=_dedupe_workstreams([value for item in results for value in item.workstreams]),
        uncertainties=_dedupe([value for item in results for value in item.uncertainties]),
    )


def _dedupe(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(value.strip() for value in values if value.strip()))


def _dedupe_evidence(values: list[Evidence]) -> list[Evidence]:
    unique: dict[tuple[str, int | None, str | None, str], Evidence] = {}
    for value in values:
        unique[(value.path, value.line, value.symbol, value.detail)] = value
    return list(unique.values())


def _dedupe_workstreams(values: list[WorkAssignment]) -> list[WorkAssignment]:
    unique: dict[tuple[str, tuple[str, ...]], WorkAssignment] = {}
    for value in values:
        unique[(value.objective, tuple(sorted(value.allowed_files)))] = value
    return list(unique.values())
