from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

SubagentRole = Literal["explorer", "impact", "implementer", "validator", "security"]
Severity = Literal["low", "medium", "high", "critical"]
SecurityVerdict = Literal["allow", "review", "block"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Evidence(StrictModel):
    path: str
    line: int | None = None
    symbol: str | None = None
    detail: str


class ExplorationResult(StrictModel):
    relevant_files: list[str] = Field(default_factory=list)
    symbol_definitions: list[Evidence] = Field(default_factory=list)
    call_sites: list[Evidence] = Field(default_factory=list)
    entry_points: list[Evidence] = Field(default_factory=list)
    tests: list[Evidence] = Field(default_factory=list)
    impacted_modules: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


class WorkAssignment(StrictModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    objective: str
    allowed_files: list[str]
    context_files: list[str] = Field(default_factory=list)
    validation_commands: list[str] = Field(default_factory=list)

    @field_validator("allowed_files", "context_files")
    @classmethod
    def require_relative_paths(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        for value in values:
            path = value.strip().replace("\\", "/")
            if not path or path.startswith("/") or ":/" in path or path == ".." or path.startswith("../"):
                raise ValueError(f"subagent paths must be workspace-relative: {value!r}")
            normalized.append(path)
        return list(dict.fromkeys(normalized))


class ImpactAnalysisResult(StrictModel):
    api_changes: list[str] = Field(default_factory=list)
    config_changes: list[str] = Field(default_factory=list)
    database_changes: list[str] = Field(default_factory=list)
    database_migration_required: bool = False
    cli_changes: list[str] = Field(default_factory=list)
    service_changes: list[str] = Field(default_factory=list)
    storage_changes: list[str] = Field(default_factory=list)
    affected_callers: list[Evidence] = Field(default_factory=list)
    regression_risks: list[str] = Field(default_factory=list)
    tests_to_run: list[str] = Field(default_factory=list)
    workstreams: list[WorkAssignment] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


class ProposedFileChange(StrictModel):
    path: str
    content: str | None


class ImplementationDraft(StrictModel):
    summary: str
    changes: list[ProposedFileChange] = Field(default_factory=list)
    tests_to_run: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    blocked_reason: str | None = None


class ImplementationReport(StrictModel):
    assignment: WorkAssignment
    summary: str
    changed_paths: list[str]
    base_hashes: dict[str, str | None]
    tests_to_run: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class FailureDiagnosis(StrictModel):
    stage: str
    root_cause: str
    first_error: str
    likely_locations: list[str] = Field(default_factory=list)
    retryable: bool = False
    suggested_action: str


class ValidationReport(StrictModel):
    ok: bool
    skipped: bool = False
    skip_reason: str | None = None
    commands: list[str] = Field(default_factory=list)
    command_results: list[dict[str, Any]] = Field(default_factory=list)
    workspace_mutations: list[str] = Field(default_factory=list)
    diagnosis: FailureDiagnosis | None = None


class SecurityFinding(StrictModel):
    severity: Severity
    category: str
    description: str
    evidence: str = ""
    blocking: bool = False


class SecurityReview(StrictModel):
    verdict: SecurityVerdict
    findings: list[SecurityFinding] = Field(default_factory=list)
    summary: str
    authorization_granted: Literal[False] = False


class SubagentTrace(StrictModel):
    agent_id: str
    role: SubagentRole
    status: Literal["completed", "failed", "destroyed"]
    tool_calls: int = 0
    error: str | None = None
