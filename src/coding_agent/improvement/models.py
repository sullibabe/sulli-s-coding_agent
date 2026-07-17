from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class ProposalStatus(StrEnum):
    ANALYZING = "ANALYZING"
    CANDIDATE_GENERATED = "CANDIDATE_GENERATED"
    VALIDATING = "VALIDATING"
    REJECTED = "REJECTED"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    RELEASED = "RELEASED"


class FailureEvent(BaseModel):
    """A compact, evaluator-owned description of one failed Agent execution.

    Raw prompts, private oracle contents, and full tool logs are deliberately not
    stored here. The improvement loop receives reason codes and bounded evidence,
    which prevents it from learning the benchmark answer verbatim.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source: Literal["e2e", "runtime"]
    run_id: str
    task_id: str | None = None
    category: str = "unknown"
    difficulty: str = "unknown"
    primary_reason: str
    reason_codes: list[str] = Field(default_factory=list)
    suspected_component: str = "runtime"
    failed_metrics: list[str] = Field(default_factory=list)
    tool_names: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    eligible_for_improvement: bool = True
    environment_failure: bool = False
    resolved_by_proposal: str | None = None


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool
    compile_ok: bool = False
    unit_tests_ok: bool = False
    deterministic_benchmark_ok: bool = False
    baseline_accuracy: float = 0.0
    candidate_accuracy: float = 0.0
    commands: list[dict[str, Any]] = Field(default_factory=list)
    reason: str | None = None


class ImprovementProposal(BaseModel):
    """A persisted candidate. Only an explicit CLI apply can release it."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: ProposalStatus = ProposalStatus.ANALYZING
    profile: str
    objective: str
    cluster_key: str
    source_failure_ids: list[str] = Field(default_factory=list)
    paths: list[str] = Field(default_factory=list)
    changes: dict[str, str | None] = Field(default_factory=dict)
    base_hashes: dict[str, str | None] = Field(default_factory=dict)
    dependency_hashes: dict[str, str | None] = Field(default_factory=dict)
    unified_diff: str = ""
    subagent_report: dict[str, Any] = Field(default_factory=dict)
    verification: VerificationResult | None = None
    rejection_reason: str | None = None
    transaction_id: str | None = None

    def transition(self, status: ProposalStatus, *, reason: str | None = None) -> None:
        self.status = status
        self.updated_at = datetime.now(UTC)
        self.rejection_reason = reason


class CycleRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()))
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    profile: str
    status: Literal["running", "skipped", "completed", "failed"] = "running"
    analyzed_events: int = 0
    cluster_count: int = 0
    proposal_ids: list[str] = Field(default_factory=list)
    reason: str | None = None

