from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..config.loader import AgentConfig, load_config
from .analyzer import FailureAnalyzer
from .locking import FileCycleLock, has_recent_user_activity
from .models import CycleRecord, ImprovementProposal
from .proposer import ImprovementProposer
from .store import ImprovementStore


@dataclass(frozen=True, slots=True)
class ImprovementCycleResult:
    record: CycleRecord
    proposals: tuple[ImprovementProposal, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "cycle": self.record.model_dump(mode="json"),
            "proposals": [proposal.model_dump(mode="json") for proposal in self.proposals],
        }


class ImprovementCycle:
    """Run one bounded offline analysis/proposal cycle.

    Daily cycles aggregate evidence only. Weekly cycles may generate candidates,
    but every successful candidate stops at AWAITING_APPROVAL.
    """

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        config: AgentConfig | None = None,
        store: ImprovementStore | None = None,
        proposer: ImprovementProposer | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.config = config or load_config(self.workspace_root)
        settings = self.config.improvement
        self.store = store or ImprovementStore(self.workspace_root, settings.data_dir)
        self.proposer = proposer

    async def run(
        self,
        *,
        profile: str = "daily",
        force: bool = False,
        propose: bool | None = None,
    ) -> ImprovementCycleResult:
        if profile not in {"daily", "weekly"}:
            raise ValueError("profile must be 'daily' or 'weekly'")
        should_propose = profile == "weekly" if propose is None else propose
        record = CycleRecord(profile=profile)
        self.store.save_cycle(record)
        proposals: list[ImprovementProposal] = []

        try:
            with FileCycleLock(self.store):
                skip_reason = self._skip_reason(force=force)
                if skip_reason:
                    record.status = "skipped"
                    record.reason = skip_reason
                    return self._finish(record, proposals)

                events = self.store.list_failures()
                settings = self.config.improvement
                eligible = [
                    event
                    for event in events
                    if event.eligible_for_improvement
                    and not event.environment_failure
                    and event.resolved_by_proposal is None
                ]
                record.analyzed_events = min(len(eligible), settings.max_events_per_cycle)
                if len(eligible) < settings.min_valid_failures:
                    record.status = "skipped"
                    record.reason = (
                        f"need {settings.min_valid_failures} eligible failures; found {len(eligible)}"
                    )
                    return self._finish(record, proposals)

                analyzer = FailureAnalyzer(
                    min_repeated_failures=settings.min_repeated_failures,
                    max_events=settings.max_events_per_cycle,
                )
                clusters = analyzer.cluster(eligible)
                record.cluster_count = len(clusters)
                if not clusters:
                    record.status = "skipped"
                    record.reason = "no repeated product-failure cluster reached the configured threshold"
                    return self._finish(record, proposals)
                if not should_propose:
                    record.status = "completed"
                    record.reason = "analysis completed; daily profile does not generate a candidate"
                    return self._finish(record, proposals)

                proposer = self.proposer or ImprovementProposer(
                    self.workspace_root,
                    config=self.config,
                    store=self.store,
                )
                for cluster in clusters[: settings.max_proposals_per_cycle]:
                    proposal = await proposer.propose(cluster, profile=profile)
                    proposals.append(proposal)
                    record.proposal_ids.append(proposal.id)
                record.status = "completed"
                return self._finish(record, proposals)
        except Exception as exc:
            record.status = "failed"
            record.reason = str(exc)
            self._finish(record, proposals)
            raise

    def _skip_reason(self, *, force: bool) -> str | None:
        settings = self.config.improvement
        if not settings.enabled:
            return "self-improvement is disabled in config.toml"
        if not force and has_recent_user_activity(self.store, idle_seconds=settings.idle_seconds):
            return f"foreground Agent activity detected within {settings.idle_seconds:g} seconds"
        return None

    def _finish(
        self,
        record: CycleRecord,
        proposals: list[ImprovementProposal],
    ) -> ImprovementCycleResult:
        record.finished_at = datetime.now(UTC)
        self.store.save_cycle(record)
        return ImprovementCycleResult(record=record, proposals=tuple(proposals))

