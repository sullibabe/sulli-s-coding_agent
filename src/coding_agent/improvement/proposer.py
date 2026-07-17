from __future__ import annotations

from pathlib import Path, PurePosixPath

from ..config.loader import AgentConfig
from ..core.subagents.orchestrator import CandidatePatch, SubagentOrchestrator
from ..models.qwen import QwenClient
from .analyzer import FailureCluster
from .models import ImprovementProposal, ProposalStatus
from .store import ImprovementStore
from .verifier import CandidateVerifier

PROTECTED_PATHS = {
    "src/coding_agent/benchmarks/privacy.py",
    "src/coding_agent/sandbox/command_guard.py",
    "src/coding_agent/sandbox/fs_guard.py",
    "src/coding_agent/sandbox/rollback.py",
    "src/coding_agent/utils/diff.py",
}
PROTECTED_PREFIXES = ("tests/", "benchmarks/", ".agent/", ".github/")


class ImprovementProposer:
    """Generate and verify one candidate without releasing it."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        config: AgentConfig,
        store: ImprovementStore,
        qwen: QwenClient | None = None,
        verifier: CandidateVerifier | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.config = config
        self.store = store
        self.qwen = qwen or QwenClient()
        self.verifier = verifier or CandidateVerifier(
            self.workspace_root,
            store=store,
            timeout_seconds=config.improvement.validation_timeout_seconds,
            max_output_chars=config.subagents.max_output_chars,
        )

    async def propose(self, cluster: FailureCluster, *, profile: str) -> ImprovementProposal:
        proposal = ImprovementProposal(
            profile=profile,
            objective=cluster.objective(),
            cluster_key=cluster.key,
            source_failure_ids=[event.id for event in cluster.events],
        )
        self.store.save_proposal(proposal)
        try:
            candidate = await self._orchestrator().run_change(
                proposal.objective,
                validation_commands=["python -B -m compileall -q src tests"],
            )
            self._populate_candidate(proposal, candidate)
            proposal.transition(ProposalStatus.CANDIDATE_GENERATED)
            self.store.save_proposal(proposal)

            protected = [path for path in proposal.paths if _is_protected(path)]
            if protected:
                proposal.transition(
                    ProposalStatus.REJECTED,
                    reason=f"candidate touched protected evaluator/safety paths: {', '.join(protected)}",
                )
                self.store.save_proposal(proposal)
                return proposal
            if not candidate.ready_to_apply:
                proposal.transition(ProposalStatus.REJECTED, reason="subagent validation or security review rejected candidate")
                self.store.save_proposal(proposal)
                return proposal

            proposal.transition(ProposalStatus.VALIDATING)
            self.store.save_proposal(proposal)
            proposal.verification = self.verifier.verify(proposal.changes)
            if proposal.verification.ok:
                proposal.transition(ProposalStatus.AWAITING_APPROVAL)
            else:
                proposal.transition(ProposalStatus.REJECTED, reason=proposal.verification.reason)
        except Exception as exc:
            proposal.transition(ProposalStatus.REJECTED, reason=f"proposal generation failed: {exc}")
        self.store.save_proposal(proposal)
        return proposal

    def _orchestrator(self) -> SubagentOrchestrator:
        settings = self.config.subagents
        return SubagentOrchestrator(
            qwen=self.qwen,
            workspace_root=self.workspace_root,
            max_parallel=1,
            max_steps=settings.max_steps,
            max_rework_rounds=settings.max_rework_rounds,
            validation_timeout_seconds=settings.validation_timeout_seconds,
            max_output_chars=settings.max_output_chars,
        )

    @staticmethod
    def _populate_candidate(proposal: ImprovementProposal, candidate: CandidatePatch) -> None:
        details = candidate.as_dict()
        proposal.paths = candidate.patch_set.paths()
        proposal.changes = {snapshot.path: snapshot.content for snapshot in candidate.patch_set.after.files}
        proposal.base_hashes = details["base_hashes"]
        proposal.dependency_hashes = details["dependency_hashes"]
        proposal.unified_diff = candidate.patch_set.unified_diff()
        proposal.subagent_report = details


def _is_protected(path: str) -> bool:
    normalized = PurePosixPath(path.replace("\\", "/")).as_posix().lstrip("./")
    return normalized in PROTECTED_PATHS or normalized.startswith(PROTECTED_PREFIXES)

