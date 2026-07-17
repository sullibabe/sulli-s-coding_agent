from __future__ import annotations

from pathlib import Path

from rich.console import Console

from ..sandbox.rollback import RollbackManager
from ..utils.diff import apply_patch_set, create_patch_set
from .models import ImprovementProposal, ProposalStatus
from .store import ImprovementStore


class ProposalConflictError(RuntimeError):
    pass


def apply_improvement_proposal(
    workspace_root: str | Path,
    proposal_id: str,
    *,
    store: ImprovementStore | None = None,
    console: Console | None = None,
) -> ImprovementProposal:
    """Revalidate hashes, show diff, and require explicit user confirmation."""

    root = Path(workspace_root).expanduser().resolve()
    active_store = store or ImprovementStore(root)
    proposal = active_store.load_proposal(proposal_id)
    if proposal.status != ProposalStatus.AWAITING_APPROVAL:
        raise ValueError(
            f"proposal {proposal.id} is {proposal.status}; only AWAITING_APPROVAL can be applied"
        )

    expected_hashes = {**proposal.dependency_hashes, **proposal.base_hashes}
    snapshots = RollbackManager(root).capture(expected_hashes)
    current_hashes = {snapshot.path: snapshot.content_hash for snapshot in snapshots.files}
    stale = [path for path, expected in expected_hashes.items() if current_hashes.get(path) != expected]
    if stale:
        raise ProposalConflictError(
            "workspace changed after candidate validation; regenerate the proposal. "
            f"Stale paths: {', '.join(sorted(stale))}"
        )

    patch_set = create_patch_set(proposal.changes, workspace_root=root)
    regenerated_hashes = {snapshot.path: snapshot.content_hash for snapshot in patch_set.before.files}
    if regenerated_hashes != proposal.base_hashes:
        raise ProposalConflictError("candidate base snapshot no longer matches the persisted proposal")

    transaction = apply_patch_set(
        patch_set,
        require_confirmation=True,
        show_diff=True,
        console=console,
    )
    proposal.transaction_id = transaction.id
    proposal.transition(ProposalStatus.RELEASED)
    active_store.save_proposal(proposal)

    failures = {event.id: event for event in active_store.list_failures()}
    for failure_id in proposal.source_failure_ids:
        event = failures.get(failure_id)
        if event is None:
            continue
        event.resolved_by_proposal = proposal.id
        active_store.update_failure(event)
    return proposal

