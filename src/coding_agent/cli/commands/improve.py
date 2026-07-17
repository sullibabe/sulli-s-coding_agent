from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from ...config.loader import ConfigError, load_config, resolve_workspace
from ...improvement.cycle import ImprovementCycle
from ...improvement.models import ProposalStatus
from ...improvement.release import ProposalConflictError, apply_improvement_proposal
from ...improvement.store import ImprovementStore
from ...utils.diff import PatchDeclinedError

console = Console()
improve_app = typer.Typer(
    name="improve",
    help="Analyze failures and manage approval-gated Agent improvement candidates.",
)


@improve_app.command("status")
def improvement_status_command(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path.cwd(),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    root, config, store = _context(workspace)
    failures = store.list_failures()
    proposals = store.list_proposals()
    eligible = [event for event in failures if event.eligible_for_improvement and not event.environment_failure]
    pending = [item for item in proposals if item.status == ProposalStatus.AWAITING_APPROVAL]
    payload = {
        "workspace": str(root),
        "enabled": config.improvement.enabled,
        "failure_events": len(failures),
        "eligible_failures": len(eligible),
        "environment_failures": sum(event.environment_failure for event in failures),
        "proposals": len(proposals),
        "awaiting_approval": [item.id for item in pending],
        "latest_cycle": (
            store.latest_cycle().model_dump(mode="json") if store.latest_cycle() is not None else None
        ),
    }
    if as_json:
        console.print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return
    table = Table(title="Self-improvement status")
    table.add_column("Metric")
    table.add_column("Value")
    for key, value in payload.items():
        table.add_row(key, json.dumps(value, ensure_ascii=False, default=str) if isinstance(value, (dict, list)) else str(value))
    console.print(table)


@improve_app.command("cycle")
def improvement_cycle_command(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path.cwd(),
    profile: Annotated[str, typer.Option("--profile", help="daily analyzes; weekly may propose.")] = "daily",
    analysis_only: Annotated[
        bool,
        typer.Option("--analysis-only", help="Never call an LLM or generate a candidate."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Ignore only the foreground-idle check; failure thresholds still apply."),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    if profile not in {"daily", "weekly"}:
        console.print("[red]--profile must be daily or weekly[/red]")
        raise typer.Exit(2)
    root = resolve_workspace(workspace)
    try:
        result = asyncio.run(
            ImprovementCycle(root).run(
                profile=profile,
                force=force,
                propose=False if analysis_only else None,
            )
        )
    except Exception as exc:
        console.print(f"[red]Improvement cycle failed:[/red] {exc}")
        raise typer.Exit(1) from exc
    payload = result.as_dict()
    if as_json:
        console.print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return
    record = result.record
    console.print(f"[bold]Cycle {record.id}[/bold]: {record.status}")
    console.print(f"Analyzed events: {record.analyzed_events}; clusters: {record.cluster_count}")
    if record.reason:
        console.print(record.reason)
    for proposal in result.proposals:
        console.print(
            f"Proposal [cyan]{proposal.id}[/cyan]: {proposal.status}; paths={', '.join(proposal.paths) or 'none'}"
        )


@improve_app.command("show")
def improvement_show_command(
    proposal_id: str,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path.cwd(),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    _, _, store = _context(workspace)
    try:
        proposal = store.load_proposal(proposal_id)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    if as_json:
        console.print(proposal.model_dump_json(indent=2))
        return
    console.print(f"[bold]{proposal.id}[/bold] {proposal.status}")
    console.print(f"Cluster: {proposal.cluster_key}")
    console.print(f"Paths: {', '.join(proposal.paths) or 'none'}")
    if proposal.rejection_reason:
        console.print(f"[red]Reason:[/red] {proposal.rejection_reason}")
    if proposal.unified_diff:
        console.print(proposal.unified_diff)


@improve_app.command("apply")
def improvement_apply_command(
    proposal_id: str,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path.cwd(),
) -> None:
    root, config, store = _context(workspace)
    try:
        proposal = apply_improvement_proposal(root, proposal_id, store=store, console=console)
    except (FileNotFoundError, ValueError, ProposalConflictError, PatchDeclinedError) as exc:
        console.print(f"[red]Proposal not applied:[/red] {exc}")
        raise typer.Exit(1) from exc
    console.print(
        f"[green]Applied proposal {proposal.id}[/green]; transaction={proposal.transaction_id}. "
        "Run the full E2E validation set before committing."
    )


@improve_app.command("reject")
def improvement_reject_command(
    proposal_id: str,
    reason: Annotated[str, typer.Option("--reason")] = "rejected by operator",
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path.cwd(),
) -> None:
    _, _, store = _context(workspace)
    proposal = store.load_proposal(proposal_id)
    if proposal.status == ProposalStatus.RELEASED:
        console.print("[red]A released proposal cannot be rejected.[/red]")
        raise typer.Exit(1)
    proposal.transition(ProposalStatus.REJECTED, reason=reason)
    store.save_proposal(proposal)
    console.print(f"Rejected proposal {proposal.id}.")


def _context(workspace: Path):
    root = resolve_workspace(workspace)
    try:
        config = load_config(root)
    except ConfigError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    return root, config, ImprovementStore(root, config.improvement.data_dir)

