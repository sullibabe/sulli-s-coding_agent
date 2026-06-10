from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from ...config.loader import resolve_workspace
from ...skills import CodeIndexBuildSkill, DatabaseDiagnosticsSkill, SkillContext, SkillResult

console = Console()
skills_app = typer.Typer(name="skills", help="Run reusable coding-agent skills.")


@skills_app.command("db-diagnose")
def database_diagnostics_command(
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Workspace root. Defaults to the current directory."),
    ] = Path.cwd(),
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print raw JSON instead of a rich table."),
    ] = False,
) -> None:
    """Run the read-only database troubleshooting skill."""

    result = asyncio.run(DatabaseDiagnosticsSkill().run(_context(workspace)))
    _print_result(result, as_json=as_json)
    if not result.ok:
        raise typer.Exit(1)


@skills_app.command("index-build")
def code_index_build_command(
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Workspace root. Defaults to the current directory."),
    ] = Path.cwd(),
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Scan workspace without creating index tables or embeddings."),
    ] = False,
    local_embedder: Annotated[
        bool,
        typer.Option(
            "--local-embedder",
            help="Use deterministic local embeddings for smoke tests instead of DashScope embeddings.",
        ),
    ] = False,
    verify_query: Annotated[
        str,
        typer.Option("--verify-query", help="Query used for the retrieval smoke test after indexing."),
    ] = "Where is the file search tool implemented?",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print raw JSON instead of a rich table."),
    ] = False,
) -> None:
    """Build the code index and run a small retrieval smoke test."""

    skill = CodeIndexBuildSkill(use_local_embedder=local_embedder, verify_query=verify_query)
    result = asyncio.run(skill.run(_context(workspace, dry_run=dry_run)))
    _print_result(result, as_json=as_json)
    if not result.ok:
        raise typer.Exit(1)


def _context(workspace: Path, *, dry_run: bool = False) -> SkillContext:
    # Resolve once at the CLI boundary so every skill sees the same workspace.
    return SkillContext.from_workspace(resolve_workspace(workspace), dry_run=dry_run)


def _print_result(result: SkillResult, *, as_json: bool) -> None:
    if as_json:
        console.print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2, default=str))
        return

    table = Table(title=f"Skill: {result.skill}", show_header=True, header_style="bold")
    table.add_column("Check")
    table.add_column("Level")
    table.add_column("Message")
    for check in result.checks:
        table.add_row(check.name, check.level, check.message)
    console.print(table)

    if result.data:
        console.print("[bold]Data[/bold]")
        console.print(json.dumps(result.data, ensure_ascii=False, indent=2, default=str))

    if result.recommendations:
        console.print("[bold]Recommendations[/bold]")
        for item in result.recommendations:
            console.print(f"- {item}")
