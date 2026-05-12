from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from ...config.loader import ConfigError, agent_dir_for, config_path_for, load_config, resolve_workspace
from ...storage.db import check_connection, create_engine, create_session_factory, get_workspace

console = Console()


def status_command(
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Workspace root. Defaults to the current directory."),
    ] = Path.cwd(),
) -> None:
    """Check database connectivity and print workspace information."""
    asyncio.run(show_status(workspace))


async def show_status(workspace: Path) -> None:
    workspace_root = resolve_workspace(workspace)
    try:
        config = load_config(workspace_root)
    except ConfigError as exc:
        console.print(f"[red]{exc}[/red]")
        console.print("Run `agent init` first.")
        raise typer.Exit(1) from exc

    engine = create_engine(config.database)
    session_factory = create_session_factory(engine)
    db_status = "ok"
    metadata_status = "ok"
    workspace_record = None

    try:
        await check_connection(engine)
    except Exception as exc:
        db_status = f"failed: {exc}"
    else:
        try:
            async with session_factory() as session:
                workspace_record = await get_workspace(session, workspace_root)
        except Exception as exc:
            metadata_status = f"unavailable: {exc}"
    finally:
        await engine.dispose()

    table = Table(title="Agent Status", show_header=True, header_style="bold")
    table.add_column("Key")
    table.add_column("Value")
    table.add_row("workspace", str(workspace_root))
    table.add_row("agent_dir", str(agent_dir_for(workspace_root)))
    table.add_row("config", str(config_path_for(workspace_root)))
    table.add_row("database_connection", db_status)
    table.add_row("metadata", metadata_status)
    table.add_row("workspace_registered", "yes" if workspace_record else "no")
    if workspace_record:
        table.add_row("workspace_record_id", str(workspace_record.id))
        table.add_row("workspace_created_at", str(workspace_record.created_at))

    console.print(table)

    if db_status != "ok":
        raise typer.Exit(1)
