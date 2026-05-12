from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console

from ...config.loader import (
    AgentConfig,
    ConfigError,
    agent_dir_for,
    config_path_for,
    load_config,
    resolve_workspace,
    write_config,
)
from ...storage.db import (
    check_connection,
    create_engine,
    create_schema,
    create_session_factory,
    register_workspace,
)

console = Console()


def init_command(
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Workspace root. Defaults to the current directory."),
    ] = Path.cwd(),
    database_url: Annotated[
        str | None,
        typer.Option(
            "--database-url",
            help="SQLAlchemy asyncpg URL. Can also be set with AGENT_DATABASE_URL.",
            envvar="AGENT_DATABASE_URL",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite an existing .agent/config.toml."),
    ] = False,
) -> None:
    """Initialize .agent, config.toml, and database metadata."""
    asyncio.run(init_workspace(workspace, database_url=database_url, force=force))


async def init_workspace(workspace: Path, *, database_url: str | None, force: bool) -> None:
    workspace_root = resolve_workspace(workspace)

    try:
        config_path = config_path_for(workspace_root)
        if config_path.exists() and not force:
            config = load_config(workspace_root)
            if database_url:
                console.print("[yellow]Existing config found; --database-url was ignored. Use --force to rewrite it.[/yellow]")
        else:
            config = AgentConfig.default(workspace_root=workspace_root, database_url=database_url)
            config_path = write_config(config, workspace_root, overwrite=force)
    except ValidationError as exc:
        console.print("[red]Invalid configuration.[/red]")
        console.print(str(exc))
        raise typer.Exit(1) from exc
    except ConfigError as exc:
        console.print(f"[red]{exc}[/red]")
        if config_path_for(workspace_root).exists() and not force:
            console.print("Use --force to overwrite it.")
        raise typer.Exit(1) from exc

    engine = create_engine(config.database)
    session_factory = create_session_factory(engine)
    try:
        await check_connection(engine)
        await create_schema(engine)
        async with session_factory() as session:
            record = await register_workspace(session, workspace_root)
    except Exception as exc:
        console.print("[red]Database initialization failed.[/red]")
        console.print(str(exc))
        raise typer.Exit(1) from exc
    finally:
        await engine.dispose()

    console.print("[green]Agent workspace initialized.[/green]")
    console.print(f"Workspace: {workspace_root}")
    console.print(f"Agent dir:  {agent_dir_for(workspace_root)}")
    console.print(f"Config:     {config_path}")
    console.print(f"DB record:  agent_workspaces.id={record.id}")
