from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.prompt import Prompt

from ...core import AgentEvent, ConversationalCodingAgent
from ...core.executor import ToolMode
from ...config.loader import resolve_workspace

console = Console()


def chat_command(
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Workspace root. Defaults to the current directory."),
    ] = Path.cwd(),
    mode: Annotated[
        str,
        typer.Option("--mode", help="Permission mode: readonly or write."),
    ] = "write",
    max_steps: Annotated[
        int,
        typer.Option("--max-steps", help="Maximum agent loop steps per user message."),
    ] = 12,
    show_logs: Annotated[
        bool,
        typer.Option("--show-logs/--no-show-logs", help="Print compact agent progress logs."),
    ] = True,
) -> None:
    """Start an interactive conversational coding-agent session."""

    if mode not in {"readonly", "write"}:
        console.print("[red]--mode must be 'readonly' or 'write'.[/red]")
        raise typer.Exit(2)

    asyncio.run(
        chat_loop(
            workspace=workspace,
            mode=mode,  # type: ignore[arg-type]
            max_steps=max_steps,
            show_logs=show_logs,
        )
    )


async def chat_loop(
    *,
    workspace: Path,
    mode: ToolMode,
    max_steps: int,
    show_logs: bool,
) -> None:
    workspace_root = resolve_workspace(workspace)

    agent = ConversationalCodingAgent(
        workspace_root=workspace_root,
        mode=mode,
        max_steps=max_steps,
        console=console,
        log_sink=_log_event if show_logs else None,
    )

    console.print("[bold green]Conversational coding agent started.[/bold green]")
    console.print(f"Workspace: {workspace_root}")
    console.print(f"Mode: {agent.mode}")
    console.print("Commands: /exit, /clear, /history, /mode readonly, /mode write")

    while True:
        try:
            message = _normalize_input(Prompt.ask("\n[bold cyan]you[/bold cyan]"))
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Session ended.[/yellow]")
            return

        if not message:
            continue
        if message in {"/exit", "/quit", "exit", "quit"}:
            console.print("[yellow]Session ended.[/yellow]")
            return
        if message == "/clear":
            agent.clear()
            console.print("[green]Conversation history cleared.[/green]")
            continue
        if message == "/history":
            _print_history(agent)
            continue
        if message.startswith("/mode "):
            _set_mode(agent, message)
            continue

        result = await agent.ask(message)
        console.print("\n[bold magenta]agent[/bold magenta]")
        console.print(result.answer or "[yellow]No answer returned.[/yellow]")


def _set_mode(agent: ConversationalCodingAgent, command: str) -> None:
    raw_mode = command.removeprefix("/mode ").strip()
    if raw_mode not in {"readonly", "write"}:
        console.print("[red]Usage: /mode readonly OR /mode write[/red]")
        return
    agent.set_mode(raw_mode)  # type: ignore[arg-type]
    console.print(f"[green]Mode changed to {agent.mode}.[/green]")


def _normalize_input(value: str) -> str:
    return value.lstrip("\ufeff").strip()


def _print_history(agent: ConversationalCodingAgent) -> None:
    history = agent.history()
    if not history:
        console.print("[yellow]No conversation history.[/yellow]")
        return

    for index, turn in enumerate(history, start=1):
        role = turn["role"]
        content = turn["content"]
        console.print(f"[bold]{index}. {role}[/bold]: {content}")


def _log_event(event: AgentEvent) -> None:
    if event.event in {"agent_start", "plan_generated", "tool_start", "tool_finish", "agent_done"}:
        console.print(f"[dim]log step={event.step} event={event.event} detail={event.detail}[/dim]")
