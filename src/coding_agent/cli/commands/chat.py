from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.prompt import Prompt

from ...core import AgentEvent, ConversationalCodingAgent
from ...core.completion_loop import CompletionPolicy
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
    completion_loop: Annotated[
        bool,
        typer.Option("--completion-loop/--no-completion-loop", help="Enable bounded Ralph-style completion self-check."),
    ] = False,
    completion_target: Annotated[
        int,
        typer.Option("--completion-target", help="Target completion percent for Ralph self-check."),
    ] = 100,
    completion_iterations: Annotated[
        int,
        typer.Option("--completion-iterations", help="Maximum Ralph forced-continue iterations."),
    ] = 8,
) -> None:
    """Start an interactive conversational coding-agent session."""

    if mode not in {"readonly", "write"}:
        console.print("[red]--mode must be 'readonly' or 'write'.[/red]")
        raise typer.Exit(2)
    if completion_target < 1 or completion_target > 100:
        console.print("[red]--completion-target must be between 1 and 100.[/red]")
        raise typer.Exit(2)
    if completion_iterations < 0:
        console.print("[red]--completion-iterations must be greater than or equal to 0.[/red]")
        raise typer.Exit(2)

    asyncio.run(
        chat_loop(
            workspace=workspace,
            mode=mode,  # type: ignore[arg-type]
            max_steps=max_steps,
            show_logs=show_logs,
            completion_loop=completion_loop,
            completion_target=completion_target,
            completion_iterations=completion_iterations,
        )
    )


async def chat_loop(
    *,
    workspace: Path,
    mode: ToolMode,
    max_steps: int,
    show_logs: bool,
    completion_loop: bool,
    completion_target: int,
    completion_iterations: int,
) -> None:
    workspace_root = resolve_workspace(workspace)

    agent = ConversationalCodingAgent(
        workspace_root=workspace_root,
        mode=mode,
        max_steps=max_steps,
        console=console,
        log_sink=_log_event if show_logs else None,
        completion_policy=CompletionPolicy(
            enabled=completion_loop,
            target_completion=completion_target,
            max_iterations=completion_iterations,
        ),
    )

    console.print("[bold green]Conversational coding agent started.[/bold green]")
    console.print(f"Workspace: {workspace_root}")
    console.print(f"Mode: {agent.mode}")
    if completion_loop:
        console.print(f"Completion loop: enabled target={completion_target}% max_iterations={completion_iterations}")
    else:
        console.print("Completion loop: disabled")
    console.print("Commands: /exit, /clear, /history, /mode readonly, /mode write")

    while True:
        try:
            message = _normalize_input(Prompt.ask("\n[bold cyan]you[/bold cyan]"))
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Session ended.[/yellow]")
            await agent.close()
            return

        if not message:
            continue
        if message in {"/exit", "/quit", "exit", "quit"}:
            console.print("[yellow]Session ended.[/yellow]")
            await agent.close()
            return
        if message == "/clear":
            await agent.clear_persisted()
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
    if event.event in {
        "agent_start",
        "plan_generated",
        "tool_start",
        "tool_finish",
        "tool_result_stored",
        "completion_assessment",
        "agent_done",
    }:
        console.print(f"[dim]log step={event.step} event={event.event} detail={event.detail}[/dim]")
