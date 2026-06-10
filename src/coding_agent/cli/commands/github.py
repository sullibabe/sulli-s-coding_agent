from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from ...github import GitHubProjectRunner
from ...github.runner import GitHubRunnerError

github_app = typer.Typer(
    name="github",
    help="Download, analyze, install, and run public GitHub projects.",
    no_args_is_help=True,
)
console = Console()


@github_app.command("prepare")
def prepare_command(
    url: Annotated[str, typer.Argument(help="Public GitHub repository URL.")],
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Agent workspace root."),
    ] = Path.cwd(),
    force: Annotated[
        bool,
        typer.Option("--force", help="Delete and re-clone an existing prepared project."),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip clone confirmation."),
    ] = False,
) -> None:
    """Clone a public GitHub repository and generate a Docker run plan."""
    try:
        plan = GitHubProjectRunner(workspace, console=console).prepare(url, force=force, confirm=not yes)
    except Exception as exc:
        _fail(exc)

    _print_plan(plan)


@github_app.command("install")
def install_command(
    project: Annotated[str, typer.Argument(help="Prepared project key, owner/repo, or GitHub URL.")],
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Agent workspace root."),
    ] = Path.cwd(),
    timeout_seconds: Annotated[
        float,
        typer.Option("--timeout", help="Dependency install timeout in seconds."),
    ] = 600.0,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip install confirmation."),
    ] = False,
) -> None:
    """Install detected dependencies inside Docker."""
    try:
        result = GitHubProjectRunner(workspace, console=console).install(
            project,
            timeout_seconds=timeout_seconds,
            confirm=not yes,
        )
    except Exception as exc:
        _fail(exc)

    console.print("[green]Dependencies installed.[/green]")
    console.print(f"Log: {result.log_path}")


@github_app.command("build")
def build_command(
    project: Annotated[str, typer.Argument(help="Prepared project key, owner/repo, or GitHub URL.")],
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Agent workspace root."),
    ] = Path.cwd(),
    timeout_seconds: Annotated[
        float,
        typer.Option("--timeout", help="Build timeout in seconds."),
    ] = 600.0,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip build confirmation."),
    ] = False,
) -> None:
    """Run detected build commands inside Docker."""
    try:
        result = GitHubProjectRunner(workspace, console=console).build(
            project,
            timeout_seconds=timeout_seconds,
            confirm=not yes,
        )
    except Exception as exc:
        _fail(exc)

    if not result.commands:
        console.print("[yellow]No build commands were detected.[/yellow]")
    else:
        console.print("[green]Build completed.[/green]")
    console.print(f"Log: {result.log_path}")


@github_app.command("run")
def run_command(
    url: Annotated[str, typer.Argument(help="Public GitHub repository URL.")],
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Agent workspace root."),
    ] = Path.cwd(),
    force: Annotated[
        bool,
        typer.Option("--force", help="Delete and re-clone an existing prepared project."),
    ] = False,
    install: Annotated[
        bool,
        typer.Option("--install/--no-install", help="Install dependencies before starting."),
    ] = True,
    build: Annotated[
        bool,
        typer.Option("--build/--no-build", help="Run detected build commands before starting."),
    ] = False,
    host_port: Annotated[
        int | None,
        typer.Option("--host-port", help="Host port to map to the detected container port."),
    ] = None,
    timeout_seconds: Annotated[
        float,
        typer.Option("--timeout", help="Install/build timeout in seconds."),
    ] = 600.0,
) -> None:
    """Clone, install, and start a public GitHub project in Docker."""
    try:
        result = GitHubProjectRunner(workspace, console=console).run(
            url,
            force=force,
            install=install,
            build=build,
            host_port=host_port,
            timeout_seconds=timeout_seconds,
        )
    except Exception as exc:
        _fail(exc)

    console.print("[green]Project started in Docker.[/green]")
    if result.local_url:
        console.print(f"Local URL: {result.local_url}")
    console.print(f"Container: {result.container_name}")
    console.print(f"Logs: docker logs -f {result.container_name}")
    console.print(f"Stop: docker stop {result.container_name}")
    console.print(f"Remove after stop: docker rm {result.container_name}")
    console.print(f"Run log: {result.log_path}")


def _print_plan(plan) -> None:
    console.print("[green]Project prepared.[/green]")
    console.print(f"Project: {plan.full_name}")
    console.print(f"Key: {plan.project_key}")
    console.print(f"Type: {plan.project_type}")
    console.print(f"Repo dir: {plan.repo_dir}")
    console.print(f"Plan: {plan.plan_path()}")
    console.print(f"Env file: {plan.env_local_path()}")
    console.print(f"Docker image: {plan.docker_image}")
    if plan.package_files:
        console.print(f"Package files: {', '.join(plan.package_files)}")
    if plan.install_commands:
        console.print("Install commands:")
        for command in plan.install_commands:
            console.print(f"- {command}")
    if plan.build_commands:
        console.print("Build commands:")
        for command in plan.build_commands:
            console.print(f"- {command}")
    if plan.start_command:
        console.print(f"Start command: {plan.start_command}")
        if plan.host_port and plan.container_port:
            console.print(f"Port: localhost:{plan.host_port} -> container:{plan.container_port}")
    if plan.required_env:
        console.print(f"Required env: {', '.join(plan.required_env)}")
    if plan.sensitive_env:
        console.print(f"Sensitive env left blank: {', '.join(plan.sensitive_env)}")
    if plan.env_values:
        console.print("Generated env:")
        for key, value in sorted(plan.env_values.items()):
            console.print(f"- {key}={value}")
    if plan.dependency_services:
        console.print("Dependency services:")
        for service in plan.dependency_services:
            console.print(f"- {service.type}: {service.image} as {service.container_name}")
        if plan.docker_network:
            console.print(f"Docker network: {plan.docker_network}")
    for warning in plan.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")


def _fail(exc: Exception) -> None:
    if isinstance(exc, GitHubRunnerError):
        console.print(f"[red]{exc}[/red]")
    else:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
    raise typer.Exit(1) from exc
