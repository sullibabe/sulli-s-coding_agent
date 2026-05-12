from __future__ import annotations

import logging
import os
import re
import shlex
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.prompt import Confirm

from ..config.loader import ConfigError, DockerConfig, load_config
from ..sandbox.command_guard import CommandGuard, CommandGuardError, CommandRisk, RiskLevel
from ..sandbox.docker_runner import DockerRunner, DockerRunnerError
from ..sandbox.fs_guard import DEFAULT_DENY_PATTERNS, FilesystemGuardError
from .base import ToolResult, error_result, normalize_workspace, ok_result

logger = logging.getLogger(__name__)

ConfirmationPolicy = Literal["never", "medium", "high", "always"]

NETWORK_REQUIRED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(^|[\s;&|])pip\s+install\b"), "pip install usually downloads packages"),
    (re.compile(r"(?i)(^|[\s;&|])python\s+-m\s+pip\s+install\b"), "pip install usually downloads packages"),
    (re.compile(r"(?i)(^|[\s;&|])uv\s+(add|pip\s+install)\b"), "uv package commands usually download packages"),
    (re.compile(r"(?i)(^|[\s;&|])poetry\s+(add|install)\b"), "poetry package commands may download packages"),
    (re.compile(r"(?i)(^|[\s;&|])npm\s+(install|ci)\b"), "npm install usually downloads packages"),
    (re.compile(r"(?i)(^|[\s;&|])pnpm\s+(install|add)\b"), "pnpm package commands usually download packages"),
    (re.compile(r"(?i)(^|[\s;&|])yarn\s+(install|add)\b"), "yarn package commands usually download packages"),
    (re.compile(r"(?i)(^|[\s;&|])curl\b"), "curl accesses the network"),
    (re.compile(r"(?i)(^|[\s;&|])wget\b"), "wget accesses the network"),
    (re.compile(r"(?i)(https?|ftp)://"), "command contains a network URL"),
)

WORKSPACE_WRITE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(^|[\s;&|])rm($|[\s;&|])"), "may remove files from the workspace"),
    (re.compile(r"(?i)(^|[\s;&|])del($|[\s;&|])"), "may remove files from the workspace"),
    (re.compile(r"(?i)(^|[\s;&|])erase($|[\s;&|])"), "may remove files from the workspace"),
    (re.compile(r"(?i)(^|[\s;&|])rmdir($|[\s;&|])"), "may remove directories from the workspace"),
    (re.compile(r"(?i)\bRemove-Item\b"), "may remove files from the workspace"),
    (re.compile(r"(?i)(^|[\s;&|])mv($|[\s;&|])"), "may move files in the workspace"),
    (re.compile(r"(?i)(^|[\s;&|])move($|[\s;&|])"), "may move files in the workspace"),
    (re.compile(r"(?i)(^|[\s;&|])cp($|[\s;&|])"), "may copy files into the workspace"),
    (re.compile(r"(?i)(^|[\s;&|])copy($|[\s;&|])"), "may copy files into the workspace"),
    (re.compile(r"(?i)\b(Set-Content|Add-Content|Out-File)\b"), "writes file content"),
    (re.compile(r"(?i)(^|[^<])>{1,2}($|[^>])"), "uses shell redirection that can write files"),
    (re.compile(r"(?i)(^|[\s;&|])git\s+(apply|checkout|reset|clean)\b"), "can change the git working tree"),
    (re.compile(r"(?i)(^|[\s;&|])npm\s+(install|ci)\b"), "can create or modify node_modules or lockfiles"),
    (re.compile(r"(?i)(^|[\s;&|])pnpm\s+(install|add)\b"), "can create or modify dependency files"),
    (re.compile(r"(?i)(^|[\s;&|])yarn\s+(install|add)\b"), "can create or modify dependency files"),
    (re.compile(r"(?i)(^|[\s;&|])poetry\s+(add|install)\b"), "can create or modify dependency files"),
    (re.compile(r"(?i)(^|[\s;&|])uv\s+add\b"), "can create or modify dependency files"),
)


def run_command(
    command: str,
    *,
    workspace_root: str | Path | None = None,
    cwd: str | Path | None = None,
    timeout_seconds: float = 30.0,
    confirmation: ConfirmationPolicy = "high",
    deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
    max_output_chars: int = 20_000,
    console: Console | None = None,
    docker_image: str | None = None,
    auto_enable_docker: bool = True,
) -> ToolResult:
    workspace = normalize_workspace(workspace_root)
    guard = CommandGuard(workspace, deny_patterns=deny_patterns)

    try:
        risk = guard.validate(command, cwd=cwd)
        if risk.forbidden:
            return error_result("run_command", "command_forbidden", _risk_message(risk))

        resolved_cwd = guard.resolve_cwd(cwd)
    except CommandGuardError as exc:
        return error_result("run_command", "access_denied", str(exc))
    except FilesystemGuardError as exc:
        return error_result("run_command", "access_denied", str(exc))
    except OSError as exc:
        return error_result("run_command", "io_error", str(exc))

    docker_config = _load_docker_config(workspace)
    docker_enabled_for_run = docker_config.enabled
    network_request = _network_request(command)
    workspace_write_request = _workspace_write_request(command)
    effective_network = docker_config.network
    workspace_write_enabled_for_run = False
    if not docker_enabled_for_run:
        if not auto_enable_docker:
            return error_result("run_command", "docker_disabled", "docker execution is disabled in config.toml")

        active_console = console or Console()
        active_console.print("[yellow]Docker execution is disabled in .agent/config.toml.[/yellow]")
        _print_execution_summary(
            active_console,
            command=command,
            workspace=workspace,
            cwd=resolved_cwd,
            risk=risk,
            image=docker_image or os.getenv("CODING_AGENT_DOCKER_IMAGE") or docker_config.image,
            network=effective_network,
            network_request=network_request,
            workspace_write_request=workspace_write_request,
            workspace_write_enabled=False,
        )

        if not Confirm.ask("Enable Docker for this command only?", default=False):
            return error_result("run_command", "docker_enable_declined", "Docker enable request declined by user")
        docker_enabled_for_run = True

    network_enabled_for_run = effective_network != "none"
    if docker_enabled_for_run and network_request["required"] and effective_network == "none":
        if not docker_config.network_policy.allow_temporary_network:
            return error_result(
                "run_command",
                "network_disabled",
                "command appears to require network access, but temporary network access is disabled",
            )

        active_console = console or Console()
        active_console.print("[yellow]This command appears to require network access.[/yellow]")
        _print_execution_summary(
            active_console,
            command=command,
            workspace=workspace,
            cwd=resolved_cwd,
            risk=risk,
            image=docker_image or os.getenv("CODING_AGENT_DOCKER_IMAGE") or docker_config.image,
            network=docker_config.network_policy.temporary_network,
            network_request=network_request,
            workspace_write_request=workspace_write_request,
            workspace_write_enabled=False,
        )

        if not Confirm.ask("Allow network access for this command only?", default=False):
            return error_result("run_command", "network_enable_declined", "network access declined by user")

        effective_network = docker_config.network_policy.temporary_network
        network_enabled_for_run = True

    if docker_enabled_for_run and workspace_write_request["required"]:
        active_console = console or Console()
        active_console.print("[yellow]This command may modify workspace files.[/yellow]")
        _print_execution_summary(
            active_console,
            command=command,
            workspace=workspace,
            cwd=resolved_cwd,
            risk=risk,
            image=docker_image or os.getenv("CODING_AGENT_DOCKER_IMAGE") or docker_config.image,
            network=effective_network,
            network_request=network_request,
            workspace_write_request=workspace_write_request,
            workspace_write_enabled=True,
        )

        if not Confirm.ask("Allow read-write workspace mount for this command only?", default=False):
            return error_result("run_command", "workspace_write_declined", "workspace write access declined by user")
        workspace_write_enabled_for_run = True

    if _requires_confirmation(risk.risk_level, confirmation):
        active_console = console or Console()
        _print_execution_summary(
            active_console,
            command=command,
            workspace=workspace,
            cwd=resolved_cwd,
            risk=risk,
            image=docker_image or os.getenv("CODING_AGENT_DOCKER_IMAGE") or docker_config.image,
            network=effective_network,
            network_request=network_request,
            workspace_write_request=workspace_write_request,
            workspace_write_enabled=workspace_write_enabled_for_run,
        )

        if not Confirm.ask("Run this command in Docker?", default=False):
            return error_result("run_command", "user_declined", "command execution declined by user")

    image = docker_image or os.getenv("CODING_AGENT_DOCKER_IMAGE") or docker_config.image
    container_command = _container_shell_command(command, workspace, resolved_cwd)

    try:
        runner = DockerRunner(
            workspace,
            network=effective_network,
            max_output_chars=max_output_chars,
        )
        docker_command = runner.build_command(
            image=image,
            command=container_command,
            read_only=not workspace_write_enabled_for_run,
        )
        logger.info("run_command docker_command=%s", docker_command)

        completed = runner.run(
            image=image,
            command=container_command,
            timeout_seconds=timeout_seconds,
            read_only=not workspace_write_enabled_for_run,
        )
    except DockerRunnerError as exc:
        return error_result("run_command", "docker_runner_error", str(exc))
    except OSError as exc:
        return error_result("run_command", "execution_error", str(exc))

    return ok_result(
        "run_command",
        {
            "command": command,
            "docker_image": image,
            "docker_network": effective_network,
            "docker_network_by_config": docker_config.network,
            "docker_enabled_by_config": docker_config.enabled,
            "docker_enabled_for_run": docker_enabled_for_run,
            "network_required": network_request["required"],
            "network_reasons": network_request["reasons"],
            "network_enabled_for_run": network_enabled_for_run,
            "workspace_write_required": workspace_write_request["required"],
            "workspace_write_reasons": workspace_write_request["reasons"],
            "workspace_write_enabled_for_run": workspace_write_enabled_for_run,
            "workspace_mount_mode": "rw" if workspace_write_enabled_for_run else "ro",
            "docker_command": completed.command,
            "cwd": str(resolved_cwd),
            "container_cwd": _container_cwd(workspace, resolved_cwd),
            "risk": _risk_data(risk),
            "timed_out": completed.timed_out,
            "timeout_seconds": timeout_seconds,
            "duration_seconds": completed.duration_seconds,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        },
    )


def _container_shell_command(command: str, workspace: Path, cwd: Path) -> str:
    container_cwd = _container_cwd(workspace, cwd)
    return f"cd {shlex.quote(container_cwd)} && {command}"


def _container_cwd(workspace: Path, cwd: Path) -> str:
    relative = cwd.resolve().relative_to(workspace.resolve())
    if str(relative) == ".":
        return "/app"
    return "/app/" + relative.as_posix()


def _load_docker_config(workspace: Path) -> DockerConfig:
    try:
        return load_config(workspace).docker
    except ConfigError:
        return DockerConfig(
            enabled=False,
            image=os.getenv("CODING_AGENT_DOCKER_IMAGE", "python:3.11"),
            network="none",
        )


def docker_execution_enabled(workspace_root: str | Path | None = None) -> bool:
    workspace = normalize_workspace(workspace_root)
    return _load_docker_config(workspace).enabled


def _network_request(command: str) -> dict[str, object]:
    reasons = list(dict.fromkeys(reason for pattern, reason in NETWORK_REQUIRED_PATTERNS if pattern.search(command)))
    return {"required": bool(reasons), "reasons": reasons}


def _workspace_write_request(command: str) -> dict[str, object]:
    reasons = list(dict.fromkeys(reason for pattern, reason in WORKSPACE_WRITE_PATTERNS if pattern.search(command)))
    return {"required": bool(reasons), "reasons": reasons}


def _print_execution_summary(
    console: Console,
    *,
    command: str,
    workspace: Path,
    cwd: Path,
    risk: CommandRisk,
    image: str,
    network: str,
    network_request: dict[str, object],
    workspace_write_request: dict[str, object],
    workspace_write_enabled: bool,
) -> None:
    console.print(f"[bold]Command:[/bold] {command}")
    console.print(f"[bold]Risk:[/bold] {risk.risk_level}")
    console.print(f"[bold]Risk reasons:[/bold] {_join_or_none(risk.reasons)}")
    console.print(f"[bold]Workspace:[/bold] {workspace}")
    console.print(f"[bold]CWD:[/bold] {cwd}")
    console.print(f"[bold]Docker image:[/bold] {image}")
    console.print(f"[bold]Docker network:[/bold] {network}")
    console.print(f"[bold]Will access network:[/bold] {_network_summary(network, network_request)}")
    console.print(f"[bold]Will access files:[/bold] workspace only, mounted at /app")
    console.print(f"[bold]Workspace mount:[/bold] /app -> {workspace} ({'read-write' if workspace_write_enabled else 'read-only'})")
    console.print(f"[bold]Will modify workspace:[/bold] {_workspace_write_summary(workspace_write_enabled, workspace_write_request)}")
    console.print(f"[bold]Workspace write reasons:[/bold] {_join_or_none(workspace_write_request['reasons'])}")
    console.print(f"[bold]Sensitive paths denied:[/bold] .env, .ssh, *.pem, *.key, id_rsa, id_ed25519")
    console.print("[bold]Container limits:[/bold] non-root user, no-new-privileges, cap-drop ALL")
    console.print("[bold]Host impact limit:[/bold] no host shell execution; project file writes require read-write mount")


def _network_summary(network: str, network_request: dict[str, object]) -> str:
    if network == "none":
        return "disabled"
    reasons = _join_or_none(network_request["reasons"])
    return f"enabled for this command ({reasons})"


def _workspace_write_summary(workspace_write_enabled: bool, workspace_write_request: dict[str, object]) -> str:
    if not workspace_write_enabled:
        if workspace_write_request["required"]:
            return "blocked unless user grants read-write mount"
        return "blocked by read-only workspace mount"
    return f"allowed for this command ({_join_or_none(workspace_write_request['reasons'])})"


def _join_or_none(values: object) -> str:
    if isinstance(values, tuple):
        values = list(values)
    if isinstance(values, list) and values:
        return ", ".join(str(value) for value in values)
    return "none"


def _requires_confirmation(risk: RiskLevel, policy: ConfirmationPolicy) -> bool:
    if policy == "never":
        return False
    if policy == "always":
        return True
    if policy == "high":
        return risk == "high"
    if policy == "medium":
        return risk in ("medium", "high")
    return True


def _risk_data(risk: CommandRisk) -> dict[str, object]:
    return {
        "level": risk.risk_level,
        "reasons": list(risk.reasons),
        "forbidden": risk.forbidden,
    }


def _risk_message(risk: CommandRisk) -> str:
    if risk.reasons:
        return "; ".join(risk.reasons)
    return f"command risk is {risk.risk_level}"
