from __future__ import annotations

import os
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from rich.console import Console

from ..config.loader import ConfigError, MCPServerConfig, load_config
from .tool_router import ToolProfile


@dataclass(slots=True)
class MCPServerState:
    name: str
    requested: bool
    started: bool
    skipped: bool
    reason: str
    command: list[str] = field(default_factory=list)
    pid: int | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "requested": self.requested,
            "started": self.started,
            "skipped": self.skipped,
            "reason": self.reason,
            "command": self.command,
            "pid": self.pid,
        }


@dataclass(slots=True)
class MCPSession:
    requested_servers: tuple[str, ...]
    states: list[MCPServerState] = field(default_factory=list)
    processes: dict[str, subprocess.Popen[str]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "requested_servers": list(self.requested_servers),
            "states": [state.as_dict() for state in self.states],
        }


class MCPOnDemandManager:
    """Start only the MCP servers requested by the selected tool profile.

    This class manages process lifecycle only. It intentionally does not inject
    every MCP tool into the LLM context. The ToolRouter decides which named MCP
    servers are relevant for a user intent; this manager starts those configured
    servers for the duration of one agent run and tears them down afterwards.
    """

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        console: Console | None = None,
        terminate_timeout_seconds: float = 3.0,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.console = console
        self.terminate_timeout_seconds = terminate_timeout_seconds

    @contextmanager
    def profile_session(self, profile: ToolProfile | None) -> Iterator[MCPSession]:
        session = self.start_for_profile(profile)
        try:
            yield session
        finally:
            self.stop_session(session)

    def start_for_profile(self, profile: ToolProfile | None) -> MCPSession:
        requested = tuple(profile.mcp_servers if profile else ())
        session = MCPSession(requested_servers=requested)
        if not requested:
            return session

        try:
            config = load_config(self.workspace_root).mcp
        except ConfigError as exc:
            for name in requested:
                session.states.append(
                    MCPServerState(
                        name=name,
                        requested=True,
                        started=False,
                        skipped=True,
                        reason=f"mcp config unavailable: {exc}",
                    )
                )
            return session

        if not config.enabled:
            for name in requested:
                session.states.append(
                    MCPServerState(
                        name=name,
                        requested=True,
                        started=False,
                        skipped=True,
                        reason="mcp is disabled in config",
                    )
                )
            return session

        for name in requested:
            server = config.servers.get(name)
            if server is None:
                session.states.append(
                    MCPServerState(
                        name=name,
                        requested=True,
                        started=False,
                        skipped=True,
                        reason="mcp server is not configured",
                    )
                )
                continue
            state, process = self._start_server(name, server)
            session.states.append(state)
            if process is not None:
                session.processes[name] = process
        return session

    def stop_session(self, session: MCPSession) -> None:
        for name, process in list(session.processes.items()):
            if process.poll() is not None:
                continue
            process.terminate()
            try:
                process.wait(timeout=self.terminate_timeout_seconds)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=self.terminate_timeout_seconds)
            if self.console is not None:
                self.console.print(f"[dim]Stopped MCP server:[/dim] {name}")

    def _start_server(
        self,
        name: str,
        server: MCPServerConfig,
    ) -> tuple[MCPServerState, subprocess.Popen[str] | None]:
        if not server.enabled:
            return (
                MCPServerState(
                    name=name,
                    requested=True,
                    started=False,
                    skipped=True,
                    reason="mcp server is disabled",
                ),
                None,
            )
        if not server.command:
            return (
                MCPServerState(
                    name=name,
                    requested=True,
                    started=False,
                    skipped=True,
                    reason="mcp server command is empty",
                ),
                None,
            )

        command = [server.command, *server.args]
        env = os.environ.copy()
        env.update(server.env)
        try:
            process = subprocess.Popen(
                command,
                cwd=self.workspace_root,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
            )
        except OSError as exc:
            return (
                MCPServerState(
                    name=name,
                    requested=True,
                    started=False,
                    skipped=True,
                    reason=f"failed to start mcp server: {exc}",
                    command=command,
                ),
                None,
            )

        # Give fast-failing commands a short window to exit so the caller sees a
        # useful lifecycle state instead of a dead process marked as started.
        deadline = time.monotonic() + min(server.startup_timeout_seconds, 1.0)
        while time.monotonic() < deadline:
            if process.poll() is not None:
                stderr = _read_available(process.stderr)
                return (
                    MCPServerState(
                        name=name,
                        requested=True,
                        started=False,
                        skipped=True,
                        reason=f"mcp server exited during startup: code={process.returncode} stderr={stderr}",
                        command=command,
                    ),
                    None,
                )
            time.sleep(0.05)

        state = MCPServerState(
            name=name,
            requested=True,
            started=True,
            skipped=False,
            reason="started on demand for this agent run",
            command=command,
            pid=process.pid,
        )
        if self.console is not None:
            self.console.print(f"[dim]Started MCP server on demand:[/dim] {name} pid={process.pid}")
        return state, process


def _read_available(stream: object) -> str:
    if stream is None or not hasattr(stream, "read"):
        return ""
    try:
        return str(stream.read() or "")[:2_000]
    except Exception:
        return ""
