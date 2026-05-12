from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Callable, TextIO, Sequence
from uuid import uuid4

logger = logging.getLogger(__name__)


class SandboxManagerError(RuntimeError):
    """Raised when sandbox container lifecycle management fails."""


@dataclass(frozen=True, slots=True)
class SandboxCommandResult:
    command: list[str]
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float

    def as_dict(self) -> dict[str, object]:
        return {
            "command": self.command,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "duration_seconds": self.duration_seconds,
        }


@dataclass(frozen=True, slots=True)
class SandboxContainer:
    id: str
    name: str
    image: str
    workspace_root: str
    container_workdir: str

    def as_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "name": self.name,
            "image": self.image,
            "workspace_root": self.workspace_root,
            "container_workdir": self.container_workdir,
        }


class SandboxManager:
    def __init__(
        self,
        workspace_root: str | Path,
        *,
        docker_bin: str = "docker",
        image: str = "python:3.11",
        container_workdir: str = "/app",
        user: str = "1000:1000",
        network: str = "none",
        name_prefix: str = "coding-agent",
        max_output_chars: int = 50_000,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.docker_bin = docker_bin
        self.image = image
        self.container_workdir = container_workdir
        self.user = user
        self.network = network
        self.name_prefix = name_prefix
        self.max_output_chars = max_output_chars
        self.container: SandboxContainer | None = None

        if not self.workspace_root.exists():
            raise SandboxManagerError(f"workspace does not exist: {self.workspace_root}")
        if not self.workspace_root.is_dir():
            raise SandboxManagerError(f"workspace is not a directory: {self.workspace_root}")
        if not self.image.strip():
            raise SandboxManagerError("image must not be empty")
        if not self.user or self.user == "0" or self.user.startswith("0:"):
            raise SandboxManagerError("sandbox container must use a non-root user")
        if self.network != "none":
            raise SandboxManagerError("sandbox container network must be 'none'")

    def __enter__(self) -> "SandboxManager":
        self.create()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self.container is not None:
            self.destroy()

    def create(
        self,
        *,
        env: dict[str, str] | None = None,
        read_only: bool = False,
        timeout_seconds: float = 60.0,
        keepalive_command: Sequence[str] | None = None,
    ) -> SandboxContainer:
        if self.container is not None:
            return self.container

        name = f"{self.name_prefix}-{uuid4().hex[:12]}"
        create_command = self.build_create_command(
            name=name,
            env=env,
            read_only=read_only,
            keepalive_command=keepalive_command,
        )
        created = self._run(create_command, timeout_seconds=timeout_seconds)
        if created.returncode != 0:
            raise SandboxManagerError(f"docker create failed: {created.stderr.strip() or created.stdout.strip()}")

        container_id = created.stdout.strip()
        start_command = [self.docker_bin, "start", container_id]
        started = self._run(start_command, timeout_seconds=timeout_seconds)
        if started.returncode != 0:
            self._run([self.docker_bin, "rm", "-f", container_id], timeout_seconds=timeout_seconds)
            raise SandboxManagerError(f"docker start failed: {started.stderr.strip() or started.stdout.strip()}")

        self.container = SandboxContainer(
            id=container_id,
            name=name,
            image=self.image,
            workspace_root=str(self.workspace_root),
            container_workdir=self.container_workdir,
        )
        return self.container

    def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_seconds: float = 60.0,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> SandboxCommandResult:
        container = self._require_container()
        exec_command = self.build_exec_command(
            container_id=container.id,
            command=command,
            workdir=workdir,
            env=env,
        )
        return self._run(exec_command, timeout_seconds=timeout_seconds)

    def exec_stream(
        self,
        command: str | Sequence[str],
        *,
        timeout_seconds: float = 60.0,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        log_sink: Callable[[str, str], None] | None = None,
    ) -> SandboxCommandResult:
        container = self._require_container()
        exec_command = self.build_exec_command(
            container_id=container.id,
            command=command,
            workdir=workdir,
            env=env,
        )
        return self._run_stream(exec_command, timeout_seconds=timeout_seconds, log_sink=log_sink)

    def destroy(self, *, timeout_seconds: float = 30.0) -> SandboxCommandResult:
        container = self._require_container()
        result = self._run([self.docker_bin, "rm", "-f", container.id], timeout_seconds=timeout_seconds)
        self.container = None
        return result

    def build_create_command(
        self,
        *,
        name: str,
        env: dict[str, str] | None = None,
        read_only: bool = False,
        keepalive_command: Sequence[str] | None = None,
    ) -> list[str]:
        mount_mode = "ro" if read_only else "rw"
        command = [
            self.docker_bin,
            "create",
            "--name",
            name,
            "--network",
            self.network,
            "--user",
            self.user,
            "--workdir",
            self.container_workdir,
            "--security-opt",
            "no-new-privileges",
            "--cap-drop",
            "ALL",
            "--mount",
            f"type=bind,source={self.workspace_root},target={self.container_workdir},{mount_mode}",
        ]

        if read_only:
            command.append("--read-only")

        for key, value in sorted((env or {}).items()):
            self._validate_env_name(key)
            command.extend(["--env", f"{key}={value}"])

        command.append(self.image)
        command.extend(keepalive_command or ["tail", "-f", "/dev/null"])
        return command

    def build_exec_command(
        self,
        *,
        container_id: str,
        command: str | Sequence[str],
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> list[str]:
        result = [self.docker_bin, "exec", "--workdir", workdir or self.container_workdir]

        for key, value in sorted((env or {}).items()):
            self._validate_env_name(key)
            result.extend(["--env", f"{key}={value}"])

        result.append(container_id)
        result.extend(self._container_command(command))
        return result

    def _run(self, command: list[str], *, timeout_seconds: float) -> SandboxCommandResult:
        if timeout_seconds <= 0:
            raise SandboxManagerError("timeout_seconds must be greater than 0")

        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            return SandboxCommandResult(
                command=command,
                returncode=None,
                stdout=self._truncate(exc.stdout),
                stderr=self._truncate(exc.stderr),
                timed_out=True,
                duration_seconds=round(time.monotonic() - started, 4),
            )

        return SandboxCommandResult(
            command=command,
            returncode=completed.returncode,
            stdout=self._truncate(completed.stdout),
            stderr=self._truncate(completed.stderr),
            timed_out=False,
            duration_seconds=round(time.monotonic() - started, 4),
        )

    def _run_stream(
        self,
        command: list[str],
        *,
        timeout_seconds: float,
        log_sink: Callable[[str, str], None] | None = None,
    ) -> SandboxCommandResult:
        if timeout_seconds <= 0:
            raise SandboxManagerError("timeout_seconds must be greater than 0")

        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []
        started = time.monotonic()

        process = subprocess.Popen(
            command,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def read_stream(stream_name: str, stream: TextIO, chunks: list[str]) -> None:
            try:
                for line in iter(stream.readline, ""):
                    chunks.append(line)
                    clean_line = line.rstrip("\r\n")
                    if stream_name == "stdout":
                        logger.info("sandbox.exec.stdout %s", clean_line)
                    else:
                        logger.warning("sandbox.exec.stderr %s", clean_line)
                    if log_sink is not None:
                        log_sink(stream_name, line)
            finally:
                stream.close()

        threads: list[threading.Thread] = []
        if process.stdout is not None:
            threads.append(
                threading.Thread(
                    target=read_stream,
                    args=("stdout", process.stdout, stdout_chunks),
                    daemon=True,
                )
            )
        if process.stderr is not None:
            threads.append(
                threading.Thread(
                    target=read_stream,
                    args=("stderr", process.stderr, stderr_chunks),
                    daemon=True,
                )
            )

        for thread in threads:
            thread.start()

        timed_out = False
        try:
            returncode = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            returncode = None

        for thread in threads:
            thread.join(timeout=1)

        return SandboxCommandResult(
            command=command,
            returncode=returncode,
            stdout=self._truncate("".join(stdout_chunks)),
            stderr=self._truncate("".join(stderr_chunks)),
            timed_out=timed_out,
            duration_seconds=round(time.monotonic() - started, 4),
        )

    def _require_container(self) -> SandboxContainer:
        if self.container is None:
            raise SandboxManagerError("container has not been created")
        return self.container

    def _container_command(self, command: str | Sequence[str]) -> list[str]:
        if isinstance(command, str):
            if not command.strip():
                raise SandboxManagerError("command must not be empty")
            return ["/bin/sh", "-lc", command]

        result = [str(part) for part in command]
        if not result or not result[0].strip():
            raise SandboxManagerError("command must not be empty")
        return result

    def _validate_env_name(self, key: str) -> None:
        if not key or "=" in key:
            raise SandboxManagerError(f"invalid environment variable name: {key!r}")

    def _truncate(self, value: str | bytes | None) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        if len(value) <= self.max_output_chars:
            return value
        suffix = f"\n...[truncated {len(value) - self.max_output_chars} chars]"
        return value[: max(self.max_output_chars - len(suffix), 0)] + suffix
