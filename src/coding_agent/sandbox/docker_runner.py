from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

ALLOWED_DOCKER_NETWORKS = {"none", "bridge"}


class DockerRunnerError(RuntimeError):
    """Raised when DockerRunner is configured with invalid input."""


@dataclass(frozen=True, slots=True)
class DockerRunResult:
    image: str
    command: list[str]
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float

    def as_dict(self) -> dict[str, object]:
        return {
            "image": self.image,
            "command": self.command,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "duration_seconds": self.duration_seconds,
        }


class DockerRunner:
    def __init__(
        self,
        workspace_root: str | Path,
        *,
        docker_bin: str = "docker",
        container_workdir: str = "/app",
        user: str = "1000:1000",
        network: str = "none",
        max_output_chars: int = 50_000,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.docker_bin = docker_bin
        self.container_workdir = container_workdir
        self.user = user
        self.network = network
        self.max_output_chars = max_output_chars

        if not self.workspace_root.exists():
            raise DockerRunnerError(f"workspace does not exist: {self.workspace_root}")
        if not self.workspace_root.is_dir():
            raise DockerRunnerError(f"workspace is not a directory: {self.workspace_root}")
        if not self.user or self.user == "0" or self.user.startswith("0:"):
            raise DockerRunnerError("DockerRunner requires a non-root user")
        if self.network not in ALLOWED_DOCKER_NETWORKS:
            raise DockerRunnerError(f"DockerRunner network must be one of: {sorted(ALLOWED_DOCKER_NETWORKS)}")

    def run(
        self,
        image: str,
        command: str | Sequence[str],
        *,
        timeout_seconds: float = 60.0,
        env: dict[str, str] | None = None,
        read_only: bool = False,
        container_read_only: bool = False,
    ) -> DockerRunResult:
        if not image.strip():
            raise DockerRunnerError("image must not be empty")
        if timeout_seconds <= 0:
            raise DockerRunnerError("timeout_seconds must be greater than 0")

        docker_command = self.build_command(
            image=image,
            command=command,
            env=env,
            read_only=read_only,
            container_read_only=container_read_only,
        )

        started = time.monotonic()
        try:
            completed = subprocess.run(
                docker_command,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            return DockerRunResult(
                image=image,
                command=docker_command,
                returncode=None,
                stdout=self._truncate(exc.stdout),
                stderr=self._truncate(exc.stderr),
                timed_out=True,
                duration_seconds=round(time.monotonic() - started, 4),
            )

        return DockerRunResult(
            image=image,
            command=docker_command,
            returncode=completed.returncode,
            stdout=self._truncate(completed.stdout),
            stderr=self._truncate(completed.stderr),
            timed_out=False,
            duration_seconds=round(time.monotonic() - started, 4),
        )

    def build_command(
        self,
        *,
        image: str,
        command: str | Sequence[str],
        env: dict[str, str] | None = None,
        read_only: bool = False,
        container_read_only: bool = False,
    ) -> list[str]:
        container_command = self._container_command(command)
        mount_mode = "ro" if read_only else "rw"

        docker_command = [
            self.docker_bin,
            "run",
            "--rm",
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

        if container_read_only:
            docker_command.append("--read-only")

        for key, value in sorted((env or {}).items()):
            if not key or "=" in key:
                raise DockerRunnerError(f"invalid environment variable name: {key!r}")
            docker_command.extend(["--env", f"{key}={value}"])

        docker_command.append(image)
        docker_command.extend(container_command)
        return docker_command

    def _container_command(self, command: str | Sequence[str]) -> list[str]:
        if isinstance(command, str):
            if not command.strip():
                raise DockerRunnerError("command must not be empty")
            return ["/bin/sh", "-lc", command]

        result = [str(part) for part in command]
        if not result or not result[0].strip():
            raise DockerRunnerError("command must not be empty")
        return result

    def _truncate(self, value: str | bytes | None) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        if len(value) <= self.max_output_chars:
            return value
        suffix = f"\n...[truncated {len(value) - self.max_output_chars} chars]"
        return value[: max(self.max_output_chars - len(suffix), 0)] + suffix
