from __future__ import annotations

import os
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from uuid import uuid4

from rich.console import Console
from rich.prompt import Confirm

from ..config.loader import ConfigError, DockerConfig, load_config
from ..utils.diff import PatchSet, apply_patch_set, create_patch_set_from_snapshots
from .docker_runner import DockerRunner, DockerRunnerError, DockerRunResult
from .command_guard import CommandGuard, CommandGuardError
from .fs_guard import DEFAULT_DENY_PATTERNS


class PatchValidationError(RuntimeError):
    """Raised when a patch cannot be validated in an isolated workspace."""


@dataclass(frozen=True, slots=True)
class PatchValidationResult:
    temp_root: str
    commands: tuple[str, ...]
    docker_image: str
    docker_network: str
    results: tuple[DockerRunResult, ...]
    workspace_mutations: tuple[str, ...] = ()
    skipped: bool = False
    skip_reason: str | None = None

    @property
    def ok(self) -> bool:
        if self.skipped:
            return True
        return not self.workspace_mutations and all(
            (not result.timed_out) and result.returncode == 0 for result in self.results
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "temp_root": self.temp_root,
            "commands": list(self.commands),
            "docker_image": self.docker_image,
            "docker_network": self.docker_network,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "results": [result.as_dict() for result in self.results],
            "workspace_mutations": list(self.workspace_mutations),
        }


@dataclass(frozen=True, slots=True)
class ValidatedPatchTransaction:
    transaction: object
    validation: PatchValidationResult


class PatchWorkspaceVerifier:
    """Validate a patch against a full temporary copy before touching real files.

    The production workspace remains unchanged while the patch is applied to a
    copied workspace. Validation commands run inside Docker with the temporary
    workspace mounted read-write, so tests can create caches and temporary build
    files without mutating the user's real project.
    """

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
        console: Console | None = None,
        max_output_chars: int = 20_000,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.deny_patterns = deny_patterns
        self.console = console or Console()
        self.max_output_chars = max_output_chars
        self.temp_base = self.workspace_root / ".agent" / "tmp" / "patch-validation"

    def validate_then_apply(
        self,
        patch_set: PatchSet,
        *,
        validation_commands: Sequence[str] | None = None,
        validation_timeout_seconds: float = 120.0,
        require_confirmation: bool = True,
    ) -> ValidatedPatchTransaction:
        commands = tuple(validation_commands) if validation_commands is not None else tuple(
            detect_validation_commands(self.workspace_root)
        )
        self._validate_commands(commands)
        validation = self.validate_patch(
            patch_set,
            validation_commands=commands,
            validation_timeout_seconds=validation_timeout_seconds,
        )
        if not validation.ok:
            raise PatchValidationError("patch validation failed in temporary workspace")

        self._print_validation_summary(validation)
        transaction = apply_patch_set(
            patch_set,
            require_confirmation=require_confirmation,
            show_diff=True,
            console=self.console,
            deny_patterns=self.deny_patterns,
        )
        return ValidatedPatchTransaction(transaction=transaction, validation=validation)

    def validate_patch(
        self,
        patch_set: PatchSet,
        *,
        validation_commands: Sequence[str] | None = None,
        validation_timeout_seconds: float = 120.0,
    ) -> PatchValidationResult:
        """Validate a candidate patch without touching the real workspace."""

        commands = tuple(validation_commands) if validation_commands is not None else tuple(
            detect_validation_commands(self.workspace_root)
        )
        self._validate_commands(commands)
        if not patch_set.files:
            return PatchValidationResult(
                temp_root="",
                commands=commands,
                docker_image="",
                docker_network="none",
                results=(),
                skipped=True,
                skip_reason="patch is empty",
            )

        temp_root = self._create_temp_workspace(patch_set.id)
        try:
            temp_patch_set = create_patch_set_from_snapshots(
                workspace_root=temp_root,
                before=patch_set.before,
                after=patch_set.after,
            )
            apply_patch_set(
                temp_patch_set,
                require_confirmation=False,
                show_diff=False,
                console=self.console,
                deny_patterns=self.deny_patterns,
            )
            return self._run_validation(
                temp_root,
                commands=commands,
                timeout_seconds=validation_timeout_seconds,
            )
        finally:
            self._cleanup_temp_workspace(temp_root)

    def _validate_commands(self, commands: tuple[str, ...]) -> None:
        guard = CommandGuard(self.workspace_root, deny_patterns=self.deny_patterns)
        for command in commands:
            try:
                risk = guard.validate(command)
            except (CommandGuardError, OSError) as exc:
                raise PatchValidationError(f"validation command rejected: {command}: {exc}") from exc
            if risk.forbidden or risk.risk_level == "high":
                reasons = ", ".join(risk.reasons) or risk.risk_level
                raise PatchValidationError(f"unsafe validation command rejected: {command}: {reasons}")

    def _create_temp_workspace(self, patch_id: str) -> Path:
        self.temp_base.mkdir(parents=True, exist_ok=True)
        temp_root = (self.temp_base / f"{patch_id}-{uuid4().hex}" / "workspace").resolve()
        self._assert_temp_path(temp_root)

        if temp_root.exists():
            shutil.rmtree(temp_root)

        shutil.copytree(
            self.workspace_root,
            temp_root,
            symlinks=True,
            ignore=self._copy_ignore,
        )
        return temp_root

    def _copy_ignore(self, directory: str, names: list[str]) -> set[str]:
        ignored = _copy_ignore(directory, names)
        directory_path = Path(directory).resolve()
        for name in names:
            candidate = (directory_path / name).resolve(strict=False)
            try:
                relative = candidate.relative_to(self.workspace_root).as_posix()
            except ValueError:
                ignored.add(name)
                continue
            if any(_matches_deny_pattern(relative, pattern) for pattern in self.deny_patterns):
                ignored.add(name)
        return ignored

    def _cleanup_temp_workspace(self, temp_root: Path) -> None:
        if not temp_root:
            return
        resolved = temp_root.resolve()
        self._assert_temp_path(resolved)
        if resolved.exists():
            shutil.rmtree(resolved.parent)

    def _assert_temp_path(self, path: Path) -> None:
        resolved_base = self.temp_base.resolve()
        resolved_path = path.resolve()
        try:
            resolved_path.relative_to(resolved_base)
        except ValueError as exc:
            raise PatchValidationError(f"refusing to operate outside patch temp dir: {resolved_path}") from exc

    def _run_validation(
        self,
        temp_root: Path,
        *,
        commands: tuple[str, ...],
        timeout_seconds: float,
    ) -> PatchValidationResult:
        docker_config = _load_docker_config(self.workspace_root)
        image = os.getenv("CODING_AGENT_DOCKER_IMAGE") or docker_config.image

        if not commands:
            return PatchValidationResult(
                temp_root=str(temp_root),
                commands=commands,
                docker_image=image,
                docker_network=docker_config.network,
                results=(),
                skipped=True,
                skip_reason="no validation command detected or provided",
            )

        if not docker_config.enabled:
            self.console.print("[yellow]Docker execution is disabled in .agent/config.toml.[/yellow]")
            self.console.print("[bold]Purpose:[/bold] validate patch in a temporary workspace before real apply")
            self.console.print(f"[bold]Temp workspace:[/bold] {temp_root}")
            self.console.print(f"[bold]Docker image:[/bold] {image}")
            self.console.print(f"[bold]Docker network:[/bold] {docker_config.network}")
            self.console.print(f"[bold]Validation commands:[/bold] {' && '.join(commands)}")
            if not Confirm.ask("Enable Docker for patch validation only?", default=False):
                raise PatchValidationError("Docker validation declined by user")

        runner = DockerRunner(
            temp_root,
            network=docker_config.network,
            max_output_chars=self.max_output_chars,
        )
        before_fingerprints = _source_fingerprints(temp_root)
        results: list[DockerRunResult] = []
        for command in commands:
            self.console.print(f"[bold]Validating patch in Docker:[/bold] {command}")
            result = runner.run(
                image=image,
                command=command,
                timeout_seconds=timeout_seconds,
                read_only=False,
            )
            results.append(result)
            if result.timed_out or result.returncode != 0:
                self._print_command_failure(command, result)
                break

        after_fingerprints = _source_fingerprints(temp_root)
        mutations = _fingerprint_changes(before_fingerprints, after_fingerprints)
        if mutations:
            self.console.print("[red]Validation modified source/config files in the temporary workspace.[/red]")
            self.console.print(", ".join(mutations[:20]))

        return PatchValidationResult(
            temp_root=str(temp_root),
            commands=commands,
            docker_image=image,
            docker_network=docker_config.network,
            results=tuple(results),
            workspace_mutations=tuple(mutations),
        )

    def _print_validation_summary(self, validation: PatchValidationResult) -> None:
        if validation.skipped:
            self.console.print(f"[yellow]Patch validation skipped:[/yellow] {validation.skip_reason}")
            return
        self.console.print("[green]Patch validation passed in temporary workspace.[/green]")

    def _print_command_failure(self, command: str, result: DockerRunResult) -> None:
        self.console.print("[red]Patch validation command failed.[/red]")
        self.console.print(f"[bold]Command:[/bold] {command}")
        self.console.print(f"[bold]Return code:[/bold] {result.returncode}")
        if result.stdout:
            self.console.print("[bold]stdout:[/bold]")
            self.console.print(result.stdout)
        if result.stderr:
            self.console.print("[bold]stderr:[/bold]")
            self.console.print(result.stderr)


def detect_validation_commands(workspace_root: str | Path) -> list[str]:
    root = Path(workspace_root).expanduser().resolve()
    if (root / "pyproject.toml").exists() and (root / "src").is_dir():
        return ["python -B -m compileall src"]
    if (root / "setup.py").exists() and (root / "src").is_dir():
        return ["python -B -m compileall src"]
    return []


def _load_docker_config(workspace: Path) -> DockerConfig:
    try:
        return load_config(workspace).docker
    except ConfigError:
        return DockerConfig(
            enabled=False,
            image=os.getenv("CODING_AGENT_DOCKER_IMAGE", "python:3.11"),
            network="none",
        )


def _copy_ignore(directory: str, names: list[str]) -> set[str]:
    dir_path = Path(directory)
    ignored: set[str] = set()

    heavy_names = {
        ".agent",
        ".git",
        ".hg",
        ".svn",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".conda",
        "dist",
        "build",
    }
    ignored.update(name for name in names if name in heavy_names)

    if dir_path.name == ".agent":
        ignored.update(
            name
            for name in names
            if name in {"tmp", "projects", "cache", "sessions", "logs", "artifacts", "patches"}
        )

    return ignored


def _matches_deny_pattern(relative_path: str, pattern: str) -> bool:
    from fnmatch import fnmatch

    normalized = pattern.replace("\\", "/")
    if fnmatch(relative_path, normalized):
        return True
    return "/" not in normalized and any(fnmatch(part, normalized) for part in relative_path.split("/"))


_SOURCE_SUFFIXES = {
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt", ".kts",
    ".toml", ".json", ".yaml", ".yml", ".ini", ".cfg", ".xml", ".gradle",
    ".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".sql", ".go", ".rs",
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".cs", ".php", ".rb",
    ".scala", ".swift", ".vue", ".svelte", ".html", ".htm", ".css", ".scss",
    ".jinja", ".jinja2", ".j2", ".properties", ".lock",
}
_SOURCE_NAMES = {
    "dockerfile", "makefile", "pom.xml", "package.json", "pyproject.toml",
    "requirements.txt", "settings.gradle", "settings.gradle.kts",
    "go.mod", "go.sum", "cargo.toml", "cargo.lock", "gemfile", "rakefile",
    "build.gradle", "build.gradle.kts", "justfile",
}
_GENERATED_PARTS = {
    ".agent", ".git", ".gradle", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "__pycache__", "build", "coverage", "dist", "node_modules", "out", "target",
}


def _source_fingerprints(root: Path) -> dict[str, str]:
    fingerprints: dict[str, str] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part.lower() in _GENERATED_PARTS for part in relative.parts):
            continue
        if path.suffix.lower() not in _SOURCE_SUFFIXES and path.name.lower() not in _SOURCE_NAMES:
            continue
        try:
            fingerprints[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            fingerprints[relative.as_posix()] = "<unreadable>"
    return fingerprints


def _fingerprint_changes(before: dict[str, str], after: dict[str, str]) -> list[str]:
    paths = sorted(set(before) | set(after))
    return [path for path in paths if before.get(path) != after.get(path)]
