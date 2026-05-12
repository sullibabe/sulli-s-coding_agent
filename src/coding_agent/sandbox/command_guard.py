from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .fs_guard import DEFAULT_DENY_PATTERNS, FilesystemGuard

RiskLevel = Literal["low", "medium", "high", "forbidden"]


class CommandGuardError(PermissionError):
    """Raised when a shell command violates sandbox policy."""


@dataclass(frozen=True, slots=True)
class CommandRisk:
    command: str
    risk_level: RiskLevel
    reasons: tuple[str, ...] = field(default_factory=tuple)
    forbidden: bool = False


FORBIDDEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(^|[\s;&|])sudo(?:\.exe)?($|[\s;&|])"), "uses forbidden privilege escalation command"),
    (re.compile(r"(?i)(^|[\s;&|])su($|[\s;&|])"), "uses forbidden privilege escalation command"),
    (re.compile(r"(?i)\brunas\b"), "uses forbidden privilege escalation command"),
    (re.compile(r"(?i)\bStart-Process\b.*\b-Verb\s+RunAs\b"), "uses forbidden privilege escalation command"),
    (
        re.compile(r"(?i)\b(curl|wget|iwr|Invoke-WebRequest)\b.*\|.*\b(sh|bash|python|python3|pwsh|powershell|iex|Invoke-Expression)\b"),
        "downloads remote content and pipes it into an interpreter",
    ),
    (
        re.compile(r"(?i)\b(powershell|pwsh)\b.*\b(iwr|Invoke-WebRequest|curl)\b.*\|.*\b(iex|Invoke-Expression)\b"),
        "downloads remote PowerShell content and evaluates it",
    ),
    (
        re.compile(r"(?i)\b(Invoke-Expression|iex)\b"),
        "evaluates dynamic command text",
    ),
    (
        re.compile(r"(?i)(^|[\s;&|])git\s+reset\s+--hard\b"),
        "destructively resets the git working tree",
    ),
    (
        re.compile(r"(?i)(^|[\s;&|])git\s+clean\b.*(?:-[^\s]*f[^\s]*d|-[^\s]*d[^\s]*f)"),
        "destructively removes untracked files",
    ),
    (
        re.compile(r"(?i)(^|[\s;&|])rm\s+-[A-Za-z]*r[A-Za-z]*f[A-Za-z]*\s+(/|/app(?:/|\s|$)|\.(?:/|\s|$)|\*)"),
        "recursively removes a broad filesystem target",
    ),
    (
        re.compile(r"(?i)(^|[\s;&|])(del|erase)\b.*(?:/s|/q).*(\*|\.|/app)"),
        "recursively removes a broad filesystem target",
    ),
    (
        re.compile(r"(?i)(^|[\s;&|])(rd|rmdir)\b.*(?:/s|/q).*(\*|\.|/app)"),
        "recursively removes a broad directory target",
    ),
    (
        re.compile(r"(?i)\bRemove-Item\b.*\b-Recurse\b.*\b-Force\b"),
        "recursively removes files with force",
    ),
    (
        re.compile(r"(?i)\b(curl|wget)\b.*\s(-T|--upload-file)\s"),
        "uploads local content to a remote endpoint",
    ),
    (
        re.compile(r"(?i)\bcurl\b.*\s(-F|--form)\s+[^;&|]*@"),
        "uploads local content to a remote endpoint",
    ),
    (
        re.compile(r"(?i)\bcurl\b.*\s(--data-binary|--data|--data-raw|-d)\s+@"),
        "uploads local content to a remote endpoint",
    ),
    (
        re.compile(r"(?i)(^|[\s;&|])(scp|rsync)\b.*:"),
        "transfers local content to or from a remote host",
    ),
    (
        re.compile(r"(?i)(/var/run/docker\.sock|docker\.sock)"),
        "references the Docker socket",
    ),
    (
        re.compile(r"(?i)(^|[\s;&|])docker\b"),
        "attempts to control Docker from inside the sandbox",
    ),
    (
        re.compile(r"(?i)(^|[\s;&|])chmod\s+-R\s+777\b"),
        "recursively grants broad write/execute permissions",
    ),
    (
        re.compile(r"(?i)(^|[\s;&|])chown\s+-R\b"),
        "recursively changes file ownership",
    ),
)

HIGH_RISK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(^|[\s;&|])rm($|[\s;&|])"), "removes files"),
    (re.compile(r"(?i)(^|[\s;&|])del($|[\s;&|])"), "removes files"),
    (re.compile(r"(?i)(^|[\s;&|])erase($|[\s;&|])"), "removes files"),
    (re.compile(r"(?i)(^|[\s;&|])rmdir($|[\s;&|])"), "removes directories"),
    (re.compile(r"(?i)\bRemove-Item\b"), "removes files"),
    (re.compile(r"(?i)(^|[\s;&|])mv($|[\s;&|])"), "moves files"),
    (re.compile(r"(?i)(^|[\s;&|])move($|[\s;&|])"), "moves files"),
    (re.compile(r"(?i)(^|[\s;&|])cp($|[\s;&|])"), "copies files"),
    (re.compile(r"(?i)(^|[\s;&|])copy($|[\s;&|])"), "copies files"),
    (re.compile(r"(?i)\bSet-Content\b"), "writes files"),
    (re.compile(r"(?i)\bAdd-Content\b"), "writes files"),
    (re.compile(r"(?i)\bOut-File\b"), "writes files"),
    (re.compile(r"(?i)(^|[^<])>{1,2}($|[^>])"), "uses shell redirection"),
    (re.compile(r"(?i)(^|[\s;&|])git\s+reset\b"), "changes git working tree"),
    (re.compile(r"(?i)(^|[\s;&|])git\s+checkout\b"), "changes git working tree"),
    (re.compile(r"(?i)(^|[\s;&|])git\s+clean\b"), "removes untracked files"),
    (re.compile(r"(?i)(^|[\s;&|])git\s+apply\b"), "applies patches"),
    (re.compile(r"(?i)(^|[\s;&|])pip\s+install\b"), "installs packages"),
    (re.compile(r"(?i)(^|[\s;&|])python\s+-m\s+pip\s+install\b"), "installs packages"),
    (re.compile(r"(?i)(^|[\s;&|])npm\s+install\b"), "installs packages"),
    (re.compile(r"(?i)(^|[\s;&|])pnpm\s+install\b"), "installs packages"),
    (re.compile(r"(?i)(^|[\s;&|])yarn\s+add\b"), "installs packages"),
    (re.compile(r"(?i)(^|[\s;&|])uv\s+add\b"), "installs packages"),
    (re.compile(r"(?i)(^|[\s;&|])poetry\s+add\b"), "installs packages"),
)

MEDIUM_RISK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(^|[\s;&|])python($|[\s;&|])"), "executes Python code"),
    (re.compile(r"(?i)(^|[\s;&|])python\s+-m\b"), "executes Python module"),
    (re.compile(r"(?i)(^|[\s;&|])node($|[\s;&|])"), "executes Node.js code"),
    (re.compile(r"(?i)(^|[\s;&|])pytest\b"), "runs tests"),
    (re.compile(r"(?i)(^|[\s;&|])npm\s+(run|test)\b"), "runs npm script"),
    (re.compile(r"(?i)(^|[\s;&|])cargo\s+(test|build|run)\b"), "runs cargo command"),
    (re.compile(r"(?i)(^|[\s;&|])curl\b|\bwget\b"), "uses network tool"),
    (re.compile(r"(?i)(^|[\s;&|])ssh\b"), "opens a remote shell connection"),
    (re.compile(r"(?i)[;&|]"), "uses shell control operator"),
)

LOW_RISK_PREFIXES: tuple[str, ...] = (
    "dir",
    "echo",
    "findstr",
    "get-childitem",
    "get-content",
    "git diff",
    "git log",
    "git show",
    "git status",
    "ls",
    "pwd",
    "rg",
    "select-string",
    "type",
    "where",
)


class CommandGuard:
    def __init__(
        self,
        workspace_root: str | Path,
        *,
        deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
    ) -> None:
        self.fs_guard = FilesystemGuard(Path(workspace_root), deny_patterns=deny_patterns)

    @property
    def workspace_root(self) -> Path:
        return self.fs_guard.workspace_root

    def resolve_cwd(self, cwd: str | Path | None = None) -> Path:
        return self.fs_guard.resolve("." if cwd is None else cwd)

    def validate(self, command: str, *, cwd: str | Path | None = None) -> CommandRisk:
        command = command.strip()
        if not command:
            raise CommandGuardError("command must not be empty")

        resolved_cwd = self.resolve_cwd(cwd)
        if not resolved_cwd.exists():
            raise CommandGuardError(f"cwd does not exist: {resolved_cwd}")
        if not resolved_cwd.is_dir():
            raise CommandGuardError(f"cwd is not a directory: {resolved_cwd}")

        forbidden_reasons: list[str] = []
        for pattern, reason in FORBIDDEN_PATTERNS:
            if pattern.search(command):
                forbidden_reasons.append(reason)

        if forbidden_reasons:
            return CommandRisk(
                command=command,
                risk_level="forbidden",
                reasons=dedupe(tuple(forbidden_reasons)),
                forbidden=True,
            )

        path_reason = self._path_policy_reason(command, resolved_cwd)
        if path_reason:
            return CommandRisk(
                command=command,
                risk_level="forbidden",
                reasons=(path_reason,),
                forbidden=True,
            )

        high_reasons = tuple(reason for pattern, reason in HIGH_RISK_PATTERNS if pattern.search(command))
        if high_reasons:
            return CommandRisk(command=command, risk_level="high", reasons=dedupe(high_reasons))

        medium_reasons = tuple(reason for pattern, reason in MEDIUM_RISK_PATTERNS if pattern.search(command))
        if medium_reasons:
            return CommandRisk(command=command, risk_level="medium", reasons=dedupe(medium_reasons))

        normalized = command.lower().strip()
        if any(normalized == prefix or normalized.startswith(prefix + " ") for prefix in LOW_RISK_PREFIXES):
            return CommandRisk(command=command, risk_level="low", reasons=("read-only command pattern",))

        return CommandRisk(command=command, risk_level="medium", reasons=("unrecognized command",))

    def _path_policy_reason(self, command: str, cwd: Path) -> str | None:
        for raw_token in re.findall(r"(?<![A-Za-z])-?[A-Za-z]:[\\/][^\s'\";|&<>]+|/[^\s'\";|&<>]+", command):
            token = raw_token.lstrip("-")
            try:
                candidate = Path(token).expanduser().resolve(strict=False)
            except OSError:
                continue
            if not self.fs_guard.is_inside_workspace(candidate):
                return f"command references path outside workspace: {token}"
            try:
                self.fs_guard.ensure_allowed(candidate)
            except PermissionError as exc:
                return str(exc)

        for token in self._relative_path_tokens(command):
            candidate = (cwd / token).expanduser().resolve(strict=False)
            if not self.fs_guard.is_inside_workspace(candidate):
                return f"command references path outside workspace: {token}"
            try:
                self.fs_guard.ensure_allowed(candidate)
            except PermissionError as exc:
                return str(exc)
        return None

    def _relative_path_tokens(self, command: str) -> tuple[str, ...]:
        tokens: list[str] = []
        for raw in re.findall(r"""(?:"([^"]+)"|'([^']+)'|([^\s;&|<>]+))""", command):
            token = next(part for part in raw if part)
            normalized = token.replace("\\", "/")
            if "://" in normalized:
                continue
            if normalized.startswith(("-", "/")) and not normalized.startswith(("./", "../")):
                continue
            if (
                normalized.startswith(("./", "../"))
                or "/.." in normalized
                or normalized in (".env",)
                or normalized.startswith(".env.")
                or "/" in normalized
                or "\\" in token
            ):
                tokens.append(token)
        return tuple(tokens)


def dedupe(values: tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return tuple(result)
