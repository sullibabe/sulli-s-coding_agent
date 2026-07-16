from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

DEFAULT_DENY_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    ".agent/config.toml",
    ".agent/tool-results",
    ".agent/tool-results/*",
    ".agent/tool-results/**",
    ".ssh",
    ".ssh/*",
    "**/.ssh/*",
    "*.pem",
    "*.key",
    "id_rsa",
    "id_ed25519",
)


class FilesystemGuardError(PermissionError):
    """Raised when a filesystem operation violates workspace policy."""


@dataclass(frozen=True)
class FilesystemGuard:
    workspace_root: Path
    deny_patterns: tuple[str, ...] = field(default_factory=lambda: DEFAULT_DENY_PATTERNS)

    def __post_init__(self) -> None:
        object.__setattr__(self, "workspace_root", self.workspace_root.expanduser().resolve())
        object.__setattr__(self, "deny_patterns", tuple(pattern for pattern in self.deny_patterns if pattern))

    def resolve(self, path: str | Path = ".") -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.workspace_root / candidate

        resolved = candidate.resolve(strict=False)
        if not self.is_inside_workspace(resolved):
            raise FilesystemGuardError(f"path is outside workspace: {path}")

        self.ensure_allowed(resolved)
        return resolved

    def is_inside_workspace(self, path: Path) -> bool:
        try:
            path.expanduser().resolve(strict=False).relative_to(self.workspace_root)
            return True
        except ValueError:
            return False

    def ensure_allowed(self, path: Path) -> None:
        relative_path = self.relative_path(path)
        if self.is_denied(relative_path):
            raise FilesystemGuardError(f"path is denied by sandbox policy: {relative_path}")

    def relative_path(self, path: Path) -> str:
        return path.expanduser().resolve(strict=False).relative_to(self.workspace_root).as_posix()

    def is_denied(self, relative_path: str | Path) -> bool:
        rel = Path(relative_path).as_posix()
        parts = tuple(part for part in rel.split("/") if part)

        for pattern in self.deny_patterns:
            normalized = pattern.replace("\\", "/")
            if "/" in normalized:
                if fnmatch(rel, normalized):
                    return True
                continue

            if fnmatch(rel, normalized):
                return True
            if any(fnmatch(part, normalized) for part in parts):
                return True

        return False

    def rg_deny_globs(self) -> list[str]:
        globs: list[str] = []
        for pattern in self.deny_patterns:
            normalized = pattern.replace("\\", "/")
            if "/" in normalized:
                globs.append(f"!{normalized}")
            else:
                globs.append(f"!{normalized}")
                globs.append(f"!**/{normalized}")
        return globs
