from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Iterable

from ..sandbox.fs_guard import DEFAULT_DENY_PATTERNS, FilesystemGuard

DEFAULT_INCLUDE_GLOBS: tuple[str, ...] = (
    "*.py",
    "*.pyi",
    "*.md",
    "*.toml",
    "*.yaml",
    "*.yml",
    "*.json",
    "*.txt",
    "**/*.py",
    "**/*.pyi",
    "**/*.md",
    "**/*.toml",
    "**/*.yaml",
    "**/*.yml",
    "**/*.json",
    "**/*.txt",
)

DEFAULT_EXCLUDE_DIRS: tuple[str, ...] = (
    ".agent",
    ".conda",
    ".git",
    ".hg",
    ".idea",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    ".vscode",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
)


@dataclass(frozen=True, slots=True)
class ProjectFile:
    path: Path
    relative_path: str
    content_hash: str
    size_bytes: int
    modified_ns: int


class ProjectScanner:
    def __init__(
        self,
        workspace_root: str | Path,
        *,
        include_globs: Iterable[str] = DEFAULT_INCLUDE_GLOBS,
        exclude_dirs: Iterable[str] = DEFAULT_EXCLUDE_DIRS,
        deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
        max_file_bytes: int = 1_000_000,
    ) -> None:
        self.guard = FilesystemGuard(Path(workspace_root), deny_patterns=deny_patterns)
        self.include_globs = tuple(include_globs)
        self.exclude_dirs = tuple(exclude_dirs)
        self.max_file_bytes = max_file_bytes

    def scan(self) -> list[ProjectFile]:
        files: list[ProjectFile] = []
        for path in self._walk(self.guard.workspace_root):
            if not path.is_file():
                continue
            if not self.guard.is_inside_workspace(path):
                continue

            relative_path = self.guard.relative_path(path)
            if self.guard.is_denied(relative_path):
                continue
            if not self._is_included(relative_path):
                continue

            try:
                stat = path.stat()
            except OSError:
                continue
            if stat.st_size > self.max_file_bytes:
                continue

            try:
                content_hash = self._sha256(path)
            except OSError:
                continue

            files.append(
                ProjectFile(
                    path=path,
                    relative_path=relative_path,
                    content_hash=content_hash,
                    size_bytes=stat.st_size,
                    modified_ns=stat.st_mtime_ns,
                )
            )

        files.sort(key=lambda item: item.relative_path)
        return files

    def _walk(self, root: Path) -> Iterable[Path]:
        stack = [root]
        while stack:
            current = stack.pop()
            try:
                children = sorted(current.iterdir(), key=lambda item: item.name.lower(), reverse=True)
            except OSError:
                continue

            for child in children:
                if child.is_dir():
                    if self._is_excluded_dir(child):
                        continue
                    if not self.guard.is_inside_workspace(child):
                        continue
                    stack.append(child)
                else:
                    yield child

    def _is_excluded_dir(self, path: Path) -> bool:
        return path.name in self.exclude_dirs

    def _is_included(self, relative_path: str) -> bool:
        return any(fnmatch(relative_path, pattern) for pattern in self.include_globs)

    def _sha256(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
