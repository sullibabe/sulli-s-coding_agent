from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable
from uuid import uuid4

from .fs_guard import DEFAULT_DENY_PATTERNS, FilesystemGuard


class SnapshotError(RuntimeError):
    """Raised when a snapshot cannot be captured or verified."""


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    path: str
    existed: bool
    content: str | None
    content_hash: str | None
    size_bytes: int
    modified_ns: int | None
    encoding: str = "utf-8"

    @classmethod
    def missing(cls, path: str, *, encoding: str = "utf-8") -> "FileSnapshot":
        return cls(
            path=path,
            existed=False,
            content=None,
            content_hash=None,
            size_bytes=0,
            modified_ns=None,
            encoding=encoding,
        )

    @classmethod
    def from_content(cls, path: str, content: str | None, *, encoding: str = "utf-8") -> "FileSnapshot":
        if content is None:
            return cls.missing(path, encoding=encoding)

        raw = content.encode(encoding)
        return cls(
            path=path,
            existed=True,
            content=content,
            content_hash=sha256_text(content, encoding=encoding),
            size_bytes=len(raw),
            modified_ns=None,
            encoding=encoding,
        )


@dataclass(frozen=True, slots=True)
class SnapshotBundle:
    id: str
    workspace_root: str
    captured_at: datetime
    files: tuple[FileSnapshot, ...]

    def by_path(self) -> dict[str, FileSnapshot]:
        return {snapshot.path: snapshot for snapshot in self.files}

    def paths(self) -> list[str]:
        return [snapshot.path for snapshot in self.files]


@dataclass(frozen=True, slots=True)
class PatchTransaction:
    id: str
    workspace_root: str
    before: SnapshotBundle
    after: SnapshotBundle
    patch_id: str
    applied_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class RollbackManager:
    def __init__(
        self,
        workspace_root: str | Path,
        *,
        deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
        encoding: str = "utf-8",
    ) -> None:
        self.guard = FilesystemGuard(Path(workspace_root), deny_patterns=deny_patterns)
        self.encoding = encoding

    @property
    def workspace_root(self) -> Path:
        return self.guard.workspace_root

    def capture(self, paths: Iterable[str | Path]) -> SnapshotBundle:
        snapshots = [self.capture_file(path) for path in paths]
        return SnapshotBundle(
            id=str(uuid4()),
            workspace_root=str(self.workspace_root),
            captured_at=datetime.now(UTC),
            files=tuple(snapshots),
        )

    def capture_file(self, path: str | Path) -> FileSnapshot:
        target = self.guard.resolve(path)
        relative_path = self.guard.relative_path(target)

        if not target.exists():
            return FileSnapshot.missing(relative_path, encoding=self.encoding)
        if not target.is_file():
            raise SnapshotError(f"path is not a file: {relative_path}")

        content = target.read_text(encoding=self.encoding)
        stat = target.stat()
        return FileSnapshot(
            path=relative_path,
            existed=True,
            content=content,
            content_hash=sha256_text(content, encoding=self.encoding),
            size_bytes=stat.st_size,
            modified_ns=stat.st_mtime_ns,
            encoding=self.encoding,
        )

    def verify_matches(self, expected: SnapshotBundle) -> None:
        actual = self.capture(expected.paths())
        assert_snapshots_match(expected, actual)

    def transaction(
        self,
        *,
        patch_id: str,
        before: SnapshotBundle,
        after: SnapshotBundle,
    ) -> PatchTransaction:
        return PatchTransaction(
            id=str(uuid4()),
            workspace_root=str(self.workspace_root),
            before=before,
            after=after,
            patch_id=patch_id,
        )


def assert_snapshots_match(expected: SnapshotBundle, actual: SnapshotBundle) -> None:
    expected_by_path = expected.by_path()
    actual_by_path = actual.by_path()

    if set(expected_by_path) != set(actual_by_path):
        missing = sorted(set(expected_by_path) - set(actual_by_path))
        extra = sorted(set(actual_by_path) - set(expected_by_path))
        raise SnapshotError(f"snapshot path mismatch: missing={missing}, extra={extra}")

    for path, expected_file in expected_by_path.items():
        actual_file = actual_by_path[path]
        if expected_file.existed != actual_file.existed:
            raise SnapshotError(f"snapshot existence mismatch for {path}")
        if expected_file.content_hash != actual_file.content_hash:
            raise SnapshotError(f"snapshot content hash mismatch for {path}")


def sha256_text(content: str, *, encoding: str = "utf-8") -> str:
    return hashlib.sha256(content.encode(encoding)).hexdigest()
