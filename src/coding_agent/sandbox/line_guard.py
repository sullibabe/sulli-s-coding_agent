from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .fs_guard import DEFAULT_DENY_PATTERNS, FilesystemGuard


class LineGuardError(RuntimeError):
    """Raised when a line anchor no longer matches the current file."""


@dataclass(frozen=True, slots=True)
class LineAnchor:
    path: str
    line_no: int
    line_id: str
    content_hash: str
    text_preview: str

    def as_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "line_no": self.line_no,
            "line_id": self.line_id,
            "content_hash": self.content_hash,
            "text_preview": self.text_preview,
        }


def build_line_anchors(path: str, content: str) -> list[LineAnchor]:
    anchors: list[LineAnchor] = []
    for line_no, line in enumerate(content.splitlines(), start=1):
        content_hash = line_hash(path, line_no, line)
        anchors.append(
            LineAnchor(
                path=path,
                line_no=line_no,
                line_id=f"LINE#{line_no:05d}:{content_hash[:12]}",
                content_hash=content_hash,
                text_preview=line[:160],
            )
        )
    return anchors


def validate_line_anchors(
    anchors: Iterable[dict[str, object]],
    *,
    workspace_root: str | Path,
    deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
    encoding: str = "utf-8",
) -> None:
    guard = FilesystemGuard(Path(workspace_root), deny_patterns=deny_patterns)
    grouped: dict[str, list[dict[str, object]]] = {}
    for anchor in anchors:
        path = str(anchor.get("path") or "")
        if not path:
            raise LineGuardError("line anchor missing path")
        grouped.setdefault(path, []).append(anchor)

    for path, path_anchors in grouped.items():
        target = guard.resolve(path)
        if not target.exists() or not target.is_file():
            raise LineGuardError(f"line anchor target is not a file: {path}")
        relative = guard.relative_path(target)
        lines = target.read_text(encoding=encoding).splitlines()
        for anchor in path_anchors:
            _validate_one_anchor(relative, lines, anchor)


def line_hash(path: str, line_no: int, text: str) -> str:
    payload = f"{Path(path).as_posix()}|{line_no}|{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_one_anchor(relative_path: str, lines: list[str], anchor: dict[str, object]) -> None:
    try:
        line_no = int(anchor.get("line_no"))
    except (TypeError, ValueError) as exc:
        raise LineGuardError("line anchor has invalid line_no") from exc

    if line_no < 1 or line_no > len(lines):
        raise LineGuardError(f"line anchor out of range for {relative_path}: {line_no}")

    expected_line_id = str(anchor.get("line_id") or "")
    actual_line = lines[line_no - 1]
    actual_hash = line_hash(relative_path, line_no, actual_line)
    actual_line_id = f"LINE#{line_no:05d}:{actual_hash[:12]}"
    if expected_line_id != actual_line_id:
        raise LineGuardError(
            f"line anchor mismatch for {relative_path}:{line_no}; "
            f"expected {expected_line_id}, got {actual_line_id}"
        )

    expected_text = anchor.get("expected")
    if isinstance(expected_text, str) and expected_text != actual_line:
        raise LineGuardError(f"line anchor expected text mismatch for {relative_path}:{line_no}")
