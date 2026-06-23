from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from ..sandbox.fs_guard import DEFAULT_DENY_PATTERNS, FilesystemGuard, FilesystemGuardError
from ..sandbox.line_guard import build_line_anchors
from .base import ToolResult, error_result, normalize_workspace, ok_result


def read_file(
    path: str | Path,
    *,
    workspace_root: str | Path | None = None,
    deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
    encoding: str = "utf-8",
    max_bytes: int = 1_000_000,
) -> ToolResult:
    guard = _guard(workspace_root, deny_patterns)

    try:
        target = guard.resolve(path)
        if not target.exists():
            return error_result("read_file", "not_found", f"file not found: {path}")
        if not target.is_file():
            return error_result("read_file", "not_file", f"path is not a file: {path}")
        if target.stat().st_size > max_bytes:
            return error_result("read_file", "file_too_large", f"file exceeds max_bytes={max_bytes}: {path}")

        content = target.read_text(encoding=encoding)
        relative_path = guard.relative_path(target)
        line_anchors = build_line_anchors(relative_path, content)
        return ok_result(
            "read_file",
            {
                "path": relative_path,
                "absolute_path": str(target),
                "encoding": encoding,
                "size_bytes": target.stat().st_size,
                "content": content,
                "line_anchors": [anchor.as_dict() for anchor in line_anchors],
                "content_with_line_ids": _content_with_line_ids(content, line_anchors),
            },
        )
    except UnicodeDecodeError as exc:
        return error_result("read_file", "decode_error", str(exc))
    except FilesystemGuardError as exc:
        return error_result("read_file", "access_denied", str(exc))
    except OSError as exc:
        return error_result("read_file", "io_error", str(exc))


def list_files(
    path: str | Path = ".",
    *,
    workspace_root: str | Path | None = None,
    deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
    recursive: bool = False,
    include_dirs: bool = True,
    limit: int = 1_000,
) -> ToolResult:
    guard = _guard(workspace_root, deny_patterns)

    try:
        target = guard.resolve(path)
        if not target.exists():
            return error_result("list_files", "not_found", f"path not found: {path}")
        if not target.is_dir():
            return error_result("list_files", "not_directory", f"path is not a directory: {path}")

        entries: list[dict[str, Any]] = []
        skipped_denied = 0
        iterator = target.rglob("*") if recursive else target.iterdir()

        for entry in iterator:
            if not guard.is_inside_workspace(entry):
                skipped_denied += 1
                continue

            relative = guard.relative_path(entry)
            if guard.is_denied(relative):
                skipped_denied += 1
                continue
            if entry.is_dir() and not include_dirs:
                continue

            stat = entry.stat()
            entries.append(
                {
                    "path": relative,
                    "name": entry.name,
                    "type": "directory" if entry.is_dir() else "file",
                    "size_bytes": stat.st_size if entry.is_file() else None,
                    "modified_at": stat.st_mtime,
                }
            )

            if len(entries) >= limit:
                break

        return ok_result(
            "list_files",
            {
                "path": guard.relative_path(target),
                "recursive": recursive,
                "count": len(entries),
                "limit": limit,
                "truncated": len(entries) >= limit,
                "skipped_denied": skipped_denied,
                "entries": entries,
            },
        )
    except FilesystemGuardError as exc:
        return error_result("list_files", "access_denied", str(exc))
    except OSError as exc:
        return error_result("list_files", "io_error", str(exc))


def search_files(
    query: str,
    glob: str = "**/*",
    *,
    workspace_root: str | Path | None = None,
    deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
    limit: int = 100,
    timeout_seconds: float = 10.0,
) -> ToolResult:
    guard = _guard(workspace_root, deny_patterns)

    try:
        workspace = guard.resolve(".")
        command = [
            "rg",
            "--json",
            "--line-number",
            "--column",
            "--hidden",
            "--glob",
            glob,
        ]
        for deny_glob in guard.rg_deny_globs():
            command.extend(["--glob", deny_glob])
        command.extend(["--", query, str(workspace)])

        completed = subprocess.run(
            command,
            capture_output=True,
            check=False,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )

        if completed.returncode not in (0, 1):
            return error_result("search_files", "ripgrep_error", completed.stderr.strip() or "ripgrep failed")

        matches: list[dict[str, Any]] = []
        for line in completed.stdout.splitlines():
            event = json.loads(line)
            if event.get("type") != "match":
                continue

            data = event["data"]
            matched_path = Path(data["path"]["text"]).resolve(strict=False)
            if not guard.is_inside_workspace(matched_path):
                continue

            relative = guard.relative_path(matched_path)
            if guard.is_denied(relative):
                continue

            submatches = data.get("submatches", [])
            matches.append(
                {
                    "path": relative,
                    "line_number": data["line_number"],
                    "line": data["lines"]["text"].rstrip("\r\n"),
                    "submatches": [
                        {
                            "match": item["match"]["text"],
                            "start": item["start"],
                            "end": item["end"],
                        }
                        for item in submatches
                    ],
                }
            )

            if len(matches) >= limit:
                break

        return ok_result(
            "search_files",
            {
                "query": query,
                "glob": glob,
                "count": len(matches),
                "limit": limit,
                "truncated": len(matches) >= limit,
                "matches": matches,
            },
        )
    except FileNotFoundError:
        return error_result("search_files", "ripgrep_not_found", "ripgrep executable `rg` was not found")
    except subprocess.TimeoutExpired:
        return error_result("search_files", "timeout", f"ripgrep timed out after {timeout_seconds} seconds")
    except json.JSONDecodeError as exc:
        return error_result("search_files", "parse_error", str(exc))
    except FilesystemGuardError as exc:
        return error_result("search_files", "access_denied", str(exc))
    except OSError as exc:
        return error_result("search_files", "io_error", str(exc))


def _guard(workspace_root: str | Path | None, deny_patterns: tuple[str, ...]) -> FilesystemGuard:
    return FilesystemGuard(
        workspace_root=normalize_workspace(workspace_root),
        deny_patterns=deny_patterns,
    )


def _content_with_line_ids(content: str, line_anchors: list[Any]) -> str:
    lines = content.splitlines()
    rendered: list[str] = []
    for index, line in enumerate(lines):
        rendered.append(f"{line_anchors[index].line_id} {line}")
    return "\n".join(rendered)
