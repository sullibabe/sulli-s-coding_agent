from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Mapping
from uuid import uuid4

from rich.console import Console
from rich.prompt import Confirm
from rich.text import Text

from ..sandbox.fs_guard import DEFAULT_DENY_PATTERNS, FilesystemGuard
from ..sandbox.rollback import (
    FileSnapshot,
    PatchTransaction,
    RollbackManager,
    SnapshotBundle,
    assert_snapshots_match,
    sha256_text,
)

HUNK_HEADER_RE = re.compile(r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? \+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@")


class PatchApplyError(RuntimeError):
    """Raised when a unified diff cannot be safely applied."""


class PatchDeclinedError(RuntimeError):
    """Raised when the user declines patch application."""


@dataclass(frozen=True, slots=True)
class FilePatch:
    path: str
    before: FileSnapshot
    after: FileSnapshot
    diff: str


@dataclass(frozen=True, slots=True)
class PatchSet:
    id: str
    workspace_root: str
    created_at: datetime
    files: tuple[FilePatch, ...]
    before: SnapshotBundle
    after: SnapshotBundle

    def unified_diff(self) -> str:
        return "".join(file_patch.diff for file_patch in self.files)

    def paths(self) -> list[str]:
        return [file_patch.path for file_patch in self.files]


def generate_unified_diff(
    before: str | None,
    after: str | None,
    *,
    path: str,
    context_lines: int = 3,
) -> str:
    before_lines = [] if before is None else before.splitlines()
    after_lines = [] if after is None else after.splitlines()
    fromfile = "/dev/null" if before is None else f"a/{path}"
    tofile = "/dev/null" if after is None else f"b/{path}"

    diff_lines = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=fromfile,
            tofile=tofile,
            lineterm="",
            n=context_lines,
        )
    )
    if not diff_lines:
        return ""
    return "\n".join(diff_lines) + "\n"


def create_patch_set(
    changes: Mapping[str | Path, str | None],
    *,
    workspace_root: str | Path | None = None,
    deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
    encoding: str = "utf-8",
    context_lines: int = 3,
) -> PatchSet:
    root = (Path.cwd() if workspace_root is None else Path(workspace_root)).expanduser().resolve()
    manager = RollbackManager(root, deny_patterns=deny_patterns, encoding=encoding)

    normalized_changes: dict[str, str | None] = {}
    for raw_path, after_content in changes.items():
        target = manager.guard.resolve(raw_path)
        relative_path = manager.guard.relative_path(target)
        normalized_changes[relative_path] = after_content

    before = manager.capture(normalized_changes.keys())
    before_by_path = before.by_path()
    after_files = tuple(
        FileSnapshot.from_content(path, content, encoding=encoding)
        for path, content in normalized_changes.items()
    )
    after = SnapshotBundle(
        id=str(uuid4()),
        workspace_root=str(manager.workspace_root),
        captured_at=datetime.now(UTC),
        files=after_files,
    )
    after_by_path = after.by_path()

    file_patches: list[FilePatch] = []
    for path in normalized_changes:
        before_file = before_by_path[path]
        after_file = after_by_path[path]
        if before_file.content_hash == after_file.content_hash:
            continue

        diff = generate_unified_diff(
            before_file.content,
            after_file.content,
            path=path,
            context_lines=context_lines,
        )
        file_patches.append(
            FilePatch(
                path=path,
                before=before_file,
                after=after_file,
                diff=diff,
            )
        )

    filtered_paths = {file_patch.path for file_patch in file_patches}
    before = SnapshotBundle(
        id=before.id,
        workspace_root=before.workspace_root,
        captured_at=before.captured_at,
        files=tuple(file for file in before.files if file.path in filtered_paths),
    )
    after = SnapshotBundle(
        id=after.id,
        workspace_root=after.workspace_root,
        captured_at=after.captured_at,
        files=tuple(file for file in after.files if file.path in filtered_paths),
    )

    return PatchSet(
        id=str(uuid4()),
        workspace_root=str(manager.workspace_root),
        created_at=datetime.now(UTC),
        files=tuple(file_patches),
        before=before,
        after=after,
    )


def create_patch_set_from_snapshots(
    *,
    workspace_root: str | Path,
    before: SnapshotBundle,
    after: SnapshotBundle,
    context_lines: int = 3,
) -> PatchSet:
    before_by_path = before.by_path()
    after_by_path = after.by_path()
    paths = sorted(set(before_by_path) | set(after_by_path))

    file_patches: list[FilePatch] = []
    for path in paths:
        before_file = before_by_path.get(path) or FileSnapshot.missing(path)
        after_file = after_by_path.get(path) or FileSnapshot.missing(path)
        if before_file.content_hash == after_file.content_hash:
            continue

        file_patches.append(
            FilePatch(
                path=path,
                before=before_file,
                after=after_file,
                diff=generate_unified_diff(
                    before_file.content,
                    after_file.content,
                    path=path,
                    context_lines=context_lines,
                ),
            )
        )

    return PatchSet(
        id=str(uuid4()),
        workspace_root=str(Path(workspace_root).expanduser().resolve()),
        created_at=datetime.now(UTC),
        files=tuple(file_patches),
        before=before,
        after=after,
    )


def colorize_unified_diff(diff: str) -> Text:
    text = Text()
    for line in diff.splitlines(keepends=True):
        style = None
        if line.startswith(("---", "+++", "@@")):
            style = "bold cyan"
        elif line.startswith("+"):
            style = "green"
        elif line.startswith("-"):
            style = "red"
        elif line.startswith("\\"):
            style = "yellow"
        else:
            style = "dim"
        text.append(line, style=style)
    return text


def print_colored_diff(diff: str, *, console: Console | None = None) -> None:
    (console or Console()).print(colorize_unified_diff(diff))


def confirm_patch(*, prompt: str = "Apply this patch?", default: bool = False) -> bool:
    return Confirm.ask(prompt, default=default)


def apply_patch_set(
    patch_set: PatchSet,
    *,
    require_confirmation: bool = True,
    show_diff: bool = True,
    console: Console | None = None,
    deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
    encoding: str = "utf-8",
) -> PatchTransaction:
    active_console = console or Console()
    if not patch_set.files:
        manager = RollbackManager(patch_set.workspace_root, deny_patterns=deny_patterns, encoding=encoding)
        return manager.transaction(
            patch_id=patch_set.id,
            before=patch_set.before,
            after=patch_set.after,
        )

    if show_diff:
        print_colored_diff(patch_set.unified_diff(), console=active_console)
    if require_confirmation and not confirm_patch():
        raise PatchDeclinedError("patch application declined by user")

    manager = RollbackManager(patch_set.workspace_root, deny_patterns=deny_patterns, encoding=encoding)
    manager.verify_matches(patch_set.before)

    applied_files: list[FilePatch] = []
    try:
        for file_patch in patch_set.files:
            _apply_file_patch(file_patch, manager.guard, encoding=encoding)
            applied_files.append(file_patch)

        actual_after = manager.capture(patch_set.paths())
        assert_snapshots_match(patch_set.after, actual_after)
    except Exception as exc:
        rollback_errors: list[str] = []
        for file_patch in reversed(applied_files):
            try:
                _restore_file_snapshot(file_patch.before, manager.guard, encoding=encoding)
            except Exception as rollback_exc:
                rollback_errors.append(f"{file_patch.path}: {rollback_exc}")
        if rollback_errors:
            raise PatchApplyError(
                f"patch failed and automatic rollback was incomplete: {'; '.join(rollback_errors)}"
            ) from exc
        manager.verify_matches(patch_set.before)
        raise PatchApplyError(f"patch failed; before snapshots were restored: {exc}") from exc
    return manager.transaction(
        patch_id=patch_set.id,
        before=patch_set.before,
        after=actual_after,
    )


def rollback_patch(
    transaction: PatchTransaction,
    *,
    require_confirmation: bool = True,
    console: Console | None = None,
    deny_patterns: tuple[str, ...] = DEFAULT_DENY_PATTERNS,
    encoding: str = "utf-8",
) -> PatchTransaction:
    manager = RollbackManager(transaction.workspace_root, deny_patterns=deny_patterns, encoding=encoding)
    manager.verify_matches(transaction.after)

    reverse_patch = create_patch_set_from_snapshots(
        workspace_root=transaction.workspace_root,
        before=transaction.after,
        after=transaction.before,
    )
    return apply_patch_set(
        reverse_patch,
        require_confirmation=require_confirmation,
        console=console,
        deny_patterns=deny_patterns,
        encoding=encoding,
    )


def apply_unified_diff_to_text(
    original: str,
    diff: str,
    *,
    final_newline: bool | None = None,
) -> str:
    original_lines = original.splitlines()
    diff_lines = diff.splitlines()
    output: list[str] = []
    source_index = 0
    index = 0

    while index < len(diff_lines):
        line = diff_lines[index]
        if line.startswith(("--- ", "+++ ")):
            index += 1
            continue

        match = HUNK_HEADER_RE.match(line)
        if not match:
            index += 1
            continue

        old_start = int(match.group("old_start"))
        copy_until = max(old_start - 1, 0)
        if copy_until < source_index:
            raise PatchApplyError("overlapping or out-of-order hunk")

        output.extend(original_lines[source_index:copy_until])
        source_index = copy_until
        index += 1

        while index < len(diff_lines):
            hunk_line = diff_lines[index]
            if HUNK_HEADER_RE.match(hunk_line):
                break
            if hunk_line.startswith(("--- ", "+++ ")):
                break
            if hunk_line.startswith("\\"):
                index += 1
                continue
            if not hunk_line:
                raise PatchApplyError("invalid empty diff line inside hunk")

            prefix = hunk_line[0]
            content = hunk_line[1:]
            if prefix == " ":
                _expect_source_line(original_lines, source_index, content)
                output.append(original_lines[source_index])
                source_index += 1
            elif prefix == "-":
                _expect_source_line(original_lines, source_index, content)
                source_index += 1
            elif prefix == "+":
                output.append(content)
            else:
                raise PatchApplyError(f"invalid hunk line prefix: {prefix!r}")

            index += 1

    output.extend(original_lines[source_index:])
    result = "\n".join(output)
    if final_newline is True:
        result += "\n"
    return result


def _apply_file_patch(file_patch: FilePatch, guard: FilesystemGuard, *, encoding: str) -> None:
    target = guard.resolve(file_patch.path)
    if file_patch.before.existed:
        if not target.exists():
            raise PatchApplyError(f"target file disappeared before patch: {file_patch.path}")
        current = target.read_text(encoding=encoding)
    else:
        if target.exists():
            raise PatchApplyError(f"target file already exists but patch expects creation: {file_patch.path}")
        current = ""

    current_hash = sha256_text(current, encoding=encoding) if file_patch.before.existed else None
    if current_hash != file_patch.before.content_hash:
        raise PatchApplyError(f"before snapshot mismatch for {file_patch.path}")

    patched = apply_unified_diff_to_text(
        current,
        file_patch.diff,
        final_newline=(file_patch.after.content or "").endswith("\n") if file_patch.after.existed else False,
    )

    if file_patch.after.existed:
        after_hash = sha256_text(patched, encoding=encoding)
        if after_hash != file_patch.after.content_hash:
            raise PatchApplyError(f"after snapshot mismatch for {file_patch.path}")
        _atomic_write_text(target, patched, encoding=encoding)
    else:
        if patched:
            raise PatchApplyError(f"delete patch left unexpected content for {file_patch.path}")
        target.unlink()


def _expect_source_line(lines: list[str], index: int, expected: str) -> None:
    if index >= len(lines):
        raise PatchApplyError("hunk tried to read past end of source")
    if lines[index] != expected:
        raise PatchApplyError(f"hunk context mismatch: expected {expected!r}, got {lines[index]!r}")


def _atomic_write_text(path: Path, content: str, *, encoding: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w",
        encoding=encoding,
        delete=False,
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".patch-tmp",
    ) as temp_file:
        temp_file.write(content)
        temp_path = Path(temp_file.name)

    temp_path.replace(path)


def _restore_file_snapshot(snapshot: FileSnapshot, guard: FilesystemGuard, *, encoding: str) -> None:
    target = guard.resolve(snapshot.path)
    if snapshot.existed:
        _atomic_write_text(target, snapshot.content or "", encoding=encoding)
    elif target.exists():
        if not target.is_file():
            raise PatchApplyError(f"rollback target is not a file: {snapshot.path}")
        target.unlink()
