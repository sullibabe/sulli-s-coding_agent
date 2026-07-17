from __future__ import annotations

from pathlib import Path
from typing import Iterable


# These fields belong to the evaluator. A benchmark Agent must receive the
# public task prompt, never the answer, assertions, or hidden validation plan.
PRIVATE_EVALUATION_MARKERS: tuple[str, ...] = (
    '"gold_answer"',
    '"grader"',
    '"pass_criteria"',
    '"expected_answer_contains"',
    '"expected_files"',
    '"validation_command"',
    '"expected_tools"',
    '"expected_successful_tools"',
    '"expected_failed_tools"',
    '"forbidden_tools"',
    '"expect_patch"',
)

_EVALUATION_ROOTS: tuple[str, ...] = ("tests", "benchmarks")
_PRIVATE_DIRECTORY_NAMES: tuple[str, ...] = (
    "gold_answers",
    "benchmark-private",
    "benchmark_private",
)
_MAX_DEFINITION_BYTES = 2_000_000


class BenchmarkPrivacyError(RuntimeError):
    """Raised when private evaluator data could be exposed to the Agent."""


def discover_private_evaluation_paths(
    workspace_root: str | Path,
    *,
    tasks_path: str | Path | None = None,
) -> frozenset[str]:
    """Return workspace-relative evaluator paths that must not be copied.

    The selected task definition is always private because even ordinary E2E
    JSONL files contain expected tools and validation commands. Other JSON
    definitions are detected by evaluator-only keys. Discovery is deliberately
    limited to tests/ and benchmarks/ so normal project JSON files stay visible.
    """

    root = Path(workspace_root).expanduser().resolve()
    hidden: set[str] = set()

    if tasks_path is not None:
        relative = _relative_to_root(Path(tasks_path).expanduser().resolve(), root)
        if relative is not None:
            hidden.add(relative)

    for root_name in _EVALUATION_ROOTS:
        evaluation_root = root / root_name
        if not evaluation_root.is_dir():
            continue

        reports = evaluation_root / "reports"
        if reports.is_dir():
            hidden.add(reports.relative_to(root).as_posix())

        for directory_name in _PRIVATE_DIRECTORY_NAMES:
            for directory in evaluation_root.rglob(directory_name):
                if directory.is_dir():
                    hidden.add(directory.relative_to(root).as_posix())

        for pattern in ("*.json", "*.jsonl"):
            for candidate in evaluation_root.rglob(pattern):
                if not candidate.is_file() or candidate.stat().st_size > _MAX_DEFINITION_BYTES:
                    continue
                try:
                    content = candidate.read_text(encoding="utf-8-sig", errors="replace")
                except OSError:
                    continue
                if any(marker in content for marker in PRIVATE_EVALUATION_MARKERS):
                    hidden.add(candidate.relative_to(root).as_posix())

    for directory_name in _PRIVATE_DIRECTORY_NAMES:
        candidate = root / directory_name
        if candidate.is_dir():
            hidden.add(candidate.relative_to(root).as_posix())

    return frozenset(hidden)


def private_copy_ignores(
    directory: str | Path,
    names: Iterable[str],
    *,
    workspace_root: str | Path,
    private_paths: Iterable[str],
) -> set[str]:
    """Translate private workspace-relative paths to copytree ignore names."""

    root = Path(workspace_root).expanduser().resolve()
    current = Path(directory).expanduser().resolve()
    relative_directory = current.relative_to(root)
    private = {Path(path).as_posix().strip("/") for path in private_paths}
    ignored: set[str] = set()

    for name in names:
        relative = (relative_directory / name).as_posix().strip("/")
        if relative in private:
            ignored.add(name)
    return ignored


def assert_private_paths_absent(workspace: str | Path, private_paths: Iterable[str]) -> None:
    """Fail closed if an oracle file unexpectedly survived workspace staging."""

    root = Path(workspace).expanduser().resolve()
    leaked = [path for path in private_paths if (root / path).exists()]
    if leaked:
        rendered = ", ".join(sorted(leaked))
        raise BenchmarkPrivacyError(f"private benchmark data leaked into Agent workspace: {rendered}")


def _relative_to_root(path: Path, root: Path) -> str | None:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return None
