from __future__ import annotations

import asyncio
import json
import logging
import random
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any, Literal
from uuid import uuid4

from ..config.loader import ConfigError, load_config
from ..core.agent_loop import CodingAgent
from ..improvement.collector import FailureCollector
from ..improvement.store import ImprovementStore
from ..core.completion_loop import CompletionPolicy
from ..core.intent_gateway import IntentGateway
from ..core.tool_router import ToolRouter
from .privacy import (
    BenchmarkPrivacyError,
    assert_private_paths_absent,
    discover_private_evaluation_paths,
    private_copy_ignores,
)

logger = logging.getLogger(__name__)

TaskMode = Literal["readonly", "write"]
TaskDifficulty = Literal["easy", "medium", "hard"]


@dataclass(frozen=True, slots=True)
class E2ETask:
    id: str
    input: str
    category: str = "general"
    difficulty: TaskDifficulty = "medium"
    mode: TaskMode = "readonly"
    expected_tools: tuple[str, ...] = field(default_factory=tuple)
    expected_successful_tools: tuple[str, ...] = field(default_factory=tuple)
    expected_failed_tools: tuple[str, ...] = field(default_factory=tuple)
    forbidden_tools: tuple[str, ...] = field(default_factory=tuple)
    expect_patch: bool = False
    expected_files: tuple[str, ...] = field(default_factory=tuple)
    expected_answer_contains: tuple[str, ...] = field(default_factory=tuple)
    setup_files: dict[str, str] = field(default_factory=dict)
    validation_command: str | None = None
    validation_timeout_seconds: float = 60.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "E2ETask":
        if not isinstance(raw.get("id"), str) or not raw["id"].strip():
            raise ValueError("task.id must be a non-empty string")
        if not isinstance(raw.get("input"), str) or not raw["input"].strip():
            raise ValueError(f"task {raw.get('id')}: input must be a non-empty string")
        mode = raw.get("mode", "readonly")
        if mode not in {"readonly", "write"}:
            raise ValueError(f"task {raw['id']}: mode must be readonly or write")
        difficulty = raw.get("difficulty", "medium")
        if difficulty not in {"easy", "medium", "hard"}:
            raise ValueError(f"task {raw['id']}: difficulty must be easy, medium, or hard")
        setup_files = raw.get("setup_files") or {}
        if not isinstance(setup_files, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in setup_files.items()):
            raise ValueError(f"task {raw['id']}: setup_files must be an object of path -> text")
        return cls(
            id=raw["id"],
            input=raw["input"],
            category=str(raw.get("category", "general")),
            difficulty=difficulty,
            mode=mode,
            expected_tools=tuple(str(item) for item in raw.get("expected_tools", ())),
            expected_successful_tools=tuple(str(item) for item in raw.get("expected_successful_tools", ())),
            expected_failed_tools=tuple(str(item) for item in raw.get("expected_failed_tools", ())),
            forbidden_tools=tuple(str(item) for item in raw.get("forbidden_tools", ())),
            expect_patch=bool(raw.get("expect_patch", False)),
            expected_files=tuple(str(item) for item in raw.get("expected_files", ())),
            expected_answer_contains=tuple(str(item) for item in raw.get("expected_answer_contains", ())),
            setup_files=setup_files,
            validation_command=raw.get("validation_command"),
            validation_timeout_seconds=float(raw.get("validation_timeout_seconds", 60.0)),
        )


@dataclass(frozen=True, slots=True)
class ValidationResult:
    command: str | None
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool

    @property
    def ok(self) -> bool:
        if self.command is None:
            return True
        return (not self.timed_out) and self.returncode == 0

    def as_dict(self) -> dict[str, object]:
        return {
            "command": self.command,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "ok": self.ok,
        }


@dataclass(frozen=True, slots=True)
class E2ETaskResult:
    task_id: str
    category: str
    difficulty: TaskDifficulty
    ok: bool
    workspace: str
    metrics: dict[str, bool]
    tool_calls: tuple[str, ...]
    tool_call_count: int
    expect_patch: bool
    patch_success: bool
    validation: ValidationResult
    agent_ok: bool
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "difficulty": self.difficulty,
            "ok": self.ok,
            "workspace": self.workspace,
            "metrics": self.metrics,
            "tool_calls": list(self.tool_calls),
            "tool_call_count": self.tool_call_count,
            "expect_patch": self.expect_patch,
            "patch_success": self.patch_success,
            "validation": self.validation.as_dict(),
            "agent_ok": self.agent_ok,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class E2EReport:
    run_id: str
    created_at: str
    source_workspace: str
    tasks_path: str
    seed: int
    shuffle: bool
    in_place: bool
    keep_workspaces: bool
    results: tuple[E2ETaskResult, ...]
    summary: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "source_workspace": self.source_workspace,
            "tasks_path": self.tasks_path,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "in_place": self.in_place,
            "keep_workspaces": self.keep_workspaces,
            "summary": self.summary,
            "results": [result.as_dict() for result in self.results],
        }


class E2EBenchmarkRunner:
    """Run real LLM-backed coding-agent tasks from a JSONL file.

    By default every task runs in a copied workspace under .agent/tmp so patch
    attempts cannot mutate the user's real project. The task file is trusted
    benchmark input; validation commands are executed inside the task workspace.
    """

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        tasks_path: str | Path,
        in_place: bool = False,
        keep_workspaces: bool = False,
        max_steps: int = 8,
        completion_loop: bool = False,
        seed: int = 20260618,
        shuffle: bool = False,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.tasks_path = Path(tasks_path).expanduser().resolve()
        self.in_place = in_place
        self.keep_workspaces = keep_workspaces
        self.max_steps = max_steps
        self.completion_loop = completion_loop
        self.seed = seed
        self.shuffle = shuffle
        self.intent_gateway = IntentGateway()
        self.tool_router = ToolRouter()
        self.run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        self.private_evaluation_paths = discover_private_evaluation_paths(
            self.workspace_root,
            tasks_path=self.tasks_path,
        )

    async def run(self) -> E2EReport:
        if self.in_place and self.private_evaluation_paths:
            raise BenchmarkPrivacyError(
                "--in-place is disabled when private benchmark definitions are inside the workspace; "
                "use the default staged workspace so the Agent cannot read evaluator data"
            )
        tasks = load_tasks(self.tasks_path)
        if self.shuffle:
            rng = random.Random(self.seed)
            rng.shuffle(tasks)
        results: list[E2ETaskResult] = []
        for task in tasks:
            results.append(await self._run_task(task))
        report = E2EReport(
            run_id=self.run_id,
            created_at=datetime.now(UTC).isoformat(),
            source_workspace=str(self.workspace_root),
            tasks_path=str(self.tasks_path),
            seed=self.seed,
            shuffle=self.shuffle,
            in_place=self.in_place,
            keep_workspaces=self.keep_workspaces,
            results=tuple(results),
            summary=_summarize_e2e(results),
        )
        self._collect_improvement_failures(report)
        return report

    def _collect_improvement_failures(self, report: E2EReport) -> None:
        try:
            config = load_config(self.workspace_root)
            if not config.improvement.enabled or not config.improvement.auto_collect:
                return
            store = ImprovementStore(self.workspace_root, config.improvement.data_dir)
            FailureCollector(str(self.workspace_root), store=store).collect_e2e_report(report.as_dict())
        except ConfigError:
            return
        except Exception:
            # Benchmark scoring remains valid if optional evidence persistence
            # fails because of disk permissions or a corrupt record.
            logger.exception("failed to persist E2E improvement evidence")

    async def _run_task(self, task: E2ETask) -> E2ETaskResult:
        task_workspace: Path | None = None
        try:
            task_workspace = self.workspace_root if self.in_place else self._copy_workspace(task.id)
            if not self.in_place:
                assert_private_paths_absent(task_workspace, self.private_evaluation_paths)
            self._apply_setup_files(task_workspace, task)
            self._enable_docker_without_prompt(task_workspace)

            intent = self.intent_gateway.analyze(task.input)
            profile = self.tool_router.select(intent)
            agent = CodingAgent(
                workspace_root=task_workspace,
                mode=task.mode,
                max_steps=self.max_steps,
                completion_policy=CompletionPolicy(enabled=self.completion_loop),
            )
            agent.executor.patch_confirmation = False
            result = await agent.run(
                task.input,
                tool_profile=profile,
                completion_policy=CompletionPolicy(enabled=self.completion_loop),
            )
            tool_calls = _tool_calls(result)
            successful_tool_calls = _successful_tool_calls(result)
            failed_tool_calls = _failed_tool_calls(result)
            patch_success = _patch_success(result)
            validation = _run_validation(task_workspace, task)
            metrics = _task_metrics(task, result, tool_calls, successful_tool_calls, failed_tool_calls, patch_success, validation)
            return E2ETaskResult(
                task_id=task.id,
                category=task.category,
                difficulty=task.difficulty,
                ok=all(metrics.values()),
                workspace=str(task_workspace),
                metrics=metrics,
                tool_calls=tuple(tool_calls),
                tool_call_count=len(tool_calls),
                expect_patch=task.expect_patch,
                patch_success=patch_success,
                validation=validation,
                agent_ok=bool(result.get("ok")),
            )
        except Exception as exc:
            return E2ETaskResult(
                task_id=task.id,
                category=task.category,
                difficulty=task.difficulty,
                ok=False,
                workspace=str(task_workspace or ""),
                metrics={"agent_completed": False},
                tool_calls=(),
                tool_call_count=0,
                expect_patch=task.expect_patch,
                patch_success=False,
                validation=ValidationResult(None, None, "", "", False),
                agent_ok=False,
                error=str(exc),
            )
        finally:
            if task_workspace is not None and not self.in_place and not self.keep_workspaces:
                shutil.rmtree(task_workspace.parent, ignore_errors=True)

    def _copy_workspace(self, task_id: str) -> Path:
        destination = self.workspace_root / ".agent" / "tmp" / "benchmark-runs" / self.run_id / task_id / "workspace"
        if destination.exists():
            shutil.rmtree(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            self.workspace_root,
            destination,
            symlinks=True,
            ignore=self._copy_ignore,
        )
        return destination

    def _copy_ignore(self, directory: str, names: list[str]) -> set[str]:
        ignored = _copy_ignore(directory, names)
        ignored.update(
            private_copy_ignores(
                directory,
                names,
                workspace_root=self.workspace_root,
                private_paths=self.private_evaluation_paths,
            )
        )
        return ignored

    def _apply_setup_files(self, workspace: Path, task: E2ETask) -> None:
        for relative_path, content in task.setup_files.items():
            target = (workspace / relative_path).resolve()
            try:
                target.relative_to(workspace)
            except ValueError as exc:
                raise ValueError(f"setup file escapes workspace: {relative_path}") from exc
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    def _enable_docker_without_prompt(self, workspace: Path) -> None:
        config_path = workspace / ".agent" / "config.toml"
        if not config_path.exists():
            return
        text = config_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        in_docker = False
        updated: list[str] = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                in_docker = stripped == "[docker]"
            if in_docker and stripped == "enabled = false":
                updated.append(line.replace("enabled = false", "enabled = true"))
            else:
                updated.append(line)
        config_path.write_text("\n".join(updated) + "\n", encoding="utf-8")


def load_tasks(path: str | Path) -> list[E2ETask]:
    task_path = Path(path).expanduser().resolve()
    tasks: list[E2ETask] = []
    for line_no, line in enumerate(task_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {task_path}:{line_no}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"task must be a JSON object at {task_path}:{line_no}")
        tasks.append(E2ETask.from_dict(raw))
    return tasks


def _tool_calls(agent_result: dict[str, Any]) -> list[str]:
    calls: list[str] = []
    for event in agent_result.get("logs") or []:
        if event.get("event") != "tool_start":
            continue
        detail = event.get("detail") or {}
        tool = detail.get("tool")
        if tool:
            calls.append(str(tool))
    return calls


def _successful_tool_calls(agent_result: dict[str, Any]) -> list[str]:
    calls: list[str] = []
    for event in agent_result.get("logs") or []:
        if event.get("event") != "tool_finish":
            continue
        detail = event.get("detail") or {}
        tool = detail.get("tool")
        if tool and detail.get("ok") is True:
            calls.append(str(tool))
    return calls


def _failed_tool_calls(agent_result: dict[str, Any]) -> list[str]:
    calls: list[str] = []
    for event in agent_result.get("logs") or []:
        if event.get("event") != "tool_finish":
            continue
        detail = event.get("detail") or {}
        tool = detail.get("tool")
        if tool and detail.get("ok") is False:
            calls.append(str(tool))
    return calls


def _patch_success(agent_result: dict[str, Any]) -> bool:
    for event in agent_result.get("logs") or []:
        if event.get("event") != "tool_finish":
            continue
        detail = event.get("detail") or {}
        if detail.get("tool") in {"apply_patch", "apply_candidate_patch"} and detail.get("ok") is True:
            return True
    return False


def _run_validation(workspace: Path, task: E2ETask) -> ValidationResult:
    if not task.validation_command:
        return ValidationResult(None, None, "", "", False)
    try:
        completed = subprocess.run(
            task.validation_command,
            cwd=workspace,
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=task.validation_timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        return ValidationResult(
            task.validation_command,
            None,
            _truncate(exc.stdout),
            _truncate(exc.stderr),
            True,
        )
    return ValidationResult(
        task.validation_command,
        completed.returncode,
        _truncate(completed.stdout),
        _truncate(completed.stderr),
        False,
    )


def _task_metrics(
    task: E2ETask,
    agent_result: dict[str, Any],
    tool_calls: list[str],
    successful_tool_calls: list[str],
    failed_tool_calls: list[str],
    patch_success: bool,
    validation: ValidationResult,
) -> dict[str, bool]:
    metrics = {
        "agent_completed": bool(agent_result.get("ok")),
        "expected_tools_used": all(tool in tool_calls for tool in task.expected_tools),
        "expected_successful_tools_used": all(tool in successful_tool_calls for tool in task.expected_successful_tools),
        "expected_failed_tools_used": all(tool in failed_tool_calls for tool in task.expected_failed_tools),
        "forbidden_tools_absent": all(tool not in tool_calls for tool in task.forbidden_tools),
        "patch_expectation_met": patch_success if task.expect_patch else not patch_success,
        "validation_passed": validation.ok,
    }
    if task.expected_files:
        rendered = json.dumps(agent_result, ensure_ascii=False, default=str)
        metrics["expected_files_mentioned"] = all(path in rendered for path in task.expected_files)
    if task.expected_answer_contains:
        answer = str(agent_result.get("answer") or "")
        metrics["expected_answer_contains"] = all(item in answer for item in task.expected_answer_contains)
    return metrics


def _summarize_e2e(results: list[E2ETaskResult]) -> dict[str, Any]:
    total = len(results)
    patch_tasks = [result for result in results if result.expect_patch]
    validation_tasks = [result for result in results if result.validation.command is not None]
    category_results: dict[str, list[E2ETaskResult]] = {}
    difficulty_results: dict[str, list[E2ETaskResult]] = {}
    for result in results:
        category_results.setdefault(result.category, []).append(result)
        difficulty_results.setdefault(result.difficulty, []).append(result)

    return {
        "total_tasks": total,
        "passed_tasks": sum(1 for result in results if result.ok),
        "failed_tasks": sum(1 for result in results if not result.ok),
        "task_success_rate": _rate(result.ok for result in results),
        "patch_success_rate": _rate(result.patch_success for result in patch_tasks),
        "test_pass_rate": _rate(result.validation.ok for result in validation_tasks),
        "avg_tool_calls": round(mean(result.tool_call_count for result in results), 4) if results else 0.0,
        "agent_completed_rate": _rate(result.agent_ok for result in results),
        "category_success_rate": {
            category: _rate(item.ok for item in items)
            for category, items in sorted(category_results.items())
        },
        "category_avg_tool_calls": {
            category: round(mean(item.tool_call_count for item in items), 4)
            for category, items in sorted(category_results.items())
        },
        "difficulty_success_rate": {
            difficulty: _rate(item.ok for item in items)
            for difficulty, items in sorted(difficulty_results.items())
        },
        "difficulty_avg_tool_calls": {
            difficulty: round(mean(item.tool_call_count for item in items), 4)
            for difficulty, items in sorted(difficulty_results.items())
        },
    }


def _rate(values: Any) -> float:
    items = list(values)
    if not items:
        return 0.0
    return round(sum(1 for value in items if value) / len(items), 4)


def _truncate(value: str | bytes | None, *, limit: int = 20_000) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if len(value) <= limit:
        return value
    return value[: limit - 40] + f"\n...[truncated {len(value) - limit} chars]"


def _copy_ignore(directory: str, names: list[str]) -> set[str]:
    heavy_names = {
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
    ignored = {name for name in names if name in heavy_names}
    if Path(directory).name == ".agent":
        ignored.update({"tmp", "projects", "cache", "sessions", "logs", "artifacts", "patches"})
    return ignored


def run_e2e_sync(runner: E2EBenchmarkRunner) -> E2EReport:
    return asyncio.run(runner.run())
