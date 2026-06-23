from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from ...benchmarks import BenchmarkReport, BenchmarkRunner, E2EBenchmarkRunner, E2EReport
from ...benchmarks.runner import RunSuite
from ...config.loader import resolve_workspace

console = Console()
bench_app = typer.Typer(name="bench", help="Run deterministic coding-agent benchmarks.")


@bench_app.command("run")
def run_benchmark_command(
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Workspace root. Defaults to the current directory."),
    ] = Path.cwd(),
    suite: Annotated[
        str,
        typer.Option("--suite", help="Benchmark suite: all, intent, command, or completion."),
    ] = "all",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print raw JSON report."),
    ] = False,
    fail_under: Annotated[
        float,
        typer.Option("--fail-under", help="Fail if overall accuracy is below this value, e.g. 0.95."),
    ] = 0.0,
) -> None:
    """Run deterministic benchmark cases for the harness control layer."""

    if suite not in {"all", "intent", "command", "completion"}:
        console.print("[red]--suite must be one of: all, intent, command, completion[/red]")
        raise typer.Exit(2)
    if fail_under < 0 or fail_under > 1:
        console.print("[red]--fail-under must be between 0 and 1.[/red]")
        raise typer.Exit(2)

    report = BenchmarkRunner(resolve_workspace(workspace)).run(suite=suite)  # type: ignore[arg-type]
    if as_json:
        console.print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2, default=str))
    else:
        _print_report(report)

    accuracy = float(report.summary["overall_accuracy"])
    if accuracy < fail_under:
        console.print(f"[red]Benchmark failed: overall_accuracy={accuracy:.2%} < fail_under={fail_under:.2%}[/red]")
        raise typer.Exit(1)


@bench_app.command("e2e")
def run_e2e_benchmark_command(
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Source workspace root. Defaults to the current directory."),
    ] = Path.cwd(),
    tasks: Annotated[
        Path,
        typer.Option("--tasks", help="JSONL task file."),
    ] = Path("benchmarks/tasks.jsonl"),
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print raw JSON report."),
    ] = False,
    in_place: Annotated[
        bool,
        typer.Option("--in-place", help="Run tasks against the real workspace instead of a temporary copy."),
    ] = False,
    keep_workspaces: Annotated[
        bool,
        typer.Option("--keep-workspaces", help="Keep temporary task workspaces for debugging."),
    ] = False,
    max_steps: Annotated[
        int,
        typer.Option("--max-steps", help="Maximum agent loop steps per task."),
    ] = 8,
    completion_loop: Annotated[
        bool,
        typer.Option("--completion-loop", help="Enable Ralph completion loop during e2e tasks."),
    ] = False,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed recorded in the report and used when --shuffle is enabled."),
    ] = 20260618,
    shuffle: Annotated[
        bool,
        typer.Option("--shuffle", help="Shuffle task order with the configured seed."),
    ] = False,
    report_dir: Annotated[
        Path,
        typer.Option("--report-dir", help="Directory for saved e2e JSON reports."),
    ] = Path("benchmarks/reports"),
    report_file: Annotated[
        Path | None,
        typer.Option("--report-file", help="Exact JSON report path. Defaults to report-dir/e2e-{run_id}.json."),
    ] = None,
    fail_under: Annotated[
        float,
        typer.Option("--fail-under", help="Fail if task_success_rate is below this value, e.g. 0.8."),
    ] = 0.0,
) -> None:
    """Run real LLM-backed Agent tasks from tasks.jsonl."""

    if fail_under < 0 or fail_under > 1:
        console.print("[red]--fail-under must be between 0 and 1.[/red]")
        raise typer.Exit(2)
    if max_steps < 1:
        console.print("[red]--max-steps must be greater than 0.[/red]")
        raise typer.Exit(2)

    workspace_root = resolve_workspace(workspace)
    tasks_path = (workspace_root / tasks).resolve() if not tasks.is_absolute() else tasks.resolve()
    if not tasks_path.exists():
        console.print(f"[red]tasks file not found:[/red] {tasks_path}")
        raise typer.Exit(1)

    runner = E2EBenchmarkRunner(
        workspace_root,
        tasks_path=tasks_path,
        in_place=in_place,
        keep_workspaces=keep_workspaces,
        max_steps=max_steps,
        completion_loop=completion_loop,
        seed=seed,
        shuffle=shuffle,
    )
    report = asyncio.run(runner.run())
    saved_report = _save_e2e_report(
        report,
        workspace_root=workspace_root,
        report_dir=report_dir,
        report_file=report_file,
    )
    if as_json:
        console.print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2, default=str))
    else:
        _print_e2e_report(report, saved_report=saved_report)

    success_rate = float(report.summary["task_success_rate"])
    if success_rate < fail_under:
        console.print(f"[red]E2E benchmark failed: task_success_rate={success_rate:.2%} < fail_under={fail_under:.2%}[/red]")
        raise typer.Exit(1)


def _print_report(report: BenchmarkReport) -> None:
    summary = report.summary
    console.print("[bold]Benchmark Summary[/bold]")
    summary_table = Table(show_header=True, header_style="bold")
    summary_table.add_column("Metric")
    summary_table.add_column("Value")
    summary_table.add_row("workspace", report.workspace)
    summary_table.add_row("suite", report.suite)
    summary_table.add_row("total_cases", str(summary["total_cases"]))
    summary_table.add_row("passed_cases", str(summary["passed_cases"]))
    summary_table.add_row("failed_cases", str(summary["failed_cases"]))
    summary_table.add_row("overall_accuracy", _percent(summary["overall_accuracy"]))
    summary_table.add_row("mean_case_metric_accuracy", _percent(summary["mean_case_metric_accuracy"]))
    console.print(summary_table)

    suite_table = Table(title="Suite Accuracy", show_header=True, header_style="bold")
    suite_table.add_column("Suite")
    suite_table.add_column("Accuracy")
    for name, value in summary["suite_accuracy"].items():
        suite_table.add_row(name, _percent(value))
    console.print(suite_table)

    metric_table = Table(title="Metric Accuracy", show_header=True, header_style="bold")
    metric_table.add_column("Metric")
    metric_table.add_column("Accuracy")
    for name, value in summary["metric_accuracy"].items():
        metric_table.add_row(name, _percent(value))
    console.print(metric_table)

    result_table = Table(title="Cases", show_header=True, header_style="bold")
    result_table.add_column("Suite")
    result_table.add_column("Case")
    result_table.add_column("Status")
    result_table.add_column("Expected")
    result_table.add_column("Actual")
    for result in report.results:
        result_table.add_row(
            result.suite,
            result.case_id,
            "[green]PASS[/green]" if result.ok else "[red]FAIL[/red]",
            _compact(result.expected),
            _compact(result.actual),
        )
    console.print(result_table)


def _print_e2e_report(report: E2EReport, *, saved_report: Path | None = None) -> None:
    summary = report.summary
    console.print("[bold]E2E Benchmark Summary[/bold]")
    summary_table = Table(show_header=True, header_style="bold")
    summary_table.add_column("Metric")
    summary_table.add_column("Value")
    summary_table.add_row("source_workspace", report.source_workspace)
    summary_table.add_row("tasks_path", report.tasks_path)
    summary_table.add_row("run_id", report.run_id)
    summary_table.add_row("seed", str(report.seed))
    summary_table.add_row("shuffle", str(report.shuffle))
    if saved_report is not None:
        summary_table.add_row("report", str(saved_report))
    summary_table.add_row("in_place", str(report.in_place))
    summary_table.add_row("total_tasks", str(summary["total_tasks"]))
    summary_table.add_row("passed_tasks", str(summary["passed_tasks"]))
    summary_table.add_row("failed_tasks", str(summary["failed_tasks"]))
    summary_table.add_row("task_success_rate", _percent(summary["task_success_rate"]))
    summary_table.add_row("patch_success_rate", _percent(summary["patch_success_rate"]))
    summary_table.add_row("test_pass_rate", _percent(summary["test_pass_rate"]))
    summary_table.add_row("agent_completed_rate", _percent(summary["agent_completed_rate"]))
    summary_table.add_row("avg_tool_calls", str(summary["avg_tool_calls"]))
    console.print(summary_table)

    category_table = Table(title="E2E Category Metrics", show_header=True, header_style="bold")
    category_table.add_column("Category")
    category_table.add_column("Success Rate")
    category_table.add_column("Avg Tool Calls")
    for category, value in summary.get("category_success_rate", {}).items():
        avg_calls = summary.get("category_avg_tool_calls", {}).get(category, 0)
        category_table.add_row(category, _percent(value), str(avg_calls))
    console.print(category_table)

    difficulty_table = Table(title="E2E Difficulty Metrics", show_header=True, header_style="bold")
    difficulty_table.add_column("Difficulty")
    difficulty_table.add_column("Success Rate")
    difficulty_table.add_column("Avg Tool Calls")
    for difficulty, value in summary.get("difficulty_success_rate", {}).items():
        avg_calls = summary.get("difficulty_avg_tool_calls", {}).get(difficulty, 0)
        difficulty_table.add_row(difficulty, _percent(value), str(avg_calls))
    console.print(difficulty_table)

    result_table = Table(title="E2E Tasks", show_header=True, header_style="bold")
    result_table.add_column("Category")
    result_table.add_column("Difficulty")
    result_table.add_column("Task")
    result_table.add_column("Status")
    result_table.add_column("Tools")
    result_table.add_column("Patch")
    result_table.add_column("Validation")
    result_table.add_column("Workspace")
    result_table.add_column("Error")
    for result in report.results:
        result_table.add_row(
            result.category,
            result.difficulty,
            result.task_id,
            "[green]PASS[/green]" if result.ok else "[red]FAIL[/red]",
            ", ".join(result.tool_calls),
            "yes" if result.patch_success else "no",
            "pass" if result.validation.ok else "fail",
            result.workspace,
            result.error or "",
        )
    console.print(result_table)


def _save_e2e_report(
    report: E2EReport,
    *,
    workspace_root: Path,
    report_dir: Path,
    report_file: Path | None,
) -> Path:
    target = report_file
    if target is None:
        target_dir = report_dir if report_dir.is_absolute() else workspace_root / report_dir
        target = target_dir / f"e2e-{report.run_id}.json"
    elif not target.is_absolute():
        target = workspace_root / target

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report.as_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return target


def _percent(value: object) -> str:
    return f"{float(value):.2%}"


def _compact(value: object, *, limit: int = 120) -> str:
    rendered = json.dumps(value, ensure_ascii=False, default=str)
    if len(rendered) <= limit:
        return rendered
    return rendered[: limit - 15] + "...[truncated]"
