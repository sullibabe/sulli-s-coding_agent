from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from ..utils.diff import apply_patch_set, create_patch_set
from .models import VerificationResult
from .store import ImprovementStore


class CandidateVerifier:
    """Verify a candidate in a disposable full-workspace copy.

    The candidate never runs against the live source tree. The verifier compiles
    the copy, runs unit tests, and compares deterministic harness accuracy with
    the current baseline. Logs are bounded before they enter proposal metadata.
    """

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        store: ImprovementStore | None = None,
        timeout_seconds: float = 600.0,
        max_output_chars: int = 20_000,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.store = store or ImprovementStore(self.workspace_root)
        self.timeout_seconds = timeout_seconds
        self.max_output_chars = max_output_chars

    def verify(self, changes: dict[str, str | None]) -> VerificationResult:
        self.store.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="candidate-", dir=self.store.root) as temp_name:
            candidate_root = Path(temp_name) / "workspace"
            shutil.copytree(self.workspace_root, candidate_root, ignore=_copy_ignore)
            patch_set = create_patch_set(changes, workspace_root=candidate_root)
            apply_patch_set(patch_set, require_confirmation=False, show_diff=False)

            baseline = self._benchmark(self.workspace_root)
            candidate = self._benchmark(candidate_root)
            compile_result = self._run(
                [sys.executable, "-B", "-m", "compileall", "-q", "src", "tests"],
                cwd=candidate_root,
            )
            test_result = self._run(
                [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
                cwd=candidate_root,
            )

        benchmark_ok = candidate["ok"] and candidate["accuracy"] >= baseline["accuracy"]
        ok = compile_result["returncode"] == 0 and test_result["returncode"] == 0 and benchmark_ok
        reason = None
        if not ok:
            if compile_result["returncode"] != 0:
                reason = "candidate compilation failed"
            elif test_result["returncode"] != 0:
                reason = "candidate unit tests failed"
            else:
                reason = "deterministic harness benchmark regressed"
        return VerificationResult(
            ok=ok,
            compile_ok=compile_result["returncode"] == 0,
            unit_tests_ok=test_result["returncode"] == 0,
            deterministic_benchmark_ok=benchmark_ok,
            baseline_accuracy=baseline["accuracy"],
            candidate_accuracy=candidate["accuracy"],
            commands=[baseline["command"], candidate["command"], compile_result, test_result],
            reason=reason,
        )

    def _benchmark(self, cwd: Path) -> dict[str, Any]:
        script = (
            "import json; "
            "from pathlib import Path; "
            "from coding_agent.benchmarks.runner import BenchmarkRunner; "
            "print(json.dumps(BenchmarkRunner(Path.cwd()).run('all').as_dict()))"
        )
        result = self._run([sys.executable, "-B", "-c", script], cwd=cwd)
        accuracy = 0.0
        parsed = False
        if result["returncode"] == 0:
            try:
                accuracy = float(json.loads(result["stdout"])["summary"]["overall_accuracy"])
                parsed = True
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                pass
        return {
            "ok": parsed,
            "accuracy": accuracy,
            "command": {**result, "kind": "deterministic_benchmark"},
        }

    def _run(self, command: list[str], *, cwd: Path) -> dict[str, Any]:
        env = os.environ.copy()
        src_path = str(cwd / "src")
        env["PYTHONPATH"] = src_path + os.pathsep + env.get("PYTHONPATH", "")
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
            start_new_session=os.name != "nt",
        )
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=self.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_tree(process)
            stdout, stderr = process.communicate()
        return {
            "argv": command,
            "returncode": process.returncode if not timed_out else 124,
            "timed_out": timed_out,
            "stdout": _truncate(stdout, self.max_output_chars),
            "stderr": _truncate(stderr, self.max_output_chars),
        }


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        os.killpg(process.pid, signal.SIGKILL)


def _copy_ignore(_: str, names: list[str]) -> set[str]:
    return {
        name
        for name in names
        if name
        in {
            ".agent",
            ".git",
            ".conda",
            ".venv",
            "venv",
            "node_modules",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "dist",
            "build",
        }
    }


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 40] + f"\n...[truncated {len(value) - limit} chars]"

