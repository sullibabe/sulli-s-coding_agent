from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class FailureAnalysis:
    stage: str
    summary: str
    likely_causes: tuple[str, ...] = field(default_factory=tuple)
    suggested_actions: tuple[str, ...] = field(default_factory=tuple)
    evidence: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "summary": self.summary,
            "likely_causes": list(self.likely_causes),
            "suggested_actions": list(self.suggested_actions),
            "evidence": list(self.evidence),
        }

    def to_message(self) -> str:
        lines = [self.summary]
        if self.likely_causes:
            lines.append("Likely causes: " + "; ".join(self.likely_causes))
        if self.suggested_actions:
            lines.append("Suggested actions: " + "; ".join(self.suggested_actions))
        return "\n".join(lines)


RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(r"(?i)(could not resolve host|temporary failure in name resolution|network is unreachable|connection timed out)"),
        "Network access or DNS resolution failed.",
        "Check Docker network access, proxy settings, and package registry availability.",
    ),
    (
        re.compile(r"(?i)(permission denied|eacces|operation not permitted)"),
        "The command hit a filesystem or process permission problem.",
        "Check whether the container user can write required cache/build directories, or adjust the project command.",
    ),
    (
        re.compile(r"(?i)(no space left on device|disk quota exceeded)"),
        "The environment ran out of disk space.",
        "Clean Docker images/containers/caches or choose a smaller project.",
    ),
    (
        re.compile(r"(?i)(command not found|not recognized|executable file not found)"),
        "A required command is missing from the selected Docker image.",
        "Use a Docker image that contains the required runtime/tooling, or change the generated command.",
    ),
    (
        re.compile(r"(?i)(module not found|cannot find module|ModuleNotFoundError|ImportError)"),
        "Runtime dependencies are missing or installation did not complete.",
        "Re-run dependency installation and check package files such as requirements.txt or package.json.",
    ),
    (
        re.compile(r"(?i)(npm ERR!|yarn error|pnpm .*ERR)"),
        "Node dependency installation or script execution failed.",
        "Inspect package.json scripts and lockfile compatibility; check Node version and registry access.",
    ),
    (
        re.compile(r"(?i)(Could not resolve dependencies|BUILD FAILURE|Failed to execute goal)"),
        "Java/Maven dependency resolution or build failed.",
        "Check Maven repository access, JDK version, and project-specific build requirements.",
    ),
    (
        re.compile(r"(?i)(address already in use|port is already allocated|bind:.*already in use)"),
        "A port is already occupied.",
        "Use --host-port to choose another port or stop the process/container using the current port.",
    ),
    (
        re.compile(r"(?i)(environment variable|missing.*env|KeyError|ImproperlyConfigured|DATABASE_URL|REDIS_HOST|MYSQL)"),
        "Required environment variables or dependent services appear to be missing.",
        "Review env_report.json and configure required services such as database or Redis.",
    ),
)


def analyze_log(stage: str, log_path: str | Path, *, max_chars: int = 80_000) -> FailureAnalysis:
    path = Path(log_path)
    if not path.exists():
        return FailureAnalysis(
            stage=stage,
            summary=f"{stage} failed, but log file was not found: {path}",
            suggested_actions=("Re-run the command and capture logs.",),
        )

    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        text = text[-max_chars:]

    causes: list[str] = []
    actions: list[str] = []
    evidence: list[str] = []
    for pattern, cause, action in RULES:
        match = pattern.search(text)
        if not match:
            continue
        if cause not in causes:
            causes.append(cause)
        if action not in actions:
            actions.append(action)
        evidence.append(_line_around(text, match.start()))

    if not causes:
        causes.append("No known failure pattern matched the log.")
        actions.append("Open the log file and inspect the first error above the final stack trace or non-zero exit.")

    return FailureAnalysis(
        stage=stage,
        summary=f"{stage} failed. Analysis was generated from {path}.",
        likely_causes=tuple(causes),
        suggested_actions=tuple(actions),
        evidence=tuple(dict.fromkeys(item for item in evidence if item)),
    )


def write_analysis(analysis: FailureAnalysis, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(analysis.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _line_around(text: str, index: int) -> str:
    start = text.rfind("\n", 0, index) + 1
    end = text.find("\n", index)
    if end == -1:
        end = len(text)
    return text[start:end].strip()[:500]
