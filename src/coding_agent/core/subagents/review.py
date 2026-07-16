from __future__ import annotations

import asyncio
import re
from pathlib import Path

from rich.console import Console

from ...models.qwen import QwenClient
from ...sandbox.command_guard import CommandGuard, CommandGuardError
from ...sandbox.patch_workspace import PatchValidationError, PatchWorkspaceVerifier
from ...utils.diff import PatchSet
from .runtime import StructuredSubagent
from .schemas import (
    FailureDiagnosis,
    SecurityFinding,
    SecurityReview,
    SubagentTrace,
    ValidationReport,
)

DIAGNOSIS_PROMPT = """You are a test failure diagnosis subagent.
Analyze only the bounded command result supplied by the parent. Identify the first
actionable error rather than repeating all logs. Do not call tools and do not propose
unrelated refactors. Return JSON only with keys: stage, root_cause, first_error,
likely_locations, retryable, suggested_action.
"""

SECURITY_PROMPT = """You are a read-only patch security review subagent.
Review the candidate unified diff and validation commands. Look for workspace escape,
Docker socket access, network escalation, privilege escalation, secret access, remote
download-and-execute, destructive commands, and tests weakened to conceal a defect.
You provide evidence only and never grant execution or write authorization.
Return JSON only with keys: verdict, findings, summary, authorization_granted.
verdict is allow, review, or block. Each finding has severity, category, description,
evidence, blocking. authorization_granted must always be false.
"""


class ValidationSubagent:
    def __init__(
        self,
        qwen: QwenClient,
        workspace_root: str | Path,
        *,
        console: Console | None = None,
        max_steps: int = 3,
        max_output_chars: int = 20_000,
    ) -> None:
        self.qwen = qwen
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.console = console
        self.max_steps = max_steps
        self.max_output_chars = max_output_chars

    async def run(
        self,
        patch_set: PatchSet,
        *,
        commands: list[str],
        timeout_seconds: float,
    ) -> tuple[ValidationReport, SubagentTrace]:
        runtime = StructuredSubagent(
            role="validator",
            qwen=self.qwen,
            workspace_root=self.workspace_root,
            system_prompt=DIAGNOSIS_PROMPT,
            result_type=FailureDiagnosis,
            max_steps=self.max_steps,
            allow_read_tools=False,
        )
        try:
            validation = await asyncio.to_thread(
                PatchWorkspaceVerifier(
                    self.workspace_root,
                    console=self.console,
                    max_output_chars=self.max_output_chars,
                ).validate_patch,
                patch_set,
                validation_commands=commands or None,
                validation_timeout_seconds=timeout_seconds,
            )
        except PatchValidationError as exc:
            report = ValidationReport(
                ok=False,
                commands=commands,
                diagnosis=_fallback_diagnosis("patch_preflight", str(exc)),
            )
            return report, SubagentTrace(
                agent_id=runtime.agent_id,
                role="validator",
                status="destroyed",
                error=str(exc),
            )

        report = ValidationReport(
            ok=validation.ok,
            skipped=validation.skipped,
            skip_reason=validation.skip_reason,
            commands=list(validation.commands),
            command_results=[result.as_dict() for result in validation.results],
            workspace_mutations=list(validation.workspace_mutations),
        )
        if validation.ok:
            return report, SubagentTrace(
                agent_id=runtime.agent_id,
                role="validator",
                status="destroyed",
            )

        failed = next(
            (result for result in validation.results if result.timed_out or result.returncode != 0),
            None,
        )
        payload = {
            "stage": "docker_validation",
            "commands": list(validation.commands),
            "failed_result": failed.as_dict() if failed else {},
            "changed_paths": patch_set.paths(),
            "workspace_mutations": list(validation.workspace_mutations),
        }
        try:
            diagnosis, trace = await runtime.run(payload)
        except Exception as exc:
            diagnosis = _fallback_diagnosis(
                "docker_validation",
                _first_error(failed.stderr if failed else "", failed.stdout if failed else ""),
            )
            trace = SubagentTrace(
                agent_id=runtime.agent_id,
                role="validator",
                status="destroyed",
                error=str(exc),
            )
        return report.model_copy(update={"diagnosis": diagnosis}), trace


class SecurityReviewSubagent:
    def __init__(
        self,
        qwen: QwenClient,
        workspace_root: str | Path,
        *,
        max_steps: int = 3,
        max_diff_chars: int = 30_000,
    ) -> None:
        self.qwen = qwen
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.max_steps = max_steps
        self.max_diff_chars = max_diff_chars

    async def run(
        self,
        patch_set: PatchSet,
        *,
        validation_commands: list[str],
    ) -> tuple[SecurityReview, SubagentTrace]:
        static_findings = self._static_findings(patch_set, validation_commands)
        runtime = StructuredSubagent(
            role="security",
            qwen=self.qwen,
            workspace_root=self.workspace_root,
            system_prompt=SECURITY_PROMPT,
            result_type=SecurityReview,
            max_steps=self.max_steps,
            allow_read_tools=False,
        )
        diff = patch_set.unified_diff()
        try:
            model_review, trace = await runtime.run(
                {
                    "changed_paths": patch_set.paths(),
                    "validation_commands": validation_commands,
                    "unified_diff": diff[: self.max_diff_chars],
                    "diff_truncated": len(diff) > self.max_diff_chars,
                    "static_findings": [item.model_dump(mode="json") for item in static_findings],
                }
            )
            model_findings = list(model_review.findings)
            if model_review.verdict == "block" and not any(item.blocking for item in model_findings):
                model_findings.append(
                    SecurityFinding(
                        severity="high",
                        category="model_review",
                        description="The independent security reviewer returned a blocking verdict.",
                        blocking=True,
                    )
                )
            elif model_review.verdict == "review" and not model_findings:
                model_findings.append(
                    SecurityFinding(
                        severity="medium",
                        category="model_review",
                        description="The independent security reviewer requested manual review.",
                    )
                )
            # Deterministic findings are added last so model output can never
            # replace a matching hard-rule finding with a weaker severity.
            findings = _dedupe_findings([*model_findings, *static_findings])
        except Exception as exc:
            findings = [
                *static_findings,
                SecurityFinding(
                    severity="medium",
                    category="review_unavailable",
                    description="LLM security review failed; static checks still ran.",
                    evidence=str(exc),
                ),
            ]
            trace = SubagentTrace(
                agent_id=runtime.agent_id,
                role="security",
                status="destroyed",
                error=str(exc),
            )

        verdict = _verdict(findings)
        return SecurityReview(
            verdict=verdict,
            findings=findings,
            summary=(
                "Candidate is blocked by deterministic safety policy."
                if verdict == "block"
                else "Candidate requires explicit parent/user review."
                if verdict == "review"
                else "No blocking issue was found; parent authorization is still required."
            ),
            authorization_granted=False,
        ), trace

    def _static_findings(self, patch_set: PatchSet, commands: list[str]) -> list[SecurityFinding]:
        findings: list[SecurityFinding] = []
        guard = CommandGuard(self.workspace_root)
        for command in commands:
            try:
                risk = guard.validate(command)
            except (CommandGuardError, OSError) as exc:
                findings.append(
                    SecurityFinding(
                        severity="critical",
                        category="validation_command",
                        description="Validation command failed workspace safety checks.",
                        evidence=f"{command}: {exc}",
                        blocking=True,
                    )
                )
                continue
            if risk.forbidden or risk.risk_level == "high":
                findings.append(
                    SecurityFinding(
                        severity="critical" if risk.forbidden else "high",
                        category="validation_command",
                        description="Validation commands may not perform forbidden or high-risk mutations.",
                        evidence=f"{command}: {', '.join(risk.reasons)}",
                        blocking=True,
                    )
                )

        executable_patches = [
            file_patch
            for file_patch in patch_set.files
            if Path(file_patch.path).suffix.lower() not in {".md", ".rst", ".txt"}
        ]
        added = "\n".join(
            line[1:]
            for file_patch in executable_patches
            for line in file_patch.diff.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
        blocking_patterns = (
            (r"(?i)docker\.sock|/var/run/docker", "docker_socket", "Patch references the host Docker socket."),
            (r"(?i)(curl|wget).{0,300}\|.{0,100}(sh|bash|python|iex)", "remote_execution", "Patch downloads and executes remote content."),
            (r"(?i)--network[= ]host|network\s*=\s*[\"']?(host|bridge)", "network_escalation", "Patch weakens the default no-network policy."),
            (r"(?i)privileged\s*[:=]\s*true|--privileged", "privilege_escalation", "Patch enables privileged container execution."),
        )
        for pattern, category, description in blocking_patterns:
            match = re.search(pattern, added)
            if match:
                findings.append(
                    SecurityFinding(
                        severity="critical",
                        category=category,
                        description=description,
                        evidence=match.group(0)[:240],
                        blocking=True,
                    )
                )

        changed_tests = [path for path in patch_set.paths() if _is_test_path(path)]
        changed_product = [path for path in patch_set.paths() if not _is_test_path(path)]
        if changed_tests and not changed_product:
            findings.append(
                SecurityFinding(
                    severity="high",
                    category="tests_only_change",
                    description="The candidate changes tests without changing product code.",
                    evidence=", ".join(changed_tests),
                )
            )
        test_added = "\n".join(
            line[1:]
            for file_patch in patch_set.files
            if _is_test_path(file_patch.path)
            for line in file_patch.diff.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
        if re.search(r"(?i)(pytest\.mark\.(skip|xfail)|assert\s+true|unittest\.skip)", test_added):
            findings.append(
                SecurityFinding(
                    severity="high",
                    category="test_weakening",
                    description="The patch may disable or trivially satisfy a test.",
                    evidence="skip/xfail/trivial assertion added",
                )
            )
        return findings


def _fallback_diagnosis(stage: str, error: str) -> FailureDiagnosis:
    return FailureDiagnosis(
        stage=stage,
        root_cause=error or "validation failed without a diagnostic message",
        first_error=error or "unknown validation error",
        retryable=True,
        suggested_action="Inspect the first failing command and update only the assigned implementation files.",
    )


def _first_error(stderr: str, stdout: str) -> str:
    lines = [line.strip() for line in (stderr + "\n" + stdout).splitlines() if line.strip()]
    for line in lines:
        if re.search(r"(?i)(error|failed|exception|traceback|cannot|not found)", line):
            return line[:1_000]
    return (lines[0] if lines else "validation command failed without output")[:1_000]


def _is_test_path(path: str) -> bool:
    normalized = path.replace("\\", "/").lower()
    return normalized.startswith("tests/") or "/tests/" in normalized or normalized.endswith("_test.py")


def _dedupe_findings(findings: list[SecurityFinding]) -> list[SecurityFinding]:
    unique: dict[tuple[str, str, str], SecurityFinding] = {}
    for finding in findings:
        unique[(finding.category, finding.description, finding.evidence)] = finding
    return list(unique.values())


def _verdict(findings: list[SecurityFinding]) -> str:
    if any(finding.blocking for finding in findings):
        return "block"
    if any(finding.severity in {"medium", "high", "critical"} for finding in findings):
        return "review"
    return "allow"
