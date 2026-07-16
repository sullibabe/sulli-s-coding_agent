from __future__ import annotations

import json
import copy
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from typing import Any

from coding_agent.config.loader import AgentConfig, SubagentsConfig, render_toml
from coding_agent.core.agent_loop import CodingAgent
from coding_agent.core.subagents.orchestrator import SubagentOrchestrator, merge_impact_results
from coding_agent.core.subagents.review import SecurityReviewSubagent
from coding_agent.core.subagents.runtime import ExplorerSubagent
from coding_agent.core.subagents.schemas import (
    FailureDiagnosis,
    ImpactAnalysisResult,
    ImplementationDraft,
    ProposedFileChange,
    SecurityReview,
    ValidationReport,
    WorkAssignment,
)
from coding_agent.core.tool_router import ToolProfile
from coding_agent.sandbox.patch_workspace import PatchValidationError, PatchWorkspaceVerifier
from coding_agent.sandbox.fs_guard import FilesystemGuard, FilesystemGuardError
from coding_agent.sandbox.rollback import RollbackManager, SnapshotError
from coding_agent.utils.diff import apply_patch_set, create_patch_set


class ScriptedQwen:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.messages = list(messages)
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(copy.deepcopy(kwargs))
        if not self.messages:
            raise AssertionError("ScriptedQwen response queue is empty")
        message = self.messages.pop(0)
        return {"choices": [{"message": message}]}


class SubagentConfigTests(unittest.TestCase):
    def test_old_config_payload_gets_subagent_defaults(self) -> None:
        config = AgentConfig.model_validate(
            {
                "workspace": {"root": "."},
                "database": {},
            }
        )

        self.assertTrue(config.subagents.enabled)
        self.assertEqual(config.subagents.max_parallel, 4)
        self.assertIn("[subagents]", render_toml(config))

    def test_subagent_bounds_are_validated(self) -> None:
        with self.assertRaises(ValueError):
            SubagentsConfig(max_parallel=0)


class SubagentScopeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "a.py").write_text("A = 1\n", encoding="utf-8")
        (self.root / "b.py").write_text("B = 1\n", encoding="utf-8")
        (self.root / "c.py").write_text("C = 1\n", encoding="utf-8")
        self.orchestrator = SubagentOrchestrator(
            qwen=ScriptedQwen([]),  # type: ignore[arg-type]
            workspace_root=self.root,
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_overlapping_write_sets_are_coalesced(self) -> None:
        assignments = [
            WorkAssignment(name="one", objective="change a", allowed_files=["a.py", "b.py"]),
            WorkAssignment(name="two", objective="change b", allowed_files=["b.py", "c.py"]),
        ]

        result = self.orchestrator._normalize_and_coalesce_assignments(assignments)

        self.assertEqual(len(result), 1)
        self.assertEqual(set(result[0].allowed_files), {"a.py", "b.py", "c.py"})

    def test_implementer_cannot_escape_allowed_files(self) -> None:
        assignment = WorkAssignment(name="one", objective="change a", allowed_files=["a.py"])
        draft = ImplementationDraft(
            summary="bad scope",
            changes=[ProposedFileChange(path="b.py", content="B = 2\n")],
        )

        with self.assertRaisesRegex(RuntimeError, "outside allowed_files"):
            self.orchestrator._validate_draft_scope(assignment, draft)

    def test_impact_results_are_merged(self) -> None:
        merged = merge_impact_results(
            [
                ImpactAnalysisResult(api_changes=["API"], tests_to_run=["python -m unittest"]),
                ImpactAnalysisResult(config_changes=["config"], tests_to_run=["python -m unittest"]),
            ]
        )

        self.assertEqual(merged.api_changes, ["API"])
        self.assertEqual(merged.config_changes, ["config"])
        self.assertEqual(merged.tests_to_run, ["python -m unittest"])


class EphemeralRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_validation_is_returned_for_one_bounded_rework(self) -> None:
        class ReworkOrchestrator(SubagentOrchestrator):
            review_count = 0

            async def _review_candidate(self, patch_set: Any, commands: list[str]) -> Any:
                self.review_count += 1
                security = SecurityReview(
                    verdict="allow",
                    summary="static review passed",
                    authorization_granted=False,
                )
                if self.review_count == 1:
                    return (
                        security,
                        ValidationReport(
                            ok=False,
                            commands=commands,
                            diagnosis=FailureDiagnosis(
                                stage="compile",
                                root_cause="VALUE must be 3",
                                first_error="expected 3",
                                retryable=True,
                                suggested_action="set VALUE to 3",
                            ),
                        ),
                        [],
                    )
                return security, ValidationReport(ok=True, commands=commands), []

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
            exploration = {
                "relevant_files": ["app.py"],
                "symbol_definitions": [],
                "call_sites": [],
                "entry_points": [],
                "tests": [],
                "impacted_modules": ["app"],
                "uncertainties": [],
            }
            impact = {
                "api_changes": [], "config_changes": [], "database_changes": [],
                "database_migration_required": False, "cli_changes": [],
                "service_changes": [], "storage_changes": [], "affected_callers": [],
                "regression_risks": [], "tests_to_run": [],
                "workstreams": [{
                    "name": "app", "objective": "update app", "allowed_files": ["app.py"],
                    "context_files": [], "validation_commands": [],
                }],
                "uncertainties": [],
            }
            initial = {
                "summary": "first attempt",
                "changes": [{"path": "app.py", "content": "VALUE = 2\n"}],
                "tests_to_run": [], "assumptions": [], "blocked_reason": None,
            }
            revised = {
                "summary": "fixed from diagnosis",
                "changes": [{"path": "app.py", "content": "VALUE = 3\n"}],
                "tests_to_run": [], "assumptions": [], "blocked_reason": None,
            }
            responses = [exploration, impact, impact, impact, impact, initial, revised]
            qwen = ScriptedQwen([
                {"role": "assistant", "content": json.dumps(response), "tool_calls": []}
                for response in responses
            ])

            candidate = await ReworkOrchestrator(
                qwen=qwen,  # type: ignore[arg-type]
                workspace_root=root,
                max_rework_rounds=1,
            ).run_change("set VALUE correctly", validation_commands=[])

            self.assertTrue(candidate.ready_to_apply)
            self.assertIn("+VALUE = 3", candidate.patch_set.unified_diff())
            rework_payload = json.loads(qwen.calls[-1]["messages"][1]["content"])
            self.assertEqual(rework_payload["failure_feedback"]["root_cause"], "VALUE must be 3")

    async def test_full_delegation_returns_candidate_without_real_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "app.py"
            target.write_text("VALUE = 1\n", encoding="utf-8")
            context_file = root / "context.py"
            context_file.write_text("FLAG = True\n", encoding="utf-8")
            exploration = {
                "relevant_files": ["app.py", "context.py"],
                "symbol_definitions": [],
                "call_sites": [],
                "entry_points": [],
                "tests": [],
                "impacted_modules": ["app"],
                "uncertainties": [],
            }
            impact = {
                "api_changes": [],
                "config_changes": [],
                "database_changes": [],
                "database_migration_required": False,
                "cli_changes": [],
                "service_changes": ["update app value"],
                "storage_changes": [],
                "affected_callers": [],
                "regression_risks": [],
                "tests_to_run": [],
                "workstreams": [
                    {
                        "name": "app",
                        "objective": "update app",
                        "allowed_files": ["app.py"],
                        "context_files": [],
                        "validation_commands": [],
                    }
                ],
                "uncertainties": [],
            }
            implementation = {
                "summary": "updated value",
                "changes": [{"path": "app.py", "content": "VALUE = 2\n"}],
                "tests_to_run": [],
                "assumptions": [],
                "blocked_reason": None,
            }
            security = {
                "verdict": "allow",
                "findings": [],
                "summary": "no issue",
                "authorization_granted": False,
            }
            responses = [exploration, impact, impact, impact, impact, implementation, security]
            qwen = ScriptedQwen(
                [
                    {"role": "assistant", "content": json.dumps(response), "tool_calls": []}
                    for response in responses
                ]
            )

            candidate = await SubagentOrchestrator(
                qwen=qwen,  # type: ignore[arg-type]
                workspace_root=root,
                max_parallel=4,
            ).run_change("change VALUE to 2", validation_commands=[])

            self.assertFalse(candidate.ready_to_apply)
            self.assertTrue(candidate.validation.skipped)
            self.assertIn("+VALUE = 2", candidate.patch_set.unified_diff())
            self.assertEqual(target.read_text(encoding="utf-8"), "VALUE = 1\n")
            self.assertTrue(all(trace.status == "destroyed" for trace in candidate.traces))
            context_file.write_text("FLAG = False\n", encoding="utf-8")
            with self.assertRaises(SnapshotError):
                RollbackManager(root).verify_matches(candidate.validation_snapshot)

    async def test_explorer_returns_structured_evidence_and_no_write_tools(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "app.py").write_text("def main():\n    return 1\n", encoding="utf-8")
            payload = {
                "relevant_files": ["app.py"],
                "symbol_definitions": [
                    {"path": "app.py", "line": 1, "symbol": "main", "detail": "definition"}
                ],
                "call_sites": [],
                "entry_points": [],
                "tests": [],
                "impacted_modules": ["app"],
                "uncertainties": [],
            }
            qwen = ScriptedQwen(
                [{"role": "assistant", "content": json.dumps(payload), "tool_calls": []}]
            )

            result, trace = await ExplorerSubagent(qwen, root).run("find main")  # type: ignore[arg-type]

            self.assertEqual(result.relevant_files, ["app.py"])
            self.assertEqual(trace.status, "destroyed")
            exposed = {item["function"]["name"] for item in qwen.calls[0]["tools"]}
            self.assertEqual(exposed, {"list_files", "read_file", "search_files"})

    async def test_security_review_cannot_authorize_forbidden_command(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
            patch_set = create_patch_set({"app.py": "VALUE = 2\n"}, workspace_root=root)
            qwen = ScriptedQwen(
                [
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "verdict": "allow",
                                "findings": [],
                                "summary": "looks fine",
                                "authorization_granted": False,
                            }
                        ),
                    }
                ]
            )

            review, _ = await SecurityReviewSubagent(qwen, root).run(  # type: ignore[arg-type]
                patch_set,
                validation_commands=["docker ps"],
            )

            self.assertEqual(review.verdict, "block")
            self.assertFalse(review.authorization_granted)
            self.assertTrue(any(finding.blocking for finding in review.findings))


class PatchValidationBoundaryTests(unittest.TestCase):
    def test_validate_only_rejects_unsafe_command(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
            patch_set = create_patch_set({"app.py": "VALUE = 2\n"}, workspace_root=root)

            with self.assertRaisesRegex(PatchValidationError, "unsafe validation command"):
                PatchWorkspaceVerifier(root).validate_patch(
                    patch_set,
                    validation_commands=["docker ps"],
                )

    def test_temp_copy_excludes_agent_config_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / ".agent").mkdir()
            (root / ".agent" / "config.toml").write_text("SECRET = 'value'\n", encoding="utf-8")
            (root / ".env").write_text("TOKEN=value\n", encoding="utf-8")
            (root / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
            verifier = PatchWorkspaceVerifier(root)

            with self.assertRaises(FilesystemGuardError):
                FilesystemGuard(root).resolve(".agent/config.toml")

            first = verifier._create_temp_workspace("same-patch")
            second = verifier._create_temp_workspace("same-patch")
            try:
                self.assertNotEqual(first, second)
                self.assertFalse((first / ".agent").exists())
                self.assertFalse((first / ".env").exists())
                self.assertTrue((first / "app.py").exists())
            finally:
                verifier._cleanup_temp_workspace(first)
                verifier._cleanup_temp_workspace(second)

    def test_source_fingerprint_tracks_non_python_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "main.go"
            source.write_text("package main\n", encoding="utf-8")
            from coding_agent.sandbox import patch_workspace as workspace_module

            before = workspace_module._source_fingerprints(root)
            source.write_text("package changed\n", encoding="utf-8")
            after = workspace_module._source_fingerprints(root)

            self.assertEqual(workspace_module._fingerprint_changes(before, after), ["main.go"])

    def test_multi_file_patch_rolls_back_after_partial_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = root / "a.py"
            second = root / "b.py"
            first.write_text("A = 1\n", encoding="utf-8")
            second.write_text("B = 1\n", encoding="utf-8")
            patch_set = create_patch_set(
                {"a.py": "A = 2\n", "b.py": "B = 2\n"},
                workspace_root=root,
            )

            from coding_agent.utils import diff as diff_module

            original_apply = diff_module._apply_file_patch
            calls = 0

            def fail_second(*args: Any, **kwargs: Any) -> None:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("simulated second-file failure")
                original_apply(*args, **kwargs)

            with patch.object(diff_module, "_apply_file_patch", side_effect=fail_second):
                with self.assertRaisesRegex(RuntimeError, "before snapshots were restored"):
                    apply_patch_set(patch_set, require_confirmation=False, show_diff=False)

            self.assertEqual(first.read_text(encoding="utf-8"), "A = 1\n")
            self.assertEqual(second.read_text(encoding="utf-8"), "B = 1\n")

    def test_validate_empty_patch_does_not_modify_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "app.py"
            target.write_text("VALUE = 1\n", encoding="utf-8")
            patch_set = create_patch_set({"app.py": "VALUE = 1\n"}, workspace_root=root)

            result = PatchWorkspaceVerifier(root).validate_patch(patch_set, validation_commands=[])

            self.assertTrue(result.ok)
            self.assertTrue(result.skipped)
            self.assertEqual(target.read_text(encoding="utf-8"), "VALUE = 1\n")


class ParentToolRoutingTests(unittest.TestCase):
    def test_readonly_parent_only_exposes_analysis_delegation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            agent = CodingAgent(
                workspace_root=temp,
                qwen=ScriptedQwen([]),  # type: ignore[arg-type]
                mode="readonly",
                subagents_enabled=True,
            )
            agent.executor.set_active_tools(
                ("read_file", "delegate_analysis", "delegate_change", "apply_candidate_patch")
            )

            names = {schema["function"]["name"] for schema in agent._tool_schemas()}

            self.assertEqual(names, {"read_file", "delegate_analysis"})

    def test_parent_exposes_subagent_tools_only_for_code_editing(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            agent = CodingAgent(
                workspace_root=temp,
                qwen=ScriptedQwen([]),  # type: ignore[arg-type]
                mode="write",
                subagents_enabled=True,
            )
            agent.executor.set_active_tools(
                ToolProfile(
                    name="code_editing",
                    tools=("delegate_change", "apply_candidate_patch", "read_file"),
                ).tools
            )

            names = {schema["function"]["name"] for schema in agent._tool_schemas()}

            self.assertEqual(names, {"delegate_change", "apply_candidate_patch", "read_file"})


if __name__ == "__main__":
    unittest.main()
