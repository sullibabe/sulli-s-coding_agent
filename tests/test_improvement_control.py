from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from coding_agent.config.loader import AgentConfig, render_toml
from coding_agent.improvement.analyzer import FailureAnalyzer
from coding_agent.improvement.collector import FailureCollector
from coding_agent.improvement.cycle import ImprovementCycle
from coding_agent.improvement.models import FailureEvent, ImprovementProposal, ProposalStatus
from coding_agent.improvement.release import ProposalConflictError, apply_improvement_proposal
from coding_agent.improvement.store import ImprovementStore
from coding_agent.utils.diff import create_patch_set


class FailureCollectionTests(unittest.TestCase):
    def test_e2e_collector_records_only_failed_tasks_and_excludes_environment_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ImprovementStore(directory)
            collector = FailureCollector(directory, store=store)
            events = collector.collect_e2e_report(
                {
                    "run_id": "run-1",
                    "results": [
                        {"task_id": "pass", "ok": True},
                        {
                            "task_id": "behavior",
                            "ok": False,
                            "category": "boundary_bug",
                            "difficulty": "hard",
                            "metrics": {"agent_completed": True, "validation_passed": False},
                            "tool_calls": ["read_file", "apply_patch"],
                            "patch_success": True,
                            "validation": {"exit_code": 1},
                        },
                        {
                            "task_id": "environment",
                            "ok": False,
                            "metrics": {},
                            "error": "Cannot connect to the Docker daemon",
                        },
                    ],
                }
            )
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0].primary_reason, "BEHAVIOR_VALIDATION_FAILED")
            self.assertLess(events[0].score, 1.0)
            self.assertTrue(events[1].environment_failure)
            self.assertFalse(events[1].eligible_for_improvement)
            self.assertEqual(len(store.list_failures()), 2)

    def test_analyzer_requires_repeated_product_failure(self) -> None:
        events = [
            FailureEvent(
                source="runtime",
                run_id=f"run-{index}",
                primary_reason="MAX_STEPS_REACHED",
                suspected_component="core/agent_loop.py",
            )
            for index in range(3)
        ]
        clusters = FailureAnalyzer(min_repeated_failures=3).cluster(events)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0].count, 3)


class _FakeProposer:
    def __init__(self) -> None:
        self.calls = 0

    async def propose(self, cluster, *, profile: str) -> ImprovementProposal:
        self.calls += 1
        proposal = ImprovementProposal(
            profile=profile,
            objective=cluster.objective(),
            cluster_key=cluster.key,
            source_failure_ids=[event.id for event in cluster.events],
        )
        proposal.transition(ProposalStatus.AWAITING_APPROVAL)
        return proposal


class ImprovementCycleTests(unittest.TestCase):
    def test_daily_analyzes_but_weekly_generates_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = AgentConfig.default(root)
            config.improvement.min_valid_failures = 3
            config.improvement.min_repeated_failures = 3
            config.improvement.idle_seconds = 0
            store = ImprovementStore(root)
            for index in range(3):
                store.save_failure(
                    FailureEvent(
                        source="runtime",
                        run_id=f"run-{index}",
                        primary_reason="MAX_STEPS_REACHED",
                        suspected_component="core/agent_loop.py",
                    )
                )
            proposer = _FakeProposer()
            cycle = ImprovementCycle(root, config=config, store=store, proposer=proposer)  # type: ignore[arg-type]

            daily = asyncio.run(cycle.run(profile="daily"))
            self.assertEqual(daily.record.status, "completed")
            self.assertEqual(proposer.calls, 0)

            weekly = asyncio.run(cycle.run(profile="weekly"))
            self.assertEqual(weekly.record.status, "completed")
            self.assertEqual(proposer.calls, 1)
            self.assertEqual(weekly.proposals[0].status, ProposalStatus.AWAITING_APPROVAL)

    def test_apply_rejects_stale_workspace_before_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "example.py"
            target.write_text("value = 1\n", encoding="utf-8")
            patch = create_patch_set({"example.py": "value = 2\n"}, workspace_root=root)
            proposal = ImprovementProposal(
                profile="weekly",
                objective="change value",
                cluster_key="test:example",
                paths=patch.paths(),
                changes={snapshot.path: snapshot.content for snapshot in patch.after.files},
                base_hashes={snapshot.path: snapshot.content_hash for snapshot in patch.before.files},
                dependency_hashes={},
                unified_diff=patch.unified_diff(),
                status=ProposalStatus.AWAITING_APPROVAL,
            )
            store = ImprovementStore(root)
            store.save_proposal(proposal)
            target.write_text("value = 3\n", encoding="utf-8")

            with self.assertRaises(ProposalConflictError):
                apply_improvement_proposal(root, proposal.id, store=store)
            self.assertEqual(target.read_text(encoding="utf-8"), "value = 3\n")

    def test_default_toml_contains_improvement_policy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rendered = render_toml(AgentConfig.default(Path(directory)))
        self.assertIn("[improvement]", rendered)
        self.assertIn("auto_collect = true", rendered)
        self.assertIn("min_repeated_failures = 3", rendered)


if __name__ == "__main__":
    unittest.main()

