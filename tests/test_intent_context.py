from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from coding_agent.config.loader import ContextConfig
from coding_agent.core.context_manager import ContextManager
from coding_agent.core.conversation import ConversationalCodingAgent
from coding_agent.core.agent_loop import AgentRunRequest, CodingAgent
from coding_agent.core.intent_gateway import IntentGateway
from coding_agent.core.memory import StructuredConversationSummary
from coding_agent.core.tokenizer import RegexTokenizer
from coding_agent.core.tool_result_store import ToolResultStore


class FakeQwen:
    def __init__(self, content: str) -> None:
        self.content = content
        self.requests: list[list[dict[str, Any]]] = []

    def for_model(self, model: str, *, timeout_seconds: float | None = None) -> "FakeQwen":
        return self

    async def chat(self, *, messages: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        self.requests.append(messages)
        return {"choices": [{"message": {"role": "assistant", "content": self.content}}]}


class FakeMemoryStore:
    def __init__(self) -> None:
        self.keep_recent_messages: int | None = None
        self.saved_up_to: int | None = None

    async def context_token_count(self, conversation_id: int) -> int:
        return 9_000

    async def messages_for_compaction(self, conversation_id: int, *, keep_recent_messages: int) -> list[Any]:
        self.keep_recent_messages = keep_recent_messages
        return [
            SimpleNamespace(id=1, role="user", content="old question"),
            SimpleNamespace(id=2, role="assistant", content="old answer"),
        ]

    async def latest_summary(self, conversation_id: int) -> None:
        return None

    async def save_summary(self, *, conversation_id: int, up_to_message_id: int, summary: Any) -> None:
        self.saved_up_to = up_to_message_id

    async def close(self) -> None:
        return None


class FakeSummarizer:
    async def summarize(self, *, previous_summary: str, messages: list[Any]) -> StructuredConversationSummary:
        return StructuredConversationSummary(summary_text="compressed", summary_json={"summary": "compressed"}, token_count=1)


class IntentGatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_long_tail_llm_parses_intent_and_local_policy_sets_permissions(self) -> None:
        qwen = FakeQwen(
            json.dumps(
                {
                    "intent": "read_only_analysis",
                    "secondary_intents": [],
                    "confidence": 0.94,
                    "requires_user_clarification": False,
                    "clarification_questions": [],
                    "reason": "The user explicitly requested analysis without code changes.",
                }
            )
        )
        gateway = IntentGateway(qwen, vector_threshold=1.0, classifier_min_similarity=1.0)  # type: ignore[arg-type]

        decision = await gateway.analyze_async(
            "结合前文语境判断这个边界情形应当采用哪类操作",
            recent_messages=[{"role": "user", "content": "我们在讨论 executor.py"}],
        )

        self.assertEqual(decision.intent, "read_only_analysis")
        self.assertEqual(decision.source, "llm")
        self.assertEqual(decision.risk_level, "low")
        self.assertFalse(decision.requires_plan)
        request_payload = json.loads(qwen.requests[0][1]["content"])
        self.assertEqual(len(request_payload["recent_conversation"]), 1)

    def test_rule_fallback_respects_do_not_modify(self) -> None:
        decision = IntentGateway(enabled=False).analyze("不要修改代码，只分析修改方案")
        self.assertEqual(decision.intent, "read_only_analysis")

    async def test_llm_accepts_null_optional_arrays(self) -> None:
        qwen = FakeQwen(
            json.dumps(
                {
                    "intent": "read_only_analysis",
                    "secondary_intents": None,
                    "confidence": 0.91,
                    "requires_user_clarification": False,
                    "clarification_questions": None,
                    "reason": "Explicitly read-only.",
                }
            )
        )
        decision = await IntentGateway(qwen, vector_threshold=1.0, classifier_min_similarity=1.0).analyze_async(
            "Resolve the ambiguous operation from prior context"
        )  # type: ignore[arg-type]
        self.assertEqual(decision.intent, "read_only_analysis")
        self.assertEqual(decision.source, "llm")


class ToolResultContextTests(unittest.TestCase):
    def test_full_tool_result_is_stored_and_old_context_keeps_only_pointer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            store = ToolResultStore(workspace)
            artifact = store.save(
                run_id="run-1",
                tool_call_id="call-1",
                tool_name="read_file",
                arguments={"path": "large.py"},
                result={"ok": True, "data": {"content": "x" * 10_000}},
            )
            self.assertTrue((workspace / artifact.relative_path).is_file())

            manager = ContextManager(
                max_context_tokens=250,
                recent_tool_results_to_keep=0,
                tokenizer=RegexTokenizer(),
            )
            tool_content = manager.compact_tool_result(
                "read_file",
                {"ok": True, "data": {"content": "x " * 1_000}},
                artifact=artifact.as_dict(),
            )
            messages = [
                {"role": "system", "content": "system"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1"}]},
                {"role": "tool", "tool_call_id": "call-1", "content": tool_content},
                {"role": "user", "content": "continue"},
            ]

            trimmed = manager.trim_messages(messages)
            tool_messages = [item for item in trimmed if item.get("role") == "tool"]
            self.assertEqual(len(tool_messages), 1)
            payload = json.loads(tool_messages[0]["content"])
            self.assertEqual(payload["context_status"], "offloaded")
            self.assertEqual(payload["_artifact"]["sha256"], artifact.sha256)
            self.assertTrue((workspace / artifact.relative_path).is_file())


class AgentToolArtifactIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_executor_persists_every_tool_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            agent = CodingAgent(
                workspace_root=workspace,
                qwen=FakeQwen("{}"),  # type: ignore[arg-type]
                subagents_enabled=False,
            )
            agent._active_run_id = "integration-run"
            request = AgentRunRequest(user_request="list files", workspace_root=workspace)
            tool_message, result = await agent._execute_tool_call(
                {
                    "id": "call-list",
                    "function": {"name": "list_files", "arguments": json.dumps({"path": "."})},
                },
                1,
                request,
            )

            self.assertTrue(result["ok"])
            payload = json.loads(tool_message["content"])
            artifact_path = workspace / payload["_artifact"]["path"]
            self.assertTrue(artifact_path.is_file())


class ConversationCompressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_compression_preserves_latest_three_turns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            agent = ConversationalCodingAgent(
                workspace_root=Path(directory),
                qwen=FakeQwen("{}"),  # type: ignore[arg-type]
                memory_store=FakeMemoryStore(),  # type: ignore[arg-type]
            )
            agent._context_config = ContextConfig(
                max_context_tokens=8_192,
                compression_trigger_tokens=8_192,
                recent_turns_to_keep=3,
            )
            agent._conversation_id = 1
            agent._summarizer = FakeSummarizer()  # type: ignore[assignment]

            await agent._compact_memory_if_needed()

            store = agent.memory_store
            assert isinstance(store, FakeMemoryStore)
            self.assertEqual(store.keep_recent_messages, 6)
            self.assertEqual(store.saved_up_to, 2)


if __name__ == "__main__":
    unittest.main()
