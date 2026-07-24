from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from coding_agent.config.loader import AgentConfig, IntentConfig, render_toml
from coding_agent.core.intent_gateway import IntentGateway


class FakeQwen:
    def __init__(self, content: str) -> None:
        self.content = content
        self.requests: list[list[dict[str, Any]]] = []

    def for_model(self, model: str, *, timeout_seconds: float | None = None) -> "FakeQwen":
        return self

    async def chat(self, *, messages: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        self.requests.append(messages)
        return {"choices": [{"message": {"role": "assistant", "content": self.content}}]}


class LocalIntentCascadeTests(unittest.TestCase):
    def test_layer_one_handles_exact_command_without_llm(self) -> None:
        qwen = FakeQwen("not used")
        decision = IntentGateway(qwen).analyze("帮助")  # type: ignore[arg-type]
        self.assertEqual(decision.intent, "answer_only")
        self.assertEqual(decision.source, "hard_rule")
        self.assertEqual(decision.slots["command"], "help")
        self.assertEqual(qwen.requests, [])

    def test_layer_two_retrieves_reviewed_repeated_expression(self) -> None:
        gateway = IntentGateway(enabled=False)
        decision = gateway.analyze("定位这个函数在哪里定义和调用")
        self.assertEqual(decision.intent, "read_only_analysis")
        self.assertEqual(decision.source, "vector_index")
        self.assertGreaterEqual(decision.confidence, 0.92)

    def test_layer_three_classifies_fuzzy_paraphrase(self) -> None:
        gateway = IntentGateway(enabled=False)
        decision = gateway.analyze("梳理此仓库架构与模块调用关系")
        self.assertEqual(decision.intent, "read_only_analysis")
        self.assertEqual(decision.source, "local_classifier")
        self.assertGreaterEqual(decision.confidence, 0.70)

    def test_workspace_catalog_extends_vector_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "intent-examples.jsonl"
            path.write_text(
                json.dumps({"text": "给仓库做静态体检", "intent": "code_review"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            decision = IntentGateway(enabled=False, examples_path=path).analyze("给仓库做静态体检")
        self.assertEqual(decision.intent, "code_review")
        self.assertEqual(decision.source, "vector_index")

    def test_metrics_measure_actual_llm_avoidance(self) -> None:
        gateway = IntentGateway(enabled=False)
        gateway.analyze("帮助")
        gateway.analyze("定位这个函数在哪里定义和调用")
        gateway.analyze("梳理此仓库架构与模块调用关系")
        metrics = gateway.metrics_snapshot()
        self.assertEqual(metrics["total_requests"], 3)
        self.assertEqual(metrics["llm_calls"], 0)
        self.assertEqual(metrics["llm_avoidance_rate"], 1.0)
        self.assertEqual(
            metrics["layer_hits"],
            {"hard_rule": 1, "vector_index": 1, "local_classifier": 1},
        )


class LongTailIntentTests(unittest.IsolatedAsyncioTestCase):
    async def test_layer_four_extracts_slots_but_cannot_grant_permissions(self) -> None:
        qwen = FakeQwen(
            json.dumps(
                {
                    "intent": "read_only_analysis",
                    "secondary_intents": [],
                    "confidence": 0.83,
                    "requires_user_clarification": False,
                    "clarification_questions": [],
                    "slots": {"target": "executor retry boundary", "constraint": "do not change code"},
                    "reason": "The long-tail request asks for contextual analysis.",
                }
            )
        )
        gateway = IntentGateway(
            qwen,  # type: ignore[arg-type]
            vector_threshold=1.0,
            classifier_min_similarity=1.0,
        )
        decision = await gateway.analyze_async(
            "结合之前的讨论判断这个边界情形应该采用哪类操作",
            recent_messages=[{"role": "user", "content": "讨论 executor 的重试边界"}],
        )
        self.assertEqual(decision.source, "llm")
        self.assertEqual(decision.intent, "read_only_analysis")
        self.assertEqual(decision.slots["target"], "executor retry boundary")
        self.assertEqual(decision.risk_level, "low")
        self.assertFalse(decision.requires_plan)
        self.assertEqual(len(qwen.requests), 1)
        self.assertEqual(gateway.metrics_snapshot()["llm_calls"], 1)


class IntentConfigurationTests(unittest.TestCase):
    def test_default_config_exposes_four_layer_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = AgentConfig.default(Path(directory))
            rendered = render_toml(config)
        self.assertEqual(config.intent.model, "qwen2.5-7b-instruct")
        self.assertIn("vector_threshold = 0.92", rendered)
        self.assertIn("classifier_min_similarity = 0.7", rendered)
        self.assertIn('examples_path = ".agent\\\\intent-examples.jsonl"', rendered)

    def test_classifier_band_cannot_exceed_vector_threshold(self) -> None:
        with self.assertRaises(ValidationError):
            IntentConfig(vector_threshold=0.6, classifier_min_similarity=0.7)


if __name__ == "__main__":
    unittest.main()

