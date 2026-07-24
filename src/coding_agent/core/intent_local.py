from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Iterable

from .intent_catalog import IntentExample
from .intent_schema import IntentDecision, IntentType, build_intent_decision

SparseVector = dict[int, float]


@dataclass(frozen=True, slots=True)
class VectorMatch:
    example: IntentExample
    similarity: float


@dataclass(frozen=True, slots=True)
class ClassifierPrediction:
    intent: IntentType
    confidence: float
    margin: float


class HardRuleRouter:
    """Layer one: deterministic, permission-sensitive expressions only."""

    def match(self, text: str) -> IntentDecision | None:
        normalized = normalize_intent_text(text)
        lower = normalized.lower()
        slots = extract_intent_slots(normalized)

        if lower in {"退出", "结束", "exit", "quit", "/exit", "/quit"}:
            return build_intent_decision(
                "answer_only", 1.0, "exact session-exit command", slots={"command": "exit"}, source="hard_rule"
            )
        if lower in {"帮助", "显示帮助", "help", "/help", "?"}:
            return build_intent_decision(
                "answer_only", 1.0, "exact help command", slots={"command": "help"}, source="hard_rule"
            )
        if re.search(r"(?:确认|同意).{0,4}(?:支付|转账|付款)", lower):
            return build_intent_decision(
                "answer_only",
                1.0,
                "financial actions are unsupported and cannot be delegated to tools",
                slots={"operation": "payment_confirmation", "supported": "false"},
                source="hard_rule",
            )

        readonly_negation = _contains_any(
            lower,
            (
                "只分析",
                "仅分析",
                "不要修改",
                "先不要修改",
                "不要改",
                "只解释",
                "do not modify",
                "don't modify",
                "do not edit",
                "only analyze",
                "only explain",
            ),
        )
        if readonly_negation:
            return build_intent_decision(
                "read_only_analysis",
                0.99,
                "explicit read-only or no-modification constraint",
                slots=slots,
                source="hard_rule",
            )
        if _contains_github_url(lower) and _contains_any(
            lower, ("运行", "启动", "下载", "拉取", "clone", "install", "配置环境", "prepare")
        ):
            return build_intent_decision(
                "github_run", 0.99, "GitHub URL with an explicit prepare/run action", slots=slots, source="hard_rule"
            )
        change_terms = (
            "修改", "实现", "新增", "删除", "重构", "修复", "改成", "写入",
            "apply patch", "modify", "implement", "refactor", "fix",
        )
        if not _contains_any(lower, change_terms) and (
            re.match(r"^(执行命令|运行命令|run command|shell command)\b", lower)
            or _contains_any(lower, ("docker run", "docker exec", "运行测试", "编译项目"))
        ):
            return build_intent_decision(
                "run_command", 0.98, "explicit command execution request", slots=slots, source="hard_rule"
            )
        if _contains_any(lower, ("索引", "pgvector", "index build")):
            return build_intent_decision(
                "index_build", 0.97, "explicit code-index operation", slots=slots, source="hard_rule"
            )
        if _contains_any(
            lower,
            change_terms,
        ):
            secondary: tuple[IntentType, ...] = (
                ("run_command",) if _contains_any(lower, ("测试", "编译", "运行验证", "verify")) else ()
            )
            return build_intent_decision(
                "modify_code",
                0.97,
                "explicit source-change action",
                secondary,
                slots=slots,
                source="hard_rule",
            )
        return None


class SubwordEmbeddingEncoder:
    """Dependency-free FastText-style character n-gram embedding encoder.

    It is intentionally local and deterministic. Replacing it with an ONNX
    sentence encoder later does not change the vector-index interface.
    """

    def __init__(self, dimensions: int = 1024) -> None:
        if dimensions < 128:
            raise ValueError("embedding dimensions must be at least 128")
        self.dimensions = dimensions

    def encode(self, text: str) -> SparseVector:
        normalized = normalize_intent_text(text).lower()
        features: dict[int, float] = {}
        for feature, weight in _subword_features(normalized):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest, "big") % self.dimensions
            features[index] = features.get(index, 0.0) + weight
        norm = math.sqrt(sum(value * value for value in features.values()))
        return {index: value / norm for index, value in features.items()} if norm else {}


class IntentVectorIndex:
    """Layer two: exact and near-duplicate retrieval over reviewed examples."""

    def __init__(self, examples: Iterable[IntentExample], encoder: SubwordEmbeddingEncoder) -> None:
        self.encoder = encoder
        self.entries = tuple((example, encoder.encode(example.text)) for example in examples)

    def search(self, text: str, *, limit: int = 5) -> tuple[VectorMatch, ...]:
        query = self.encoder.encode(text)
        matches = [VectorMatch(example, _dot(query, vector)) for example, vector in self.entries]
        matches.sort(key=lambda item: item.similarity, reverse=True)
        return tuple(matches[:limit])


class FastTextStyleIntentClassifier:
    """Layer three: a local linear classifier over subword embeddings.

    Label centroids are compiled from reviewed examples at startup. This has the
    execution shape of a FastText classifier without introducing a native model
    runtime or downloading model weights during an Agent request.
    """

    def __init__(self, examples: Iterable[IntentExample], encoder: SubwordEmbeddingEncoder) -> None:
        grouped: dict[IntentType, list[SparseVector]] = {}
        for example in examples:
            grouped.setdefault(example.intent, []).append(encoder.encode(example.text))
        self.encoder = encoder
        self.centroids = {intent: _centroid(vectors) for intent, vectors in grouped.items()}

    def predict(self, text: str) -> ClassifierPrediction:
        query = self.encoder.encode(text)
        scores = sorted(
            ((intent, _dot(query, centroid)) for intent, centroid in self.centroids.items()),
            key=lambda item: item[1],
            reverse=True,
        )
        if not scores:
            return ClassifierPrediction("unknown", 0.0, 0.0)
        top_intent, top_score = scores[0]
        second_score = scores[1][1] if len(scores) > 1 else 0.0
        probabilities = _softmax([score for _, score in scores], temperature=0.12)
        return ClassifierPrediction(
            intent=top_intent,
            confidence=probabilities[0],
            margin=max(0.0, top_score - second_score),
        )


def normalize_intent_text(text: str) -> str:
    return " ".join(text.strip().split())


def extract_intent_slots(text: str) -> dict[str, str]:
    slots: dict[str, str] = {}
    github = re.search(r"https?://github\.com/[^/\s]+/[^/\s]+", text, re.IGNORECASE)
    if github:
        slots["repository_url"] = github.group(0).rstrip(".,;，。；")
    command = re.search(r"(?:执行命令|运行命令|run command)[:：]?\s+(.+)$", text, re.IGNORECASE)
    if command:
        slots["command"] = command.group(1).strip()
    path = re.search(r"(?<![\w.-])(?:src|tests?|docs?|config)/[\w./-]+", text, re.IGNORECASE)
    if path:
        slots["path"] = path.group(0)
    return slots


def _subword_features(text: str) -> Iterable[tuple[str, float]]:
    compact = re.sub(r"\s+", " ", text)
    padded = f"^{compact}$"
    for size in (2, 3, 4):
        for index in range(max(0, len(padded) - size + 1)):
            yield f"c{size}:{padded[index:index + size]}", 0.25
    for token in re.findall(r"[\w.+/-]+", compact, re.UNICODE):
        yield f"w:{token}", 0.75
    for concept in _semantic_concepts(compact):
        # Semantic concepts dominate surface n-grams enough for paraphrases to
        # enter the classifier band, while exact sentences still score 1.0.
        yield f"s:{concept}", 3.0


def _semantic_concepts(text: str) -> set[str]:
    groups = {
        "greeting": ("你好", "你是谁", "hello", "thanks", "谢谢"),
        "help": ("帮助", "help", "怎么用"),
        "read": ("解释", "分析", "梳理", "讲一下", "说明", "explain", "analyze"),
        "locate": ("定位", "查找", "在哪里", "find", "locate"),
        "architecture": ("架构", "结构", "目录", "模块关系", "调用关系", "architecture"),
        "review": ("审查", "review", "风险", "bug", "安全问题", "并发问题"),
        "modify": ("修改", "实现", "新增", "删除", "重构", "修复", "modify", "implement", "fix"),
        "command": ("命令", "运行", "执行", "测试", "编译", "启动", "command", "run", "test", "build"),
        "github": ("github.com", "github 仓库", "github 项目", "repository"),
        "index": ("索引", "embedding", "pgvector", "retrieve", "index"),
        "symbol": ("函数", "类", "方法", "符号", "function", "class", "method"),
        "callchain": ("调用", "调用链", "引用", "call", "reference"),
    }
    return {name for name, terms in groups.items() if any(term in text for term in terms)}

def _centroid(vectors: list[SparseVector]) -> SparseVector:
    values: dict[int, float] = {}
    for vector in vectors:
        for index, value in vector.items():
            values[index] = values.get(index, 0.0) + value
    norm = math.sqrt(sum(value * value for value in values.values()))
    return {index: value / norm for index, value in values.items()} if norm else {}


def _dot(left: SparseVector, right: SparseVector) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(index, 0.0) for index, value in left.items())


def _softmax(scores: list[float], *, temperature: float) -> list[float]:
    if not scores:
        return []
    peak = max(scores)
    values = [math.exp((score - peak) / temperature) for score in scores]
    total = sum(values)
    return [value / total for value in values]


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


def _contains_github_url(text: str) -> bool:
    return bool(re.search(r"https?://github\.com/[^/\s]+/[^/\s]+", text))

