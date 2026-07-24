from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .intent_schema import IntentType


@dataclass(frozen=True, slots=True)
class IntentExample:
    text: str
    intent: IntentType
    slots: dict[str, str] = field(default_factory=dict)


# These are reviewed, high-frequency expressions rather than benchmark answers.
# A workspace can extend the catalog through .agent/intent-examples.jsonl.
BUILTIN_INTENT_EXAMPLES: tuple[IntentExample, ...] = (
    IntentExample("你好", "answer_only"),
    IntentExample("你是谁", "answer_only"),
    IntentExample("谢谢", "answer_only"),
    IntentExample("显示帮助", "answer_only", {"command": "help"}),
    IntentExample("help", "answer_only", {"command": "help"}),
    IntentExample("讲一下这个项目的整体结构和执行流程", "read_only_analysis"),
    IntentExample("梳理项目目录和模块关系", "read_only_analysis"),
    IntentExample("定位这个函数在哪里定义和调用", "read_only_analysis"),
    IntentExample("解释这段代码为什么这样实现", "read_only_analysis"),
    IntentExample("只分析方案，不要修改代码", "read_only_analysis"),
    IntentExample("review 这段代码是否有 bug", "code_review"),
    IntentExample("检查代码中的安全风险", "code_review"),
    IntentExample("帮我做一次代码审查", "code_review"),
    IntentExample("找出潜在的并发问题", "code_review"),
    IntentExample("修复这个 bug", "modify_code"),
    IntentExample("实现这个功能并补充测试", "modify_code"),
    IntentExample("重构这个模块", "modify_code"),
    IntentExample("新增一个 CLI 命令", "modify_code"),
    IntentExample("修改配置加载逻辑", "modify_code"),
    IntentExample("运行测试", "run_command"),
    IntentExample("编译项目检查错误", "run_command"),
    IntentExample("执行命令 python -m compileall src", "run_command"),
    IntentExample("启动本地服务", "run_command"),
    IntentExample("run the unit tests", "run_command"),
    IntentExample("克隆并运行这个 GitHub 项目", "github_run"),
    IntentExample("下载 GitHub 仓库并配置依赖", "github_run"),
    IntentExample("prepare and start this public GitHub repository", "github_run"),
    IntentExample("构建代码索引", "index_build"),
    IntentExample("执行 pgvector 语义检索", "index_build"),
    IntentExample("index build and retrieve smoke test", "index_build"),
)


def load_intent_examples(path: str | Path | None = None) -> tuple[IntentExample, ...]:
    examples = list(BUILTIN_INTENT_EXAMPLES)
    if path is None:
        return tuple(examples)
    source = Path(path).expanduser()
    if not source.is_file():
        return tuple(examples)

    valid_labels = IntentType.__args__  # type: ignore[attr-defined]
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            text = str(payload["text"]).strip()
            intent = str(payload["intent"])
            slots = {str(key): str(value) for key, value in (payload.get("slots") or {}).items()}
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid intent example at {source}:{line_number}") from exc
        if not text or intent not in valid_labels or intent == "unknown":
            raise ValueError(f"invalid intent example at {source}:{line_number}")
        examples.append(IntentExample(text=text, intent=intent, slots=slots))  # type: ignore[arg-type]
    return tuple(examples)

