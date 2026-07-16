from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .tokenizer import Tokenizer, default_tokenizer

ChatMessage = dict[str, Any]


@dataclass(slots=True)
class ContextManager:
    """Keep model input within budget while preserving complete tool artifacts on disk."""

    max_context_tokens: int = 256 * 1024
    max_tool_result_chars: int = 18_000
    max_file_content_chars: int = 14_000
    max_search_matches: int = 40
    recent_tool_results_to_keep: int = 3
    tokenizer: Tokenizer = field(default_factory=default_tokenizer)

    def trim_messages(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        if not messages:
            return []

        prepared = [dict(message) for message in messages]
        if self.estimate_messages_tokens(prepared) <= self.max_context_tokens:
            return prepared

        # Old tool payloads are the first expendable context. Their complete JSON
        # remains addressable through the artifact pointer written by ToolResultStore.
        prepared = self._offload_old_tool_results(prepared)
        if self.estimate_messages_tokens(prepared) <= self.max_context_tokens:
            return prepared

        system_messages = [message for message in prepared if message.get("role") == "system"]
        non_system_messages = [message for message in prepared if message.get("role") != "system"]
        preserved_system = system_messages[:1]
        budget = max(self.max_context_tokens - self.estimate_messages_tokens(preserved_system), 1_000)

        blocks = self._message_blocks(non_system_messages)
        selected: list[list[ChatMessage]] = []
        used_tokens = 0
        for block in reversed(blocks):
            block_tokens = self.estimate_messages_tokens(block)
            if selected and used_tokens + block_tokens > budget:
                break
            selected.append(block)
            used_tokens += block_tokens

        trimmed: list[ChatMessage] = [*preserved_system]
        for block in reversed(selected):
            trimmed.extend(block)
        return trimmed

    def compact_tool_result(
        self,
        tool_name: str,
        result: dict[str, Any],
        *,
        artifact: dict[str, Any] | None = None,
    ) -> str:
        compacted = json.loads(json.dumps(result, ensure_ascii=False, default=str))

        if tool_name == "read_file":
            data = compacted.get("data") or {}
            content = data.get("content")
            if isinstance(content, str):
                data["content"] = self._truncate(content, self.max_file_content_chars)
                data["truncated"] = len(content) > self.max_file_content_chars

        if tool_name == "search_files":
            data = compacted.get("data") or {}
            matches = data.get("matches")
            if isinstance(matches, list):
                data["matches"] = matches[: self.max_search_matches]
                data["truncated_by_context"] = len(matches) > self.max_search_matches
                data["count"] = len(data["matches"])

        if artifact:
            compacted["_artifact"] = artifact
        rendered = json.dumps(compacted, ensure_ascii=False)
        if len(rendered) <= self.max_tool_result_chars:
            return rendered
        # Keep a valid JSON envelope and an intact artifact pointer. Truncating the
        # serialized JSON directly could cut the pointer and make the full result
        # impossible to locate after it is unloaded from context.
        return json.dumps(
            {
                "ok": compacted.get("ok"),
                "context_status": "preview_truncated",
                "preview": self._truncate(rendered, max(self.max_tool_result_chars - 1_000, 200)),
                "_artifact": artifact,
            },
            ensure_ascii=False,
        )

    def estimate_messages_tokens(self, messages: list[ChatMessage]) -> int:
        return self.tokenizer.count_messages(messages)

    def estimate_message_tokens(self, message: ChatMessage) -> int:
        return self.tokenizer.count_message(message)

    def estimate_text(self, text: str) -> int:
        return self.tokenizer.count_text(text)

    def _offload_old_tool_results(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        tool_indexes = [index for index, message in enumerate(messages) if message.get("role") == "tool"]
        keep = max(self.recent_tool_results_to_keep, 0)
        unload_indexes = tool_indexes[:-keep] if keep else tool_indexes
        for index in unload_indexes:
            message = dict(messages[index])
            artifact = self._artifact_from_content(str(message.get("content") or ""))
            if artifact is None:
                continue
            message["content"] = json.dumps(
                {
                    "ok": True,
                    "context_status": "offloaded",
                    "message": "Full tool result was removed from model context after token overflow.",
                    "_artifact": artifact,
                },
                ensure_ascii=False,
            )
            messages[index] = message
        return messages

    @staticmethod
    def _artifact_from_content(content: str) -> dict[str, Any] | None:
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return None
        artifact = parsed.get("_artifact") if isinstance(parsed, dict) else None
        return artifact if isinstance(artifact, dict) else None

    def _message_blocks(self, messages: list[ChatMessage]) -> list[list[ChatMessage]]:
        blocks: list[list[ChatMessage]] = []
        index = 0
        while index < len(messages):
            message = messages[index]
            block = [message]
            index += 1
            if message.get("role") == "assistant" and message.get("tool_calls"):
                while index < len(messages) and messages[index].get("role") == "tool":
                    block.append(messages[index])
                    index += 1
            blocks.append(block)
        return blocks

    @staticmethod
    def _truncate(value: str, max_chars: int) -> str:
        if len(value) <= max_chars:
            return value
        suffix = f"\n...[truncated {len(value) - max_chars} chars]"
        return value[: max(max_chars - len(suffix), 0)] + suffix
