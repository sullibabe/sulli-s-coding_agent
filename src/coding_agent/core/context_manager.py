from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

ChatMessage = dict[str, Any]


@dataclass(slots=True)
class ContextManager:
    max_context_tokens: int = 24_000
    max_tool_result_chars: int = 18_000
    max_file_content_chars: int = 14_000
    max_search_matches: int = 40

    def trim_messages(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        if not messages:
            return []

        system_messages = [message for message in messages if message.get("role") == "system"]
        non_system_messages = [message for message in messages if message.get("role") != "system"]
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

    def compact_tool_result(self, tool_name: str, result: dict[str, Any]) -> str:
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

        rendered = json.dumps(compacted, ensure_ascii=False)
        return self._truncate(rendered, self.max_tool_result_chars)

    def estimate_messages_tokens(self, messages: list[ChatMessage]) -> int:
        return sum(self.estimate_message_tokens(message) for message in messages)

    def estimate_message_tokens(self, message: ChatMessage) -> int:
        total = 8
        for key, value in message.items():
            if key == "tool_calls":
                total += self.estimate_text(json.dumps(value, ensure_ascii=False, default=str))
            elif isinstance(value, str):
                total += self.estimate_text(value)
            elif value is not None:
                total += self.estimate_text(json.dumps(value, ensure_ascii=False, default=str))
        return total

    def estimate_text(self, text: str) -> int:
        if not text:
            return 0

        ascii_chars = sum(1 for char in text if ord(char) < 128)
        non_ascii_chars = len(text) - ascii_chars
        return max(1, (ascii_chars + 3) // 4 + non_ascii_chars)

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

    def _truncate(self, value: str, max_chars: int) -> str:
        if len(value) <= max_chars:
            return value
        suffix = f"\n...[truncated {len(value) - max_chars} chars]"
        return value[: max(max_chars - len(suffix), 0)] + suffix
