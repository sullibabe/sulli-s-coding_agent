from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


class QwenError(RuntimeError):
    """Raised when the Qwen chat completion request fails."""


@dataclass(frozen=True, slots=True)
class QwenConfig:
    api_key: str
    model: str = "qwen3.6-plus"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    timeout_seconds: float = 60.0

    @classmethod
    def from_env(cls) -> "QwenConfig":
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise QwenError("DASHSCOPE_API_KEY is not set")

        return cls(
            api_key=api_key,
            model=os.getenv("DASHSCOPE_MODEL", "qwen3.6-plus"),
            base_url=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            timeout_seconds=float(os.getenv("DASHSCOPE_TIMEOUT", "60.0")),
        )


class QwenClient:
    def __init__(self, config: QwenConfig | None = None) -> None:
        self.config = config or QwenConfig.from_env()

    def for_model(self, model: str, *, timeout_seconds: float | None = None) -> "QwenClient":
        """Create a client that shares credentials but targets a cheaper/specialized model."""

        return QwenClient(
            QwenConfig(
                api_key=self.config.api_key,
                model=model,
                base_url=self.config.base_url,
                timeout_seconds=timeout_seconds or self.config.timeout_seconds,
            )
        )

    async def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        temperature: float = 0.2,
        max_tokens: int = 1_500,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": _normalize_messages_for_qwen(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        return await asyncio.to_thread(self._post_chat_completion, payload)

    def _post_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        
        logger.debug(f"Qwen API Request: url={url}, model={self.config.model}, messages={len(payload.get('messages', []))}")
        
        request = Request(
            url=url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

        try:
            logger.debug(f"Sending request to {url}")
            with urlopen(request, timeout=self.config.timeout_seconds) as response:
                response_body = response.read().decode("utf-8")
                logger.debug(f"Qwen API Response: status={response.status}")
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            logger.error(f"Qwen HTTP Error {exc.code}: {error_body}")
            raise QwenError(f"Qwen request failed with HTTP {exc.code}: {error_body}") from exc
        except URLError as exc:
            logger.error(f"Qwen URLError: {exc.reason}")
            raise QwenError(f"Qwen request failed: {exc.reason}") from exc
        except TimeoutError as exc:
            logger.error(f"Qwen request timeout after {self.config.timeout_seconds}s")
            raise QwenError(f"Qwen request timed out after {self.config.timeout_seconds} seconds") from exc

        try:
            return json.loads(response_body)
        except json.JSONDecodeError as exc:
            logger.error(f"Qwen returned invalid JSON: {response_body[:500]}")
            raise QwenError(f"Qwen returned invalid JSON: {response_body[:500]}") from exc


def _normalize_messages_for_qwen(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize tool-call history to the OpenAI-compatible wire format.

    Qwen's compatible endpoint is strict about assistant tool calls: every
    ``tool_calls[].function.arguments`` value must be a JSON string when sent
    back in later requests. Internally we sometimes keep parsed dictionaries so
    the executor can work with structured arguments; this function converts the
    outbound payload without mutating the agent's in-memory message history.
    """

    normalized: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        tool_calls = item.get("tool_calls")
        if isinstance(tool_calls, list):
            item["tool_calls"] = [_normalize_tool_call(tool_call) for tool_call in tool_calls]
        normalized.append(item)
    return normalized


def _normalize_tool_call(tool_call: Any) -> Any:
    if not isinstance(tool_call, dict):
        return tool_call

    item = dict(tool_call)
    function = item.get("function")
    if isinstance(function, dict):
        normalized_function = dict(function)
        arguments = normalized_function.get("arguments")
        if arguments is None:
            normalized_function["arguments"] = "{}"
        elif not isinstance(arguments, str):
            normalized_function["arguments"] = json.dumps(arguments, ensure_ascii=False)
        item["function"] = normalized_function
    return item
