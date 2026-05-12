from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails."""


class Embedder(Protocol):
    dimensions: int

    async def embed_text(self, text: str) -> list[float]:
        ...

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        ...


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    api_key: str
    model: str = "text-embedding-v4"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    dimensions: int = 1024
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0

    @classmethod
    def from_env(cls) -> "EmbeddingConfig":
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise EmbeddingError("DASHSCOPE_API_KEY is not set")

        return cls(
            api_key=api_key,
            model=os.getenv("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v4"),
            base_url=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            dimensions=int(os.getenv("DASHSCOPE_EMBEDDING_DIMENSIONS", "1024")),
            timeout_seconds=float(os.getenv("DASHSCOPE_TIMEOUT", "60.0")),
            max_retries=int(os.getenv("DASHSCOPE_MAX_RETRIES", "3")),
            retry_backoff_seconds=float(os.getenv("DASHSCOPE_RETRY_BACKOFF", "1.0")),
        )


class DashScopeEmbedder:
    def __init__(self, config: EmbeddingConfig | None = None, *, batch_size: int = 16) -> None:
        self.config = config or EmbeddingConfig.from_env()
        self.dimensions = self.config.dimensions
        self.batch_size = batch_size

    async def embed_text(self, text: str) -> list[float]:
        embeddings = await self.embed_batch([text])
        return embeddings[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        results: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = await asyncio.to_thread(self._post_embeddings, batch)
            results.extend(self._parse_embeddings(response, expected=len(batch)))
        return results

    def _post_embeddings(self, texts: list[str]) -> dict[str, Any]:
        last_error: EmbeddingError | None = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                return self._post_embeddings_once(texts)
            except EmbeddingError as exc:
                last_error = exc
                if attempt >= self.config.max_retries:
                    break
                time.sleep(self.config.retry_backoff_seconds * (2 ** (attempt - 1)))

        assert last_error is not None
        raise last_error

    def _post_embeddings_once(self, texts: list[str]) -> dict[str, Any]:
        url = f"{self.config.base_url.rstrip('/')}/embeddings"
        payload = {
            "model": self.config.model,
            "input": texts,
            "dimensions": self.config.dimensions,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            url=url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "coding-agent/0.1.0",
            },
        )

        try:
            with urlopen(request, timeout=self.config.timeout_seconds) as response:
                response_body = response.read().decode("utf-8")
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise EmbeddingError(f"embedding request failed with HTTP {exc.code}: {error_body}") from exc
        except URLError as exc:
            raise EmbeddingError(
                "embedding request failed before receiving an HTTP response: "
                f"{exc.reason}. url={url}, model={self.config.model}, dimensions={self.config.dimensions}. "
                "Check network/proxy/TLS interception and DASHSCOPE_BASE_URL."
            ) from exc
        except TimeoutError as exc:
            raise EmbeddingError(f"embedding request timed out after {self.config.timeout_seconds} seconds") from exc

        try:
            return json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise EmbeddingError(f"embedding response is invalid JSON: {response_body[:500]}") from exc

    def _parse_embeddings(self, response: dict[str, Any], *, expected: int) -> list[list[float]]:
        data = response.get("data")
        if not isinstance(data, list):
            raise EmbeddingError(f"embedding response missing data list: {response}")

        ordered = sorted(data, key=lambda item: item.get("index", 0))
        embeddings: list[list[float]] = []
        for item in ordered:
            embedding = item.get("embedding")
            if not isinstance(embedding, list):
                raise EmbeddingError(f"embedding item missing vector: {item}")
            vector = [float(value) for value in embedding]
            if len(vector) != self.dimensions:
                raise EmbeddingError(f"expected embedding dimension {self.dimensions}, got {len(vector)}")
            embeddings.append(vector)

        if len(embeddings) != expected:
            raise EmbeddingError(f"expected {expected} embeddings, got {len(embeddings)}")
        return embeddings


class DeterministicEmbedder:
    """Local deterministic embedder for database/indexer validation only.

    It does not provide semantic similarity. Use DashScopeEmbedder for real retrieval quality.
    """

    def __init__(self, dimensions: int = 1024) -> None:
        self.dimensions = dimensions

    async def embed_text(self, text: str) -> list[float]:
        embeddings = await self.embed_batch([text])
        return embeddings[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        values: list[float] = []
        seed = text.encode("utf-8")
        counter = 0
        while len(values) < self.dimensions:
            digest = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
            values.extend((byte - 127.5) / 127.5 for byte in digest)
            counter += 1

        vector = values[: self.dimensions]
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]
