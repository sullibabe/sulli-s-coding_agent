from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from ..config.loader import ConfigError, DatabaseConfig, load_config, resolve_workspace
from ..models.qwen import QwenClient
from ..storage.db import create_engine, create_session_factory
from ..storage.models import Base, ConversationMessageRecord, ConversationRecord, ConversationSummaryRecord
from .tokenizer import Tokenizer, default_tokenizer


@dataclass(frozen=True, slots=True)
class PersistedConversationContext:
    """Context injected into the next agent run."""

    summary_text: str
    recent_messages: list[dict[str, str]]

    def render(self) -> str:
        parts: list[str] = []
        if self.summary_text:
            parts.append(f"Persistent structured summary:\n{self.summary_text}")
        if self.recent_messages:
            rendered = "\n".join(f"{item['role'].title()}: {item['content']}" for item in self.recent_messages)
            parts.append(f"Recent persisted messages:\n{rendered}")
        return "\n\n".join(parts)


@dataclass(frozen=True, slots=True)
class StructuredConversationSummary:
    """LLM-compressed memory that is safe to persist and re-inject."""

    summary_text: str
    summary_json: dict[str, Any]
    token_count: int


class ConversationMemoryStore:
    """Database-backed conversation memory.

    The store persists raw turns plus periodic structured summaries. It is kept
    separate from ConversationalCodingAgent so CLI chat can gracefully fall back
    to in-memory history when PostgreSQL is unavailable.
    """

    def __init__(
        self,
        *,
        database: DatabaseConfig,
        workspace_root: str | Path,
        conversation_key: str = "default",
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.database = database
        self.workspace_root = resolve_workspace(Path(workspace_root))
        self.workspace_key = str(self.workspace_root)
        self.conversation_key = conversation_key
        self.tokenizer = tokenizer or default_tokenizer()
        self.engine: AsyncEngine = create_engine(database)
        self.session_factory: async_sessionmaker[AsyncSession] = create_session_factory(self.engine)

    @classmethod
    def from_workspace(
        cls,
        workspace_root: str | Path,
        *,
        conversation_key: str = "default",
        tokenizer: Tokenizer | None = None,
    ) -> "ConversationMemoryStore":
        root = resolve_workspace(Path(workspace_root))
        config = load_config(root)
        return cls(database=config.database, workspace_root=root, conversation_key=conversation_key, tokenizer=tokenizer)

    async def close(self) -> None:
        await self.engine.dispose()

    async def ensure_schema(self) -> None:
        async with self.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    async def get_or_create_conversation(self, *, mode: str) -> ConversationRecord:
        async with self.session_factory() as session:
            statement = (
                insert(ConversationRecord)
                .values(workspace_root=self.workspace_key, external_id=self.conversation_key, mode=mode)
                .on_conflict_do_update(
                    constraint="uq_agent_conversations_workspace_external",
                    set_={"mode": mode, "updated_at": func.now()},
                )
                .returning(ConversationRecord)
            )
            result = await session.execute(statement)
            await session.commit()
            return result.scalar_one()

    async def append_message(
        self,
        *,
        conversation_id: int,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationMessageRecord:
        record = ConversationMessageRecord(
            conversation_id=conversation_id,
            role=role,
            content=content,
            token_count=self.tokenizer.count_text(content),
            message_metadata=metadata or {},
        )
        async with self.session_factory() as session:
            session.add(record)
            await session.commit()
            await session.refresh(record)
            return record

    async def latest_summary(self, conversation_id: int) -> ConversationSummaryRecord | None:
        async with self.session_factory() as session:
            result = await session.execute(
                select(ConversationSummaryRecord)
                .where(ConversationSummaryRecord.conversation_id == conversation_id)
                .order_by(ConversationSummaryRecord.id.desc())
                .limit(1)
            )
            return result.scalar_one_or_none()

    async def recent_messages_after_summary(
        self,
        conversation_id: int,
        *,
        limit: int,
    ) -> list[ConversationMessageRecord]:
        latest = await self.latest_summary(conversation_id)
        min_id = latest.up_to_message_id if latest else 0
        async with self.session_factory() as session:
            result = await session.execute(
                select(ConversationMessageRecord)
                .where(
                    ConversationMessageRecord.conversation_id == conversation_id,
                    ConversationMessageRecord.id > min_id,
                )
                .order_by(ConversationMessageRecord.id.desc())
                .limit(limit)
            )
            return list(reversed(result.scalars().all()))

    async def persisted_context(self, conversation_id: int, *, recent_limit: int) -> PersistedConversationContext:
        summary = await self.latest_summary(conversation_id)
        messages = await self.recent_messages_after_summary(conversation_id, limit=recent_limit)
        return PersistedConversationContext(
            summary_text=summary.summary_text if summary else "",
            recent_messages=[{"role": item.role, "content": item.content} for item in messages],
        )

    async def unsummarized_messages(
        self,
        conversation_id: int,
        *,
        limit: int | None = None,
    ) -> list[ConversationMessageRecord]:
        latest = await self.latest_summary(conversation_id)
        min_id = latest.up_to_message_id if latest else 0
        statement = (
            select(ConversationMessageRecord)
            .where(
                ConversationMessageRecord.conversation_id == conversation_id,
                ConversationMessageRecord.id > min_id,
            )
            .order_by(ConversationMessageRecord.id.asc())
        )
        if limit is not None:
            statement = statement.limit(limit)
        async with self.session_factory() as session:
            result = await session.execute(statement)
            return list(result.scalars().all())

    async def context_token_count(self, conversation_id: int) -> int:
        latest = await self.latest_summary(conversation_id)
        min_id = latest.up_to_message_id if latest else 0
        async with self.session_factory() as session:
            result = await session.execute(
                select(func.coalesce(func.sum(ConversationMessageRecord.token_count), 0)).where(
                    ConversationMessageRecord.conversation_id == conversation_id,
                    ConversationMessageRecord.id > min_id,
                )
            )
            raw_tokens = int(result.scalar_one())
        return raw_tokens + (latest.token_count if latest else 0)

    async def messages_for_compaction(
        self,
        conversation_id: int,
        *,
        keep_recent_messages: int,
    ) -> list[ConversationMessageRecord]:
        messages = await self.unsummarized_messages(conversation_id)
        if len(messages) <= keep_recent_messages:
            return []
        return messages[:-keep_recent_messages]

    async def save_summary(
        self,
        *,
        conversation_id: int,
        up_to_message_id: int,
        summary: StructuredConversationSummary,
    ) -> ConversationSummaryRecord:
        record = ConversationSummaryRecord(
            conversation_id=conversation_id,
            up_to_message_id=up_to_message_id,
            summary_text=summary.summary_text,
            summary_json=summary.summary_json,
            token_count=summary.token_count,
        )
        async with self.session_factory() as session:
            session.add(record)
            await session.commit()
            await session.refresh(record)
            return record

    async def clear(self) -> None:
        conversation = await self.get_or_create_conversation(mode="write")
        await self.clear_conversation(conversation.id)

    async def clear_conversation(self, conversation_id: int) -> None:
        async with self.session_factory() as session:
            await session.execute(
                delete(ConversationMessageRecord).where(
                    ConversationMessageRecord.conversation_id == conversation_id
                )
            )
            await session.execute(
                delete(ConversationSummaryRecord).where(
                    ConversationSummaryRecord.conversation_id == conversation_id
                )
            )
            await session.commit()


class ConversationSummarizer:
    """Compress conversation turns into a structured long-term summary."""

    def __init__(
        self,
        qwen: QwenClient,
        *,
        tokenizer: Tokenizer | None = None,
        max_summary_tokens: int = 1_200,
    ) -> None:
        self.qwen = qwen
        self.tokenizer = tokenizer or default_tokenizer()
        self.max_summary_tokens = max_summary_tokens

    async def summarize(
        self,
        *,
        previous_summary: str,
        messages: list[ConversationMessageRecord],
    ) -> StructuredConversationSummary:
        payload = {
            "previous_summary": previous_summary,
            "new_messages": [{"role": item.role, "content": item.content} for item in messages],
        }
        response = await self.qwen.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Compress a coding-agent conversation into durable structured memory. "
                        "Return JSON only with keys: summary, decisions, open_tasks, files, constraints, user_preferences."
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            tools=None,
            tool_choice=None,
            temperature=0.1,
            max_tokens=self.max_summary_tokens,
        )
        content = str(((response.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        summary_json = _parse_json_object(content)
        summary_text = _render_summary_text(summary_json)
        return StructuredConversationSummary(
            summary_text=summary_text,
            summary_json=summary_json,
            token_count=self.tokenizer.count_text(summary_text),
        )


def _parse_json_object(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {"summary": value}
        try:
            parsed = json.loads(value[start : end + 1])
        except json.JSONDecodeError:
            return {"summary": value}
    return parsed if isinstance(parsed, dict) else {"summary": str(parsed)}


def _render_summary_text(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    for key in ("summary", "decisions", "open_tasks", "files", "constraints", "user_preferences"):
        value = summary.get(key)
        if not value:
            continue
        if isinstance(value, list):
            rendered = "; ".join(str(item) for item in value)
        elif isinstance(value, dict):
            rendered = json.dumps(value, ensure_ascii=False)
        else:
            rendered = str(value)
        lines.append(f"{key}: {rendered}")
    return "\n".join(lines) or json.dumps(summary, ensure_ascii=False)


def try_create_memory_store(
    workspace_root: str | Path,
    *,
    conversation_key: str,
    tokenizer: Tokenizer | None = None,
) -> ConversationMemoryStore | None:
    """Create a store if config is available; return None for graceful fallback."""

    try:
        return ConversationMemoryStore.from_workspace(
            workspace_root,
            conversation_key=conversation_key,
            tokenizer=tokenizer,
        )
    except (ConfigError, OSError):
        return None
