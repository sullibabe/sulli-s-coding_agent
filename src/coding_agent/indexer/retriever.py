from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    delete,
    func,
    select,
    text,
)
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import UserDefinedType

from ..config.loader import DatabaseConfig, load_config, resolve_workspace
from .chunker import CodeChunk, CodeChunker
from .embedder import DashScopeEmbedder, Embedder
from .scanner import ProjectFile, ProjectScanner

logger = logging.getLogger(__name__)


class Vector(UserDefinedType):
    cache_ok = True

    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions

    def get_col_spec(self, **kw: Any) -> str:
        return f"vector({self.dimensions})"

    def bind_processor(self, dialect: Any) -> Any:
        def process(value: list[float] | str | None) -> str | None:
            if value is None:
                return None
            if isinstance(value, str):
                return value
            return format_vector(value)

        return process

    def result_processor(self, dialect: Any, coltype: Any) -> Any:
        def process(value: Any) -> list[float] | None:
            if value is None:
                return None
            if isinstance(value, list):
                return [float(item) for item in value]
            text_value = str(value).strip().removeprefix("[").removesuffix("]")
            if not text_value:
                return []
            return [float(item) for item in text_value.split(",")]

        return process


class CodeIndexBase(DeclarativeBase):
    pass


class IndexedFileRecord(CodeIndexBase):
    __tablename__ = "agent_indexed_files"
    __table_args__ = (UniqueConstraint("workspace_root", "path", name="uq_agent_indexed_files_workspace_path"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    workspace_root: Mapped[str] = mapped_column(String(2048), nullable=False, index=True)
    path: Mapped[str] = mapped_column(String(2048), nullable=False, index=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    modified_ns: Mapped[int] = mapped_column(BigInteger, nullable=False)
    indexed_at: Mapped[Any] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    chunks: Mapped[list["CodeChunkRecord"]] = relationship(
        back_populates="file",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class CodeChunkRecord(CodeIndexBase):
    __tablename__ = "agent_code_chunks"
    __table_args__ = (
        UniqueConstraint(
            "workspace_root",
            "path",
            "content_hash",
            "start_line",
            "end_line",
            name="uq_agent_code_chunks_identity",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    file_id: Mapped[int] = mapped_column(ForeignKey("agent_indexed_files.id", ondelete="CASCADE"), nullable=False)
    workspace_root: Mapped[str] = mapped_column(String(2048), nullable=False, index=True)
    path: Mapped[str] = mapped_column(String(2048), nullable=False, index=True)
    kind: Mapped[str] = mapped_column(String(64), nullable=False)
    symbol: Mapped[str | None] = mapped_column(String(512), nullable=True)
    start_line: Mapped[int] = mapped_column(Integer, nullable=False)
    end_line: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    embedding: Mapped[list[float]] = mapped_column(Vector(1024), nullable=False)
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict, nullable=False)
    created_at: Mapped[Any] = mapped_column(DateTime(timezone=True), server_default=func.now())

    file: Mapped[IndexedFileRecord] = relationship(back_populates="chunks")


@dataclass(frozen=True, slots=True)
class IndexStats:
    scanned_files: int
    changed_files: int
    deleted_files: int
    indexed_chunks: int
    skipped_files: int

    def as_dict(self) -> dict[str, int]:
        return {
            "scanned_files": self.scanned_files,
            "changed_files": self.changed_files,
            "deleted_files": self.deleted_files,
            "indexed_chunks": self.indexed_chunks,
            "skipped_files": self.skipped_files,
        }


class CodeIndexer:
    def __init__(
        self,
        *,
        database: DatabaseConfig,
        workspace_root: str | Path,
        embedder: Embedder | None = None,
        scanner: ProjectScanner | None = None,
        chunker: CodeChunker | None = None,
    ) -> None:
        self.database = database
        self.workspace_root = resolve_workspace(Path(workspace_root))
        self.workspace_key = str(self.workspace_root)
        self.embedder = embedder or DashScopeEmbedder()
        self.scanner = scanner or ProjectScanner(self.workspace_root)
        self.chunker = chunker or CodeChunker()

        self.engine = create_async_engine(
            database.url,
            echo=database.echo,
            pool_size=database.pool_size,
            max_overflow=database.max_overflow,
        )
        self.session_factory = async_sessionmaker(self.engine, expire_on_commit=False)

    @classmethod
    def from_workspace(
        cls,
        workspace_root: str | Path | None = None,
        *,
        embedder: Embedder | None = None,
    ) -> "CodeIndexer":
        root = resolve_workspace(Path.cwd() if workspace_root is None else Path(workspace_root))
        config = load_config(root)
        return cls(database=config.database, workspace_root=root, embedder=embedder)

    async def close(self) -> None:
        await self.engine.dispose()

    async def setup_schema(self) -> None:
        if self.embedder.dimensions != 1024:
            raise ValueError(
                "CodeChunkRecord currently declares vector(1024). "
                f"Set DASHSCOPE_EMBEDDING_DIMENSIONS=1024 or adjust the model type; got {self.embedder.dimensions}."
            )

        async with self.engine.begin() as connection:
            await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await connection.run_sync(CodeIndexBase.metadata.create_all)
            await connection.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_agent_code_chunks_embedding "
                    "ON agent_code_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
                )
            )

    async def index_workspace(self) -> dict[str, int]:
        await self.setup_schema()
        scanned_files = self.scanner.scan()

        async with self.session_factory() as session:
            existing = await self._existing_files(session)
            scanned_paths = {file.relative_path for file in scanned_files}
            deleted_paths = sorted(set(existing) - scanned_paths)

            for path in deleted_paths:
                await self._delete_file(session, path)

            changed_files = [
                file
                for file in scanned_files
                if file.relative_path not in existing or existing[file.relative_path].content_hash != file.content_hash
            ]
            skipped_files = len(scanned_files) - len(changed_files)
            indexed_chunks = 0

            for file in changed_files:
                chunks = self.chunker.chunk_file(file.path, file.relative_path)
                if not chunks:
                    await self._upsert_file(session, file, chunks=[])
                    continue

                embeddings = await self.embedder.embed_batch([self._embedding_text(chunk) for chunk in chunks])
                await self._upsert_file(session, file, chunks=list(zip(chunks, embeddings)))
                indexed_chunks += len(chunks)

            await session.commit()

        stats = IndexStats(
            scanned_files=len(scanned_files),
            changed_files=len(changed_files),
            deleted_files=len(deleted_paths),
            indexed_chunks=indexed_chunks,
            skipped_files=skipped_files,
        )
        logger.info("code_index.index_workspace stats=%s", stats.as_dict())
        return stats.as_dict()

    async def _existing_files(self, session: AsyncSession) -> dict[str, IndexedFileRecord]:
        result = await session.execute(
            select(IndexedFileRecord).where(IndexedFileRecord.workspace_root == self.workspace_key)
        )
        return {record.path: record for record in result.scalars()}

    async def _delete_file(self, session: AsyncSession, path: str) -> None:
        await session.execute(
            delete(IndexedFileRecord).where(
                IndexedFileRecord.workspace_root == self.workspace_key,
                IndexedFileRecord.path == path,
            )
        )

    async def _upsert_file(
        self,
        session: AsyncSession,
        file: ProjectFile,
        *,
        chunks: Iterable[tuple[CodeChunk, list[float]]],
    ) -> None:
        await self._delete_file(session, file.relative_path)
        record = IndexedFileRecord(
            workspace_root=self.workspace_key,
            path=file.relative_path,
            content_hash=file.content_hash,
            size_bytes=file.size_bytes,
            modified_ns=file.modified_ns,
        )
        session.add(record)
        await session.flush()

        for chunk, embedding in chunks:
            session.add(
                CodeChunkRecord(
                    file_id=record.id,
                    workspace_root=self.workspace_key,
                    path=chunk.path,
                    kind=chunk.kind,
                    symbol=chunk.symbol,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    content=chunk.content,
                    content_hash=chunk.content_hash,
                    embedding=embedding,
                    chunk_metadata=chunk.metadata,
                )
            )

    def _embedding_text(self, chunk: CodeChunk) -> str:
        header = f"path: {chunk.path}\nkind: {chunk.kind}\nsymbol: {chunk.symbol or ''}\nlines: {chunk.start_line}-{chunk.end_line}"
        return f"{header}\n\n{chunk.content}"


class Retriever:
    def __init__(
        self,
        *,
        database: DatabaseConfig,
        workspace_root: str | Path,
        embedder: Embedder | None = None,
    ) -> None:
        self.database = database
        self.workspace_root = resolve_workspace(Path(workspace_root))
        self.workspace_key = str(self.workspace_root)
        self.embedder = embedder or DashScopeEmbedder()
        self.engine: AsyncEngine = create_async_engine(
            database.url,
            echo=database.echo,
            pool_size=database.pool_size,
            max_overflow=database.max_overflow,
        )

    @classmethod
    def from_workspace(
        cls,
        workspace_root: str | Path | None = None,
        *,
        embedder: Embedder | None = None,
    ) -> "Retriever":
        root = resolve_workspace(Path.cwd() if workspace_root is None else Path(workspace_root))
        config = load_config(root)
        return cls(database=config.database, workspace_root=root, embedder=embedder)

    async def close(self) -> None:
        await self.engine.dispose()

    async def retrieve(self, query: str, *, limit: int = 8) -> dict[str, Any]:
        query_embedding = await self.embedder.embed_text(query)
        vector = format_vector(query_embedding)

        statement = text(
            """
            SELECT
                id,
                path,
                kind,
                symbol,
                start_line,
                end_line,
                content,
                metadata,
                1 - (embedding <=> CAST(:query_embedding AS vector)) AS score
            FROM agent_code_chunks
            WHERE workspace_root = :workspace_root
            ORDER BY embedding <=> CAST(:query_embedding AS vector)
            LIMIT :limit
            """
        )

        async with self.engine.connect() as connection:
            result = await connection.execute(
                statement,
                {
                    "query_embedding": vector,
                    "workspace_root": self.workspace_key,
                    "limit": limit,
                },
            )
            rows = result.mappings().all()

        matches = [
            {
                "id": row["id"],
                "path": row["path"],
                "kind": row["kind"],
                "symbol": row["symbol"],
                "start_line": row["start_line"],
                "end_line": row["end_line"],
                "score": float(row["score"]),
                "content": row["content"],
                "metadata": row["metadata"] or {},
            }
            for row in rows
        ]

        return {
            "query": query,
            "workspace_root": self.workspace_key,
            "count": len(matches),
            "matches": matches,
        }


async def retrieve(
    query: str,
    *,
    workspace_root: str | Path | None = None,
    database: DatabaseConfig | None = None,
    embedder: Embedder | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    root = resolve_workspace(Path.cwd() if workspace_root is None else Path(workspace_root))
    config = database or load_config(root).database
    retriever = Retriever(database=config, workspace_root=root, embedder=embedder)
    try:
        return await retriever.retrieve(query, limit=limit)
    finally:
        await retriever.close()


def format_vector(values: list[float]) -> str:
    return "[" + ",".join(f"{float(value):.10g}" for value in values) + "]"
