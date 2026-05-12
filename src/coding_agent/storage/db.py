from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from sqlalchemy import Select, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from ..config.loader import DatabaseConfig
from .models import Base, WorkspaceRecord


def create_engine(config: DatabaseConfig) -> AsyncEngine:
    return create_async_engine(
        config.url,
        echo=config.echo,
        pool_size=config.pool_size,
        max_overflow=config.max_overflow,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


async def check_connection(engine: AsyncEngine) -> None:
    async with engine.connect() as connection:
        await connection.execute(text("select 1"))


async def create_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)


async def register_workspace(session: AsyncSession, workspace_root: Path) -> WorkspaceRecord:
    root = str(workspace_root.expanduser().resolve())
    statement = (
        insert(WorkspaceRecord)
        .values(root=root)
        .on_conflict_do_update(
            index_elements=[WorkspaceRecord.root],
            set_={"updated_at": func.now()},
        )
        .returning(WorkspaceRecord)
    )
    result = await session.execute(statement)
    await session.commit()
    return result.scalar_one()


async def get_workspace(session: AsyncSession, workspace_root: Path) -> WorkspaceRecord | None:
    statement: Select[tuple[WorkspaceRecord]] = select(WorkspaceRecord).where(
        WorkspaceRecord.root == str(workspace_root.expanduser().resolve())
    )
    result = await session.execute(statement)
    return result.scalar_one_or_none()


@asynccontextmanager
async def database_session(config: DatabaseConfig) -> AsyncIterator[AsyncSession]:
    engine = create_engine(config)
    session_factory = create_session_factory(engine)
    try:
        async with session_factory() as session:
            yield session
    finally:
        await engine.dispose()
