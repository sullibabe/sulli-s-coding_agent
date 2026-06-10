from __future__ import annotations

from sqlalchemy import text

from ..config.loader import ConfigError, config_path_for, load_config
from ..storage.db import check_connection, create_engine, create_session_factory, get_workspace
from .base import SkillCheck, SkillContext, SkillResult


class DatabaseDiagnosticsSkill:
    """Diagnose PostgreSQL configuration and runtime connectivity.

    This skill is intentionally read-only. It does not create databases, create
    tables, or install pgvector. Its job is to explain what is currently wrong
    and what the user should do next. Mutation belongs to init/index skills.
    """

    name = "database_diagnostics"
    description = "Check config.toml, asyncpg connectivity, metadata tables, and pgvector availability."

    async def run(self, context: SkillContext) -> SkillResult:
        checks: list[SkillCheck] = []
        recommendations: list[str] = []
        data: dict[str, object] = {"workspace_root": str(context.workspace_root)}

        config_path = config_path_for(context.workspace_root)
        data["config_path"] = str(config_path)

        if not config_path.exists():
            checks.append(
                SkillCheck(
                    name="config_file",
                    level="error",
                    message=".agent/config.toml was not found.",
                    detail={"path": str(config_path)},
                )
            )
            recommendations.append("Run `python -m coding_agent init` from the workspace root.")
            return self._result(checks, data=data, recommendations=recommendations)

        checks.append(
            SkillCheck(
                name="config_file",
                level="ok",
                message="config.toml exists.",
                detail={"path": str(config_path)},
            )
        )

        try:
            config = load_config(context.workspace_root)
        except ConfigError as exc:
            checks.append(
                SkillCheck(
                    name="config_parse",
                    level="error",
                    message="config.toml could not be parsed or validated.",
                    detail={"error": str(exc)},
                )
            )
            recommendations.append("Open .agent/config.toml and fix fields reported by Pydantic validation.")
            return self._result(checks, data=data, recommendations=recommendations)

        data["database_url"] = _redact_database_url(config.database.url)
        checks.append(
            SkillCheck(
                name="database_url",
                level="ok",
                message="database.url uses the SQLAlchemy asyncpg driver.",
                detail={"url": _redact_database_url(config.database.url)},
            )
        )

        engine = create_engine(config.database)
        session_factory = create_session_factory(engine)
        try:
            try:
                await check_connection(engine)
            except Exception as exc:
                checks.append(
                    SkillCheck(
                        name="database_connection",
                        level="error",
                        message="Could not connect to PostgreSQL.",
                        detail={"error": str(exc), "url": _redact_database_url(config.database.url)},
                    )
                )
                recommendations.extend(_connection_recommendations(str(exc)))
                return self._result(checks, data=data, recommendations=recommendations)

            checks.append(SkillCheck(name="database_connection", level="ok", message="PostgreSQL connection works."))

            async with engine.connect() as connection:
                version = (await connection.execute(text("select version()"))).scalar_one()
                current_database = (await connection.execute(text("select current_database()"))).scalar_one()
                vector_installed = bool(
                    (
                        await connection.execute(
                            text("select exists(select 1 from pg_extension where extname = 'vector')")
                        )
                    ).scalar_one()
                )
                workspace_table = (
                    await connection.execute(text("select to_regclass('public.agent_workspaces')"))
                ).scalar_one_or_none()
                index_table = (
                    await connection.execute(text("select to_regclass('public.agent_code_chunks')"))
                ).scalar_one_or_none()

            data.update(
                {
                    "postgres_version": str(version),
                    "current_database": str(current_database),
                    "pgvector_installed": vector_installed,
                    "workspace_table_exists": workspace_table is not None,
                    "index_table_exists": index_table is not None,
                }
            )

            checks.append(
                SkillCheck(
                    name="postgres_runtime",
                    level="ok",
                    message="PostgreSQL runtime metadata was read successfully.",
                    detail={"database": str(current_database), "version": str(version).splitlines()[0]},
                )
            )

            if vector_installed:
                checks.append(SkillCheck(name="pgvector_extension", level="ok", message="pgvector extension is installed."))
            else:
                checks.append(
                    SkillCheck(
                        name="pgvector_extension",
                        level="warn",
                        message="pgvector extension is not installed in the current database.",
                    )
                )
                recommendations.append("Enable pgvector with `CREATE EXTENSION IF NOT EXISTS vector;` before semantic retrieval.")

            if workspace_table is None:
                checks.append(
                    SkillCheck(
                        name="workspace_metadata_table",
                        level="warn",
                        message="agent_workspaces table does not exist yet.",
                    )
                )
                recommendations.append("Run `python -m coding_agent init` to create workspace metadata tables.")
            else:
                checks.append(
                    SkillCheck(name="workspace_metadata_table", level="ok", message="agent_workspaces table exists.")
                )
                try:
                    async with session_factory() as session:
                        workspace_record = await get_workspace(session, context.workspace_root)
                except Exception as exc:
                    checks.append(
                        SkillCheck(
                            name="workspace_record",
                            level="warn",
                            message="Could not read workspace registration.",
                            detail={"error": str(exc)},
                        )
                    )
                    recommendations.append("Re-run `python -m coding_agent init` if workspace registration is missing.")
                else:
                    data["workspace_registered"] = workspace_record is not None
                    if workspace_record is None:
                        checks.append(
                            SkillCheck(
                                name="workspace_record",
                                level="warn",
                                message="Current workspace is not registered in agent_workspaces.",
                            )
                        )
                        recommendations.append("Run `python -m coding_agent init` to register this workspace.")
                    else:
                        checks.append(
                            SkillCheck(
                                name="workspace_record",
                                level="ok",
                                message="Current workspace is registered.",
                                detail={"id": workspace_record.id},
                            )
                        )

            if index_table is None:
                checks.append(
                    SkillCheck(
                        name="code_index_table",
                        level="warn",
                        message="agent_code_chunks table does not exist yet.",
                    )
                )
                recommendations.append("Run the code-index build skill to create and populate index tables.")
            else:
                checks.append(SkillCheck(name="code_index_table", level="ok", message="agent_code_chunks table exists."))
        finally:
            await engine.dispose()

        return self._result(checks, data=data, recommendations=recommendations)

    def _result(
        self,
        checks: list[SkillCheck],
        *,
        data: dict[str, object],
        recommendations: list[str],
    ) -> SkillResult:
        return SkillResult(
            skill=self.name,
            ok=not any(check.level == "error" for check in checks),
            checks=checks,
            data=dict(data),
            recommendations=recommendations,
        )


def _connection_recommendations(error: str) -> list[str]:
    """Turn a raw driver error into concrete next checks."""

    lower = error.lower()
    recommendations = [
        "Verify PostgreSQL is running and reachable from this machine.",
        "Verify .agent/config.toml uses the correct host, port, database, username, and password.",
    ]
    if "connection refused" in lower or "connect call failed" in lower:
        recommendations.append("Check whether PostgreSQL is listening on the configured host and port.")
    if "does not exist" in lower:
        recommendations.append("Create the configured database or update database.url to an existing database.")
    if "password" in lower or "authentication" in lower:
        recommendations.append("Check the username/password in database.url.")
    return recommendations


def _redact_database_url(url: str) -> str:
    """Hide credentials while keeping enough information for troubleshooting."""

    if "@" not in url or "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    _, host_part = rest.rsplit("@", 1)
    return f"{scheme}://***:***@{host_part}"
