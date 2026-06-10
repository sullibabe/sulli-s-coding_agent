from __future__ import annotations

from typing import Any

from ..config.loader import ConfigError, load_config
from ..indexer import CodeIndexer, DeterministicEmbedder, ProjectScanner, Retriever
from ..indexer.embedder import Embedder, EmbeddingError
from .base import SkillCheck, SkillContext, SkillResult
from .db_diagnostics import DatabaseDiagnosticsSkill


class CodeIndexBuildSkill:
    """Build or refresh the code semantic index for a workspace.

    The skill wraps the lower-level scanner/chunker/embedder/retriever modules
    into a repeatable workflow. It does not duplicate indexing logic; it adds
    preflight checks, optional dry-run behavior, and a concise verification step.
    """

    name = "code_index_build"
    description = "Scan workspace files, chunk code, create embeddings, write pgvector index, and verify retrieval."

    def __init__(
        self,
        *,
        embedder: Embedder | None = None,
        use_local_embedder: bool = False,
        verify_query: str = "Where is the file search tool implemented?",
    ) -> None:
        # A deterministic embedder is useful for local smoke tests because it
        # avoids external API calls. It is not semantically meaningful, so real
        # retrieval quality still requires the production embedding provider.
        self.embedder = embedder or (DeterministicEmbedder() if use_local_embedder else None)
        self.verify_query = verify_query

    async def run(self, context: SkillContext) -> SkillResult:
        checks: list[SkillCheck] = []
        recommendations: list[str] = []
        data: dict[str, Any] = {"workspace_root": str(context.workspace_root), "dry_run": context.dry_run}

        try:
            config = load_config(context.workspace_root)
        except ConfigError as exc:
            checks.append(
                SkillCheck(
                    name="config",
                    level="error",
                    message="Workspace config could not be loaded.",
                    detail={"error": str(exc)},
                )
            )
            recommendations.append("Run `python -m coding_agent init` before building the code index.")
            return self._result(checks, data=data, recommendations=recommendations)

        checks.append(SkillCheck(name="config", level="ok", message="Workspace config loaded."))

        scanner = ProjectScanner(context.workspace_root)
        scanned_files = scanner.scan()
        data["scanned_files_preview"] = len(scanned_files)
        checks.append(
            SkillCheck(
                name="scan_preview",
                level="ok" if scanned_files else "warn",
                message=f"Scanner found {len(scanned_files)} indexable files.",
            )
        )
        if not scanned_files:
            recommendations.append("Check include/exclude globs if you expected source files to be indexed.")

        if context.dry_run:
            # Dry-run stops before schema creation or embedding calls. This lets
            # users validate workspace discovery without touching the database.
            checks.append(
                SkillCheck(
                    name="dry_run",
                    level="ok",
                    message="Dry-run requested; index tables and embeddings were not modified.",
                )
            )
            return self._result(checks, data=data, recommendations=recommendations)

        db_result = await DatabaseDiagnosticsSkill().run(context)
        data["database_diagnostics"] = db_result.as_dict()
        checks.extend(
            SkillCheck(
                name=f"database.{check.name}",
                level=check.level,
                message=check.message,
                detail=check.detail,
            )
            for check in db_result.checks
        )
        recommendations.extend(db_result.recommendations)
        if any(check.level == "error" for check in db_result.checks):
            recommendations.append("Fix database diagnostics errors before building the code index.")
            return self._result(checks, data=data, recommendations=_dedupe(recommendations))

        indexer = CodeIndexer(
            database=config.database,
            workspace_root=context.workspace_root,
            embedder=self.embedder,
            scanner=scanner,
        )
        try:
            try:
                stats = await indexer.index_workspace()
            except EmbeddingError as exc:
                checks.append(
                    SkillCheck(
                        name="embedding",
                        level="error",
                        message="Embedding generation failed.",
                        detail={"error": str(exc)},
                    )
                )
                recommendations.append(
                    "Check DASHSCOPE_API_KEY, DASHSCOPE_BASE_URL, network/proxy settings, or run with local embeddings for smoke tests."
                )
                return self._result(checks, data=data, recommendations=_dedupe(recommendations))
            except Exception as exc:
                checks.append(
                    SkillCheck(
                        name="index_workspace",
                        level="error",
                        message="Code index build failed.",
                        detail={"error": str(exc)},
                    )
                )
                recommendations.append("Inspect database connectivity, pgvector extension, and embedding configuration.")
                return self._result(checks, data=data, recommendations=_dedupe(recommendations))
        finally:
            await indexer.close()

        data["index_stats"] = stats
        checks.append(
            SkillCheck(
                name="index_workspace",
                level="ok",
                message="Code index build completed.",
                detail=stats,
            )
        )

        # A small retrieval smoke test catches common schema/vector issues after
        # indexing. It is not a quality benchmark; it only proves the retrieval
        # path can execute end-to-end.
        retriever = Retriever(database=config.database, workspace_root=context.workspace_root, embedder=self.embedder)
        try:
            try:
                retrieval = await retriever.retrieve(self.verify_query, limit=3)
            except Exception as exc:
                checks.append(
                    SkillCheck(
                        name="retrieve_smoke_test",
                        level="warn",
                        message="Index was built, but retrieval smoke test failed.",
                        detail={"error": str(exc), "query": self.verify_query},
                    )
                )
                recommendations.append("Run retrieve manually after checking embedding dimensions and pgvector schema.")
            else:
                data["retrieval_smoke_test"] = {
                    "query": self.verify_query,
                    "count": retrieval["count"],
                    "matches": [
                        {
                            "path": match["path"],
                            "kind": match["kind"],
                            "symbol": match["symbol"],
                            "score": match["score"],
                        }
                        for match in retrieval["matches"]
                    ],
                }
                checks.append(
                    SkillCheck(
                        name="retrieve_smoke_test",
                        level="ok" if retrieval["count"] else "warn",
                        message=f"Retrieval smoke test returned {retrieval['count']} matches.",
                        detail={"query": self.verify_query},
                    )
                )
        finally:
            await retriever.close()

        return self._result(checks, data=data, recommendations=_dedupe(recommendations))

    def _result(
        self,
        checks: list[SkillCheck],
        *,
        data: dict[str, Any],
        recommendations: list[str],
    ) -> SkillResult:
        return SkillResult(
            skill=self.name,
            ok=not any(check.level == "error" for check in checks),
            checks=checks,
            data=data,
            recommendations=recommendations,
        )


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result
