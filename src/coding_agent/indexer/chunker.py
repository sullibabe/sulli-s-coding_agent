from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class CodeChunk:
    path: str
    kind: str
    symbol: str | None
    start_line: int
    end_line: int
    content: str
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)


class CodeChunker:
    def __init__(self, *, max_chunk_chars: int = 8_000, overlap_lines: int = 8) -> None:
        self.max_chunk_chars = max_chunk_chars
        self.overlap_lines = overlap_lines

    def chunk_file(self, path: Path, relative_path: str) -> list[CodeChunk]:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="replace")

        if path.suffix == ".py":
            chunks = self._chunk_python(text, relative_path)
            if chunks:
                return chunks

        return self._chunk_by_lines(text, relative_path, kind="file", symbol=None)

    def _chunk_python(self, text: str, relative_path: str) -> list[CodeChunk]:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return self._chunk_by_lines(text, relative_path, kind="file", symbol=None)

        lines = text.splitlines()
        chunks: list[CodeChunk] = []
        module_import_end = self._module_prelude_end(tree)

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                chunks.extend(self._chunk_ast_node(lines, relative_path, node, kind="class"))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                chunks.extend(self._chunk_ast_node(lines, relative_path, node, kind="function"))

        if not chunks:
            return self._chunk_by_lines(text, relative_path, kind="module", symbol=None)

        if module_import_end > 0:
            prelude = "\n".join(lines[:module_import_end]).strip()
            if prelude:
                chunks.insert(
                    0,
                    self._make_chunk(
                        path=relative_path,
                        kind="module_prelude",
                        symbol=None,
                        start_line=1,
                        end_line=module_import_end,
                        content=prelude,
                        metadata={"language": "python"},
                    ),
                )

        return chunks

    def _chunk_ast_node(
        self,
        lines: list[str],
        relative_path: str,
        node: ast.AST,
        *,
        kind: str,
    ) -> list[CodeChunk]:
        start_line = getattr(node, "lineno", 1)
        end_line = getattr(node, "end_lineno", start_line)
        symbol = getattr(node, "name", None)
        content = "\n".join(lines[start_line - 1 : end_line])

        if len(content) <= self.max_chunk_chars:
            return [
                self._make_chunk(
                    path=relative_path,
                    kind=kind,
                    symbol=symbol,
                    start_line=start_line,
                    end_line=end_line,
                    content=content,
                    metadata={"language": "python"},
                )
            ]

        chunks: list[CodeChunk] = []
        for index, split in enumerate(self._split_lines(content.splitlines(), start_line)):
            chunks.append(
                self._make_chunk(
                    path=relative_path,
                    kind=f"{kind}_part",
                    symbol=symbol,
                    start_line=split[0],
                    end_line=split[1],
                    content=split[2],
                    metadata={"language": "python", "part": index + 1},
                )
            )
        return chunks

    def _chunk_by_lines(self, text: str, relative_path: str, *, kind: str, symbol: str | None) -> list[CodeChunk]:
        lines = text.splitlines()
        if not lines:
            return []

        return [
            self._make_chunk(
                path=relative_path,
                kind=kind,
                symbol=symbol,
                start_line=start_line,
                end_line=end_line,
                content=content,
                metadata={},
            )
            for start_line, end_line, content in self._split_lines(lines, 1)
        ]

    def _split_lines(self, lines: list[str], first_line_number: int) -> list[tuple[int, int, str]]:
        chunks: list[tuple[int, int, str]] = []
        start_index = 0

        while start_index < len(lines):
            current: list[str] = []
            end_index = start_index

            while end_index < len(lines):
                next_line = lines[end_index]
                projected = "\n".join([*current, next_line])
                if current and len(projected) > self.max_chunk_chars:
                    break
                current.append(next_line)
                end_index += 1

            start_line = first_line_number + start_index
            end_line = first_line_number + end_index - 1
            chunks.append((start_line, end_line, "\n".join(current)))

            if end_index >= len(lines):
                break
            start_index = max(end_index - self.overlap_lines, start_index + 1)

        return chunks

    def _module_prelude_end(self, tree: ast.Module) -> int:
        end_line = 0
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                end_line = max(end_line, getattr(node, "end_lineno", getattr(node, "lineno", 0)))
                continue
            if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
                value = getattr(node.value, "value", None)
                if isinstance(value, str):
                    end_line = max(end_line, getattr(node, "end_lineno", getattr(node, "lineno", 0)))
                    continue
            break
        return end_line

    def _make_chunk(
        self,
        *,
        path: str,
        kind: str,
        symbol: str | None,
        start_line: int,
        end_line: int,
        content: str,
        metadata: dict[str, Any],
    ) -> CodeChunk:
        normalized = content.strip()
        digest = hashlib.sha256(
            f"{path}:{kind}:{symbol}:{start_line}:{end_line}:{normalized}".encode("utf-8")
        ).hexdigest()
        return CodeChunk(
            path=path,
            kind=kind,
            symbol=symbol,
            start_line=start_line,
            end_line=end_line,
            content=normalized,
            content_hash=digest,
            metadata=metadata,
        )
