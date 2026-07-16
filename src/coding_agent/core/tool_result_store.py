from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolResultArtifact:
    """Stable pointer to a complete tool result stored outside the model context."""

    artifact_id: str
    relative_path: str
    sha256: str
    size_bytes: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


class ToolResultStore:
    """Persist every full tool result atomically under the workspace's .agent directory."""

    def __init__(self, workspace_root: str | Path, results_dir: str | Path = ".agent/tool-results") -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        configured = Path(results_dir).expanduser()
        self.root = (configured if configured.is_absolute() else self.workspace_root / configured).resolve()
        try:
            self.root.relative_to(self.workspace_root)
        except ValueError as exc:
            raise ValueError("tool results directory must stay inside the workspace") from exc

    def save(
        self,
        *,
        run_id: str,
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
    ) -> ToolResultArtifact:
        safe_tool = re.sub(r"[^A-Za-z0-9_.-]+", "_", tool_name or "unknown")[:80]
        artifact_id = uuid.uuid4().hex
        directory = self.root / run_id
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{artifact_id}-{safe_tool}.json"
        payload = {
            "artifact_id": artifact_id,
            "run_id": run_id,
            "tool_call_id": tool_call_id,
            "tool": tool_name,
            "created_at": datetime.now(UTC).isoformat(),
            "arguments": arguments,
            "result": result,
        }
        body = json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8")
        temporary = target.with_suffix(f"{target.suffix}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_bytes(body)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        relative = target.relative_to(self.workspace_root).as_posix()
        return ToolResultArtifact(
            artifact_id=artifact_id,
            relative_path=relative,
            sha256=hashlib.sha256(body).hexdigest(),
            size_bytes=len(body),
        )
