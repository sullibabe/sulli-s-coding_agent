from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from .models import CycleRecord, FailureEvent, ImprovementProposal

ModelT = TypeVar("ModelT", bound=BaseModel)


class ImprovementStore:
    """Filesystem store for control-plane data, separate from source files.

    JSON files make failed runs inspectable even when PostgreSQL is unavailable.
    Atomic replacement prevents a process interruption from leaving partial JSON.
    """

    def __init__(self, workspace_root: str | Path, relative_dir: str | Path = ".agent/self-improvement") -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        relative = Path(relative_dir)
        self.root = relative if relative.is_absolute() else self.workspace_root / relative
        self.failures_dir = self.root / "failures"
        self.proposals_dir = self.root / "proposals"
        self.runs_dir = self.root / "runs"
        self.locks_dir = self.root / "locks"
        self.activity_dir = self.root / "activity"
        for directory in (
            self.failures_dir,
            self.proposals_dir,
            self.runs_dir,
            self.locks_dir,
            self.activity_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def save_failure(self, event: FailureEvent) -> Path:
        path = self.failures_dir / f"{event.created_at:%Y%m%dT%H%M%S}-{event.id}.json"
        self._write_model(path, event)
        return path

    def list_failures(self) -> list[FailureEvent]:
        return self._load_many(self.failures_dir, FailureEvent)

    def update_failure(self, event: FailureEvent) -> Path:
        matches = list(self.failures_dir.glob(f"*-{event.id}.json"))
        if not matches:
            return self.save_failure(event)
        self._write_model(matches[0], event)
        return matches[0]

    def save_proposal(self, proposal: ImprovementProposal) -> Path:
        path = self.proposals_dir / f"{proposal.id}.json"
        self._write_model(path, proposal)
        return path

    def load_proposal(self, proposal_id: str) -> ImprovementProposal:
        path = self.proposals_dir / f"{_safe_id(proposal_id)}.json"
        if not path.exists():
            raise FileNotFoundError(f"improvement proposal not found: {proposal_id}")
        return ImprovementProposal.model_validate_json(path.read_text(encoding="utf-8"))

    def list_proposals(self) -> list[ImprovementProposal]:
        return self._load_many(self.proposals_dir, ImprovementProposal)

    def save_cycle(self, cycle: CycleRecord) -> Path:
        path = self.runs_dir / f"{cycle.id}.json"
        self._write_model(path, cycle)
        return path

    def latest_cycle(self) -> CycleRecord | None:
        items = self._load_many(self.runs_dir, CycleRecord)
        return max(items, key=lambda item: item.started_at, default=None)

    def _load_many(self, directory: Path, model: type[ModelT]) -> list[ModelT]:
        items: list[ModelT] = []
        for path in sorted(directory.glob("*.json")):
            try:
                items.append(model.model_validate_json(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                # A corrupt record is isolated; it must not stop collection for
                # unrelated runs. Operators can inspect the original file.
                continue
        return items

    @staticmethod
    def _write_model(path: Path, value: BaseModel) -> None:
        payload: dict[str, Any] = value.model_dump(mode="json")
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)


def _safe_id(value: str) -> str:
    if not value or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in value):
        raise ValueError("invalid proposal id")
    return value

