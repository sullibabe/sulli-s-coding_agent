from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from .store import ImprovementStore


class ImprovementCycleLocked(RuntimeError):
    pass


class FileCycleLock:
    """Cross-process single-cycle lock based on atomic O_EXCL creation."""

    def __init__(self, store: ImprovementStore, *, stale_seconds: float = 6 * 3600) -> None:
        self.path = store.locks_dir / "cycle.lock"
        self.stale_seconds = stale_seconds
        self._owned = False

    def __enter__(self) -> "FileCycleLock":
        self._remove_stale()
        payload = json.dumps(
            {"pid": os.getpid(), "created_at": datetime.now(UTC).isoformat()},
            ensure_ascii=False,
        ).encode("utf-8")
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise ImprovementCycleLocked("another improvement cycle is already running") from exc
        try:
            os.write(descriptor, payload)
        finally:
            os.close(descriptor)
        self._owned = True
        return self

    def __exit__(self, *_: object) -> None:
        if self._owned:
            self.path.unlink(missing_ok=True)
            self._owned = False

    def _remove_stale(self) -> None:
        try:
            age = time.time() - self.path.stat().st_mtime
        except FileNotFoundError:
            return
        if age > self.stale_seconds:
            self.path.unlink(missing_ok=True)


@contextmanager
def user_run_activity(store: ImprovementStore, *, kind: str = "conversation") -> Iterator[str]:
    """Mark a foreground run so scheduled improvement never competes with it."""

    activity_id = str(uuid4())
    path = store.activity_dir / f"{activity_id}.json"
    started_at = datetime.now(UTC).isoformat()
    path.write_text(
        json.dumps(
            {"id": activity_id, "kind": kind, "pid": os.getpid(), "started_at": started_at, "status": "active"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    try:
        yield activity_id
    finally:
        # Keep a small completion marker so the configured idle window starts
        # after the foreground request finishes, not when it starts.
        path.write_text(
            json.dumps(
                {
                    "id": activity_id,
                    "kind": kind,
                    "pid": os.getpid(),
                    "started_at": started_at,
                    "finished_at": datetime.now(UTC).isoformat(),
                    "status": "completed",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


def has_recent_user_activity(store: ImprovementStore, *, idle_seconds: float) -> bool:
    """Return true for active markers or recent task completion.

    Stale markers are removed after six hours so a crashed CLI process cannot
    permanently disable scheduled analysis.
    """

    now = time.time()
    for path in store.activity_dir.glob("*.json"):
        try:
            age = now - path.stat().st_mtime
        except FileNotFoundError:
            continue
        if age > 6 * 3600:
            path.unlink(missing_ok=True)
            continue
        try:
            status = json.loads(path.read_text(encoding="utf-8")).get("status")
        except (OSError, ValueError):
            status = "active"
        if status == "active" or age < idle_seconds:
            return True
    return False

