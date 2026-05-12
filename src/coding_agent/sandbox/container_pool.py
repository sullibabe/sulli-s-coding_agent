from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from typing import Iterator

from .sandbox_manager import SandboxManager, SandboxManagerError


class ContainerPoolError(RuntimeError):
    """Raised when a container cannot be acquired from the pool."""


@dataclass(frozen=True, slots=True)
class ContainerPoolStats:
    max_size: int
    total_created: int
    available: int
    in_use: int

    def as_dict(self) -> dict[str, int]:
        return {
            "max_size": self.max_size,
            "total_created": self.total_created,
            "available": self.available,
            "in_use": self.in_use,
        }


class ContainerPool:
    def __init__(
        self,
        workspace_root: str | Path,
        *,
        image: str = "python:3.11",
        max_size: int = 2,
        prewarm_size: int = 0,
        docker_bin: str = "docker",
        container_workdir: str = "/app",
        user: str = "1000:1000",
        network: str = "none",
        name_prefix: str = "coding-agent-pool",
        create_timeout_seconds: float = 60.0,
    ) -> None:
        if max_size <= 0:
            raise ContainerPoolError("max_size must be greater than 0")
        if prewarm_size < 0:
            raise ContainerPoolError("prewarm_size must be >= 0")
        if prewarm_size > max_size:
            raise ContainerPoolError("prewarm_size must be <= max_size")

        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.image = image
        self.max_size = max_size
        self.docker_bin = docker_bin
        self.container_workdir = container_workdir
        self.user = user
        self.network = network
        self.name_prefix = name_prefix
        self.create_timeout_seconds = create_timeout_seconds

        self._available: Queue[SandboxManager] = Queue()
        self._all: set[SandboxManager] = set()
        self._in_use: set[SandboxManager] = set()
        self._lock = threading.Lock()
        self._closed = False

        if prewarm_size:
            self.prewarm(prewarm_size)

    def prewarm(self, count: int | None = None) -> None:
        target = self.max_size if count is None else count
        if target < 0:
            raise ContainerPoolError("prewarm count must be >= 0")

        for _ in range(target):
            with self._lock:
                if self._closed:
                    raise ContainerPoolError("container pool is closed")
                if len(self._all) >= self.max_size:
                    return

            manager = self._create_manager()
            with self._lock:
                self._all.add(manager)
                self._available.put(manager)

    def acquire(self, *, timeout_seconds: float | None = None) -> SandboxManager:
        with self._lock:
            if self._closed:
                raise ContainerPoolError("container pool is closed")

            try:
                manager = self._available.get_nowait()
            except Empty:
                manager = None

            if manager is not None:
                self._in_use.add(manager)
                return manager

            if len(self._all) < self.max_size:
                manager = self._create_manager()
                self._all.add(manager)
                self._in_use.add(manager)
                return manager

        try:
            manager = self._available.get(timeout=timeout_seconds)
        except Empty as exc:
            raise ContainerPoolError("timed out waiting for available container") from exc

        with self._lock:
            if self._closed:
                self._safe_destroy(manager)
                raise ContainerPoolError("container pool is closed")
            self._in_use.add(manager)
        return manager

    def release(self, manager: SandboxManager) -> None:
        with self._lock:
            if manager not in self._all:
                raise ContainerPoolError("container does not belong to this pool")
            if manager not in self._in_use:
                raise ContainerPoolError("container is not currently acquired")

            self._in_use.remove(manager)
            if self._closed:
                self._safe_destroy(manager)
                self._all.discard(manager)
                return

            self._available.put(manager)

    @contextmanager
    def lease(self, *, timeout_seconds: float | None = None) -> Iterator[SandboxManager]:
        manager = self.acquire(timeout_seconds=timeout_seconds)
        try:
            yield manager
        finally:
            self.release(manager)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            managers = list(self._all)
            self._all.clear()
            self._in_use.clear()

            while True:
                try:
                    self._available.get_nowait()
                except Empty:
                    break

        for manager in managers:
            self._safe_destroy(manager)

    def stats(self) -> ContainerPoolStats:
        with self._lock:
            return ContainerPoolStats(
                max_size=self.max_size,
                total_created=len(self._all),
                available=self._available.qsize(),
                in_use=len(self._in_use),
            )

    def _create_manager(self) -> SandboxManager:
        manager = SandboxManager(
            self.workspace_root,
            docker_bin=self.docker_bin,
            image=self.image,
            container_workdir=self.container_workdir,
            user=self.user,
            network=self.network,
            name_prefix=self.name_prefix,
        )
        manager.create(timeout_seconds=self.create_timeout_seconds)
        return manager

    def _safe_destroy(self, manager: SandboxManager) -> None:
        try:
            if manager.container is not None:
                manager.destroy()
        except SandboxManagerError:
            pass
