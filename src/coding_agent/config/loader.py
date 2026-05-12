from __future__ import annotations

import os
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DEFAULT_DATABASE_URL = "postgresql+asyncpg://postgres:postgres@localhost:5432/coding_agent"


class ConfigError(RuntimeError):
    """Raised when the workspace configuration cannot be loaded."""


class DatabaseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(default=DEFAULT_DATABASE_URL)
    echo: bool = False
    pool_size: int = Field(default=5, ge=1)
    max_overflow: int = Field(default=10, ge=0)

    @field_validator("url")
    @classmethod
    def validate_asyncpg_url(cls, value: str) -> str:
        if not value.startswith("postgresql+asyncpg://"):
            raise ValueError("database.url must start with 'postgresql+asyncpg://'")
        return value


class DockerNetworkPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allow_temporary_network: bool = True
    temporary_network: str = "bridge"

    @field_validator("temporary_network")
    @classmethod
    def validate_temporary_network(cls, value: str) -> str:
        if value != "bridge":
            raise ValueError("docker.network_policy.temporary_network must be 'bridge'")
        return value


class DockerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    image: str = "python:3.11"
    network: str = "none"
    network_policy: DockerNetworkPolicy = Field(default_factory=DockerNetworkPolicy)

    @field_validator("image")
    @classmethod
    def validate_image(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("docker.image must not be empty")
        return value

    @field_validator("network")
    @classmethod
    def validate_network(cls, value: str) -> str:
        if value != "none":
            raise ValueError("docker.network must be 'none'")
        return value


class WorkspaceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "coding-agent"
    root: Path
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("root", mode="before")
    @classmethod
    def expand_root(cls, value: str | Path) -> Path:
        return Path(value).expanduser().resolve()


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workspace: WorkspaceConfig
    database: DatabaseConfig
    docker: DockerConfig = Field(default_factory=DockerConfig)

    @classmethod
    def default(cls, workspace_root: Path, database_url: str | None = None) -> "AgentConfig":
        return cls(
            workspace=WorkspaceConfig(root=workspace_root),
            database=DatabaseConfig(url=database_url or environment_database_url()),
            docker=DockerConfig(),
        )


def environment_database_url() -> str:
    return os.getenv("AGENT_DATABASE_URL", DEFAULT_DATABASE_URL)


def resolve_workspace(path: Path | None = None) -> Path:
    return (path or Path.cwd()).expanduser().resolve()


def agent_dir_for(workspace_root: Path) -> Path:
    return workspace_root.expanduser().resolve() / ".agent"


def config_path_for(workspace_root: Path) -> Path:
    return agent_dir_for(workspace_root) / "config.toml"


def load_config(workspace_root: Path) -> AgentConfig:
    path = config_path_for(workspace_root)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")

    with path.open("rb") as file:
        raw = tomllib.load(file)

    try:
        return AgentConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid config file: {path}") from exc


def write_config(config: AgentConfig, workspace_root: Path, *, overwrite: bool = False) -> Path:
    path = config_path_for(workspace_root)
    if path.exists() and not overwrite:
        raise ConfigError(f"config file already exists: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_toml(config), encoding="utf-8")
    return path


def render_toml(config: AgentConfig) -> str:
    payload = config.model_dump(mode="json")
    workspace = payload["workspace"]
    database = payload["database"]
    docker = payload["docker"]

    return "\n".join(
        [
            "[workspace]",
            f'name = "{_toml_escape(workspace["name"])}"',
            f'root = "{_toml_escape(workspace["root"])}"',
            f'created_at = "{_toml_escape(workspace["created_at"])}"',
            "",
            "[database]",
            f'url = "{_toml_escape(database["url"])}"',
            f"echo = {_toml_bool(database['echo'])}",
            f"pool_size = {database['pool_size']}",
            f"max_overflow = {database['max_overflow']}",
            "",
            "[docker]",
            f"enabled = {_toml_bool(docker['enabled'])}",
            f'image = "{_toml_escape(docker["image"])}"',
            f'network = "{_toml_escape(docker["network"])}"',
            "",
            "[docker.network_policy]",
            f"allow_temporary_network = {_toml_bool(docker['network_policy']['allow_temporary_network'])}",
            f'temporary_network = "{_toml_escape(docker["network_policy"]["temporary_network"])}"',
            "",
        ]
    )


def _toml_bool(value: Any) -> str:
    return "true" if value else "false"


def _toml_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')
