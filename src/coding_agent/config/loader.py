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


class GitHubConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    projects_dir: Path = Path(".agent/projects")
    clone_depth: int = Field(default=1, ge=1)
    allow_private: bool = False
    require_clone_confirm: bool = True
    require_install_confirm: bool = True
    require_start_confirm: bool = True

    @field_validator("projects_dir", mode="before")
    @classmethod
    def normalize_projects_dir(cls, value: str | Path) -> Path:
        return Path(value)


class MCPServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    command: str = ""
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    startup_timeout_seconds: float = Field(default=5.0, ge=0.1)

    @field_validator("command")
    @classmethod
    def validate_command(cls, value: str) -> str:
        value = value.strip()
        if value and any(char in value for char in ("|", "&", ";", ">", "<")):
            raise ValueError("mcp server command must be an executable path/name, not a shell command")
        return value


class MCPConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    servers: dict[str, MCPServerConfig] = Field(default_factory=dict)


class SubagentsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_parallel: int = Field(default=4, ge=1, le=8)
    max_steps: int = Field(default=6, ge=2, le=12)
    max_rework_rounds: int = Field(default=1, ge=0, le=3)
    validation_timeout_seconds: float = Field(default=120.0, ge=1.0, le=1800.0)
    max_output_chars: int = Field(default=20_000, ge=1_000, le=200_000)


class IntentConfig(BaseModel):
    """Settings for the four-layer local-first intent cascade."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    model: str = "qwen2.5-7b-instruct"
    timeout_seconds: float = Field(default=20.0, ge=1.0, le=120.0)
    fallback_to_rules: bool = True
    history_turns: int = Field(default=3, ge=0, le=20)
    vector_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    classifier_min_similarity: float = Field(default=0.70, ge=0.0, le=1.0)
    classifier_confidence_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    embedding_dimensions: int = Field(default=1024, ge=128, le=16_384)
    examples_path: Path = Path(".agent/intent-examples.jsonl")

    @field_validator("examples_path", mode="before")
    @classmethod
    def normalize_examples_path(cls, value: str | Path) -> Path:
        return Path(value)

    @field_validator("classifier_min_similarity")
    @classmethod
    def validate_classifier_threshold(cls, value: float, info: Any) -> float:
        vector_threshold = info.data.get("vector_threshold")
        if vector_threshold is not None and value > vector_threshold:
            raise ValueError("classifier_min_similarity must not exceed vector_threshold")
        return value

class ContextConfig(BaseModel):
    """Conversation and tool-artifact context policy."""

    model_config = ConfigDict(extra="forbid")

    max_context_tokens: int = Field(default=256 * 1024, ge=8_192, le=1_048_576)
    compression_trigger_tokens: int = Field(default=256 * 1024, ge=8_192, le=1_048_576)
    recent_turns_to_keep: int = Field(default=3, ge=1, le=20)
    summary_model: str = "qwen3.6-flash"
    max_summary_tokens: int = Field(default=2_000, ge=256, le=16_000)
    tool_results_dir: Path = Path(".agent/tool-results")
    recent_tool_results_to_keep: int = Field(default=3, ge=0, le=50)

    @field_validator("tool_results_dir", mode="before")
    @classmethod
    def normalize_tool_results_dir(cls, value: str | Path) -> Path:
        return Path(value)


class ImprovementConfig(BaseModel):
    """Policy for offline, approval-gated Agent self-improvement."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    auto_collect: bool = True
    data_dir: Path = Path(".agent/self-improvement")
    min_valid_failures: int = Field(default=10, ge=1, le=10_000)
    min_repeated_failures: int = Field(default=3, ge=2, le=100)
    max_events_per_cycle: int = Field(default=100, ge=1, le=10_000)
    idle_seconds: float = Field(default=600.0, ge=0.0, le=86_400.0)
    max_proposals_per_cycle: int = Field(default=1, ge=1, le=5)
    validation_timeout_seconds: float = Field(default=600.0, ge=10.0, le=3_600.0)

    @field_validator("data_dir", mode="before")
    @classmethod
    def normalize_data_dir(cls, value: str | Path) -> Path:
        return Path(value)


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
    github: GitHubConfig = Field(default_factory=GitHubConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    subagents: SubagentsConfig = Field(default_factory=SubagentsConfig)
    intent: IntentConfig = Field(default_factory=IntentConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    improvement: ImprovementConfig = Field(default_factory=ImprovementConfig)

    @classmethod
    def default(cls, workspace_root: Path, database_url: str | None = None) -> "AgentConfig":
        return cls(
            workspace=WorkspaceConfig(root=workspace_root),
            database=DatabaseConfig(url=database_url or environment_database_url()),
            docker=DockerConfig(),
            github=GitHubConfig(),
            mcp=MCPConfig(),
            subagents=SubagentsConfig(),
            intent=IntentConfig(),
            context=ContextConfig(),
            improvement=ImprovementConfig(),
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
    github = payload["github"]
    mcp = payload["mcp"]
    subagents = payload["subagents"]
    intent = payload["intent"]
    context = payload["context"]
    improvement = payload["improvement"]

    lines = [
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
        "[github]",
        f'projects_dir = "{_toml_escape(github["projects_dir"])}"',
        f"clone_depth = {github['clone_depth']}",
        f"allow_private = {_toml_bool(github['allow_private'])}",
        f"require_clone_confirm = {_toml_bool(github['require_clone_confirm'])}",
        f"require_install_confirm = {_toml_bool(github['require_install_confirm'])}",
        f"require_start_confirm = {_toml_bool(github['require_start_confirm'])}",
        "",
        "[mcp]",
        f"enabled = {_toml_bool(mcp['enabled'])}",
        "",
        "[subagents]",
        f"enabled = {_toml_bool(subagents['enabled'])}",
        f"max_parallel = {subagents['max_parallel']}",
        f"max_steps = {subagents['max_steps']}",
        f"max_rework_rounds = {subagents['max_rework_rounds']}",
        f"validation_timeout_seconds = {subagents['validation_timeout_seconds']}",
        f"max_output_chars = {subagents['max_output_chars']}",
        "",
        "[intent]",
        f"enabled = {_toml_bool(intent['enabled'])}",
        f'model = "{_toml_escape(intent["model"])}"',
        f"timeout_seconds = {intent['timeout_seconds']}",
        f"fallback_to_rules = {_toml_bool(intent['fallback_to_rules'])}",
f"history_turns = {intent['history_turns']}",
        f"vector_threshold = {intent['vector_threshold']}",
        f"classifier_min_similarity = {intent['classifier_min_similarity']}",
        f"classifier_confidence_threshold = {intent['classifier_confidence_threshold']}",
        f"embedding_dimensions = {intent['embedding_dimensions']}",
        f'examples_path = "{_toml_escape(intent["examples_path"])}"',
        "",
        "[context]",
        f"max_context_tokens = {context['max_context_tokens']}",
        f"compression_trigger_tokens = {context['compression_trigger_tokens']}",
        f"recent_turns_to_keep = {context['recent_turns_to_keep']}",
        f'summary_model = "{_toml_escape(context["summary_model"])}"',
        f"max_summary_tokens = {context['max_summary_tokens']}",
        f'tool_results_dir = "{_toml_escape(context["tool_results_dir"])}"',
        f"recent_tool_results_to_keep = {context['recent_tool_results_to_keep']}",
        "",
        "[improvement]",
        f"enabled = {_toml_bool(improvement['enabled'])}",
        f"auto_collect = {_toml_bool(improvement['auto_collect'])}",
        f'data_dir = "{_toml_escape(improvement["data_dir"])}"',
        f"min_valid_failures = {improvement['min_valid_failures']}",
        f"min_repeated_failures = {improvement['min_repeated_failures']}",
        f"max_events_per_cycle = {improvement['max_events_per_cycle']}",
        f"idle_seconds = {improvement['idle_seconds']}",
        f"max_proposals_per_cycle = {improvement['max_proposals_per_cycle']}",
        f"validation_timeout_seconds = {improvement['validation_timeout_seconds']}",
        "",
    ]

    for name, server in sorted(mcp["servers"].items()):
        lines.extend(
            [
                f"[mcp.servers.{_toml_key(name)}]",
                f"enabled = {_toml_bool(server['enabled'])}",
                f'command = "{_toml_escape(server["command"])}"',
                f"args = {_toml_list(server['args'])}",
                f"startup_timeout_seconds = {server['startup_timeout_seconds']}",
                "",
            ]
        )
        if server["env"]:
            lines.append(f"[mcp.servers.{_toml_key(name)}.env]")
            for key, value in sorted(server["env"].items()):
                lines.append(f'{_toml_key(key)} = "{_toml_escape(value)}"')
            lines.append("")

    return "\n".join(lines)


def _toml_bool(value: Any) -> str:
    return "true" if value else "false"


def _toml_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _toml_list(values: list[str]) -> str:
    return "[" + ", ".join(f'"{_toml_escape(str(value))}"' for value in values) + "]"


def _toml_key(value: str) -> str:
    if value.replace("_", "").replace("-", "").isalnum():
        return value
    return f'"{_toml_escape(value)}"'
