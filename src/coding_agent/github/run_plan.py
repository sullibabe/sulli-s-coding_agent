from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ProjectType = Literal["python", "node", "java", "unknown"]
DependencyServiceType = Literal["redis", "postgres", "mysql"]


class DependencyServicePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: DependencyServiceType
    name: str
    image: str
    container_name: str
    internal_host: str
    internal_port: int
    env: dict[str, str] = Field(default_factory=dict)
    health_hint: str = ""


class ProjectRunPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_key: str
    repo_url: str
    full_name: str
    project_type: ProjectType
    project_dir: Path
    repo_dir: Path
    docker_image: str
    install_commands: list[str] = Field(default_factory=list)
    build_commands: list[str] = Field(default_factory=list)
    start_command: str | None = None
    container_port: int | None = None
    host_port: int | None = None
    readme_excerpt: str = ""
    package_files: list[str] = Field(default_factory=list)
    required_env: list[str] = Field(default_factory=list)
    sensitive_env: list[str] = Field(default_factory=list)
    env_values: dict[str, str] = Field(default_factory=dict)
    env_file: Path | None = None
    dependency_services: list[DependencyServicePlan] = Field(default_factory=list)
    docker_network: str | None = None
    warnings: list[str] = Field(default_factory=list)

    @property
    def can_install(self) -> bool:
        return bool(self.install_commands)

    @property
    def can_start(self) -> bool:
        return bool(self.start_command)

    def plan_path(self) -> Path:
        return self.project_dir / "run_plan.json"

    def env_report_path(self) -> Path:
        return self.project_dir / "env_report.json"

    def env_local_path(self) -> Path:
        return self.project_dir / "env.local"

    def logs_dir(self) -> Path:
        return self.project_dir / "logs"
