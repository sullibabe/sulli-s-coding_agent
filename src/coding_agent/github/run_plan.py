from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ProjectType = Literal["python", "node", "java", "unknown"]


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

    def logs_dir(self) -> Path:
        return self.project_dir / "logs"
