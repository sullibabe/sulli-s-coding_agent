from __future__ import annotations

from typing import Any

from ...github import GitHubProjectRunner
from ...github.runner import GitHubRunnerError
from .base import ToolExecutionContext, tool_error


class GitHubToolSubagent:
    """Public repository preparation capability."""

    names = frozenset({"github_prepare"})

    def execute(self, name: str, arguments: dict[str, Any], context: ToolExecutionContext) -> dict[str, Any]:
        if context.mode == "readonly":
            return tool_error(name, "tool_not_allowed", "github_prepare is disabled in readonly mode")
        url = arguments.get("url")
        if not isinstance(url, str) or not url:
            return tool_error(name, "invalid_arguments", "github_prepare requires url")
        try:
            plan = GitHubProjectRunner(context.workspace_root, console=context.console).prepare(
                url,
                force=bool(arguments.get("force", False)),
                confirm=False,
            )
        except GitHubRunnerError as exc:
            return tool_error(name, "github_prepare_failed", str(exc))
        except Exception as exc:
            return tool_error(name, "github_prepare_failed", str(exc))
        return {
            "ok": True,
            "tool": name,
            "status": "ok",
            "data": _project_run_plan_data(plan),
        }


def _project_run_plan_data(plan: Any) -> dict[str, Any]:
    return {
        "project_key": plan.project_key,
        "full_name": plan.full_name,
        "project_type": plan.project_type,
        "repo_dir": str(plan.repo_dir),
        "plan_path": str(plan.plan_path()),
        "env_file": str(plan.env_local_path()),
        "docker_image": plan.docker_image,
        "install_commands": list(plan.install_commands),
        "build_commands": list(plan.build_commands),
        "start_command": plan.start_command,
        "host_port": plan.host_port,
        "container_port": plan.container_port,
        "required_env": list(plan.required_env),
        "sensitive_env": list(plan.sensitive_env),
        "dependency_services": [service.model_dump(mode="json") for service in plan.dependency_services],
        "warnings": list(plan.warnings),
    }
