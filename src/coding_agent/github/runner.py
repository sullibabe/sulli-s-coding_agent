from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from rich.console import Console
from rich.prompt import Confirm

from ..config.loader import AgentConfig, ConfigError, GitHubConfig, load_config
from ..sandbox.docker_runner import DockerRunner, DockerRunnerError, DockerRunResult
from .detector import detect_project
from .env_config import enrich_plan_env, load_env_file, write_env_files
from .log_analyzer import analyze_log, write_analysis
from .ports import PortAllocationError, allocate_host_port
from .repo_url import GitHubRepoRef, GitHubUrlError, parse_github_url
from .run_plan import ProjectRunPlan
from .services import DependencyServiceError, enrich_plan_services, start_dependency_services


class GitHubRunnerError(RuntimeError):
    """Raised when a GitHub project cannot be prepared, installed, or started."""


@dataclass(frozen=True, slots=True)
class CloneResult:
    repo: GitHubRepoRef
    project_dir: Path
    repo_dir: Path
    command: list[str]
    stdout: str
    stderr: str


@dataclass(frozen=True, slots=True)
class InstallResult:
    plan: ProjectRunPlan
    commands: tuple[str, ...]
    results: tuple[DockerRunResult, ...]
    log_path: Path

    @property
    def ok(self) -> bool:
        return all((not result.timed_out) and result.returncode == 0 for result in self.results)


@dataclass(frozen=True, slots=True)
class StartResult:
    plan: ProjectRunPlan
    container_name: str
    container_id: str
    docker_command: list[str]
    log_path: Path

    @property
    def local_url(self) -> str | None:
        if self.plan.host_port is None:
            return None
        return f"http://localhost:{self.plan.host_port}"


class GitHubProjectRunner:
    """Prepare and run public GitHub projects inside a Docker sandbox."""

    def __init__(self, workspace_root: str | Path, *, console: Console | None = None) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.console = console or Console()
        self.config = self._load_config()
        self.github_config = self.config.github

    def prepare(self, url: str, *, force: bool = False, confirm: bool | None = None) -> ProjectRunPlan:
        repo = parse_github_url(url)
        if not self.github_config.allow_private and not url.startswith("https://github.com/"):
            raise GitHubRunnerError("only public GitHub https URLs are supported")

        clone_result = self._clone(repo, force=force, confirm=confirm)
        plan = detect_project(repo, clone_result.project_dir, clone_result.repo_dir)
        plan = enrich_plan_env(plan)
        plan = enrich_plan_services(plan)
        self._write_plan(plan)
        return plan

    def install(
        self,
        project: str,
        *,
        timeout_seconds: float = 600.0,
        confirm: bool | None = None,
    ) -> InstallResult:
        plan = self.load_plan(project)
        if not plan.install_commands:
            raise GitHubRunnerError("no install commands were detected for this project")

        if self._needs_confirmation(confirm, self.github_config.require_install_confirm):
            self._print_install_summary(plan)
            if not Confirm.ask("Install dependencies in Docker?", default=False):
                raise GitHubRunnerError("dependency installation declined by user")

        results = self._run_docker_commands(
            plan,
            plan.install_commands,
            timeout_seconds=timeout_seconds,
            log_name="install.log",
            network="bridge",
        )
        install_result = InstallResult(
            plan=plan,
            commands=tuple(plan.install_commands),
            results=tuple(results),
            log_path=plan.logs_dir() / "install.log",
        )
        if not install_result.ok:
            self._raise_with_analysis("install", install_result.log_path, "dependency installation failed")
        return install_result

    def build(
        self,
        project: str,
        *,
        timeout_seconds: float = 600.0,
        confirm: bool | None = None,
    ) -> InstallResult:
        plan = self.load_plan(project)
        if not plan.build_commands:
            return InstallResult(plan=plan, commands=(), results=(), log_path=plan.logs_dir() / "build.log")

        if self._needs_confirmation(confirm, True):
            self._print_command_summary(plan, "Build commands", plan.build_commands)
            if not Confirm.ask("Run build commands in Docker?", default=False):
                raise GitHubRunnerError("build declined by user")

        results = self._run_docker_commands(
            plan,
            plan.build_commands,
            timeout_seconds=timeout_seconds,
            log_name="build.log",
            network="bridge",
        )
        build_result = InstallResult(
            plan=plan,
            commands=tuple(plan.build_commands),
            results=tuple(results),
            log_path=plan.logs_dir() / "build.log",
        )
        if not build_result.ok:
            self._raise_with_analysis("build", build_result.log_path, "build failed")
        return build_result

    def start(
        self,
        project: str,
        *,
        host_port: int | None = None,
        confirm: bool | None = None,
    ) -> StartResult:
        plan = self.load_plan(project)
        if not plan.start_command:
            raise GitHubRunnerError("no start command was detected for this project")

        if host_port is not None:
            plan.host_port = host_port
            self._write_plan(plan)

        self._allocate_start_port(plan)

        if self._needs_confirmation(confirm, self.github_config.require_start_confirm):
            self._print_start_summary(plan)
            if not Confirm.ask("Start this project in Docker?", default=False):
                raise GitHubRunnerError("project start declined by user")

        try:
            start_dependency_services(plan, console=self.console, confirm=bool(plan.dependency_services))
        except DependencyServiceError as exc:
            raise GitHubRunnerError(f"dependency service start failed: {exc}") from exc
        self._write_plan(plan)
        return self._start_container(plan)

    def run(
        self,
        url: str,
        *,
        force: bool = False,
        install: bool = True,
        build: bool = False,
        host_port: int | None = None,
        timeout_seconds: float = 600.0,
    ) -> StartResult:
        plan = self.prepare(url, force=force)
        if install:
            self.install(plan.project_key, timeout_seconds=timeout_seconds)
        if build:
            self.build(plan.project_key, timeout_seconds=timeout_seconds)
        return self.start(plan.project_key, host_port=host_port)

    def load_plan(self, project: str) -> ProjectRunPlan:
        key = self._project_key(project)
        path = self.projects_root() / key / "run_plan.json"
        if not path.exists():
            raise GitHubRunnerError(f"project is not prepared: {project}")
        return ProjectRunPlan.model_validate_json(path.read_text(encoding="utf-8"))

    def projects_root(self) -> Path:
        projects_dir = self.github_config.projects_dir
        if not projects_dir.is_absolute():
            projects_dir = self.workspace_root / projects_dir
        return projects_dir.expanduser().resolve()

    def _clone(self, repo: GitHubRepoRef, *, force: bool, confirm: bool | None) -> CloneResult:
        project_dir = self.projects_root() / repo.project_key
        repo_dir = project_dir / "repo"
        logs_dir = project_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        clone_log = logs_dir / "clone.log"

        if repo_dir.exists():
            if not force:
                return CloneResult(repo, project_dir, repo_dir, [], "", "repo already exists; clone skipped")
            self._assert_project_dir(project_dir)
            shutil.rmtree(project_dir)
            logs_dir.mkdir(parents=True, exist_ok=True)

        if self._needs_confirmation(confirm, self.github_config.require_clone_confirm):
            self._print_clone_summary(repo, project_dir)
            if not Confirm.ask("Clone this public GitHub repository?", default=False):
                raise GitHubRunnerError("clone declined by user")

        project_dir.mkdir(parents=True, exist_ok=True)
        command = ["git", "clone", "--depth", str(self.github_config.clone_depth)]
        if repo.branch:
            command.extend(["--branch", repo.branch])
        command.extend([repo.clone_url, str(repo_dir)])

        started = time.monotonic()
        completed = subprocess.run(
            command,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        clone_log.write_text(
            _format_host_command_log(command, completed.returncode, completed.stdout, completed.stderr, started),
            encoding="utf-8",
        )
        if completed.returncode != 0:
            raise GitHubRunnerError(f"git clone failed; see {clone_log}")

        return CloneResult(
            repo=repo,
            project_dir=project_dir,
            repo_dir=repo_dir,
            command=command,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )

    def _run_docker_commands(
        self,
        plan: ProjectRunPlan,
        commands: list[str],
        *,
        timeout_seconds: float,
        log_name: str,
        network: str,
    ) -> list[DockerRunResult]:
        plan.logs_dir().mkdir(parents=True, exist_ok=True)
        log_path = plan.logs_dir() / log_name
        runner = DockerRunner(
            plan.repo_dir,
            network=network,
            max_output_chars=50_000,
        )

        results: list[DockerRunResult] = []
        with log_path.open("w", encoding="utf-8") as log_file:
            for command in commands:
                self.console.print(f"[bold]Docker:[/bold] {command}")
                try:
                    result = runner.run(
                        image=plan.docker_image,
                        command=command,
                        timeout_seconds=timeout_seconds,
                        env={**_dependency_cache_env(), **_runtime_env(plan)},
                        read_only=False,
                    )
                except DockerRunnerError as exc:
                    raise GitHubRunnerError(str(exc)) from exc

                results.append(result)
                log_file.write(_format_docker_result(command, result))
                log_file.flush()
                if result.timed_out or result.returncode != 0:
                    break
        return results

    def _start_container(self, plan: ProjectRunPlan) -> StartResult:
        plan.logs_dir().mkdir(parents=True, exist_ok=True)
        log_path = plan.logs_dir() / "run.log"
        container_name = f"coding-agent-{plan.project_key}-{uuid4().hex[:8]}"[:63]
        docker_command = [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "--network",
            plan.docker_network or "bridge",
            "--user",
            "1000:1000",
            "--workdir",
            "/app",
            "--security-opt",
            "no-new-privileges",
            "--cap-drop",
            "ALL",
            "--env",
            "HOME=/tmp",
            "--env",
            "PIP_CACHE_DIR=/tmp/pip-cache",
            "--env",
            "npm_config_cache=/tmp/npm-cache",
            "--env",
            "MAVEN_CONFIG=/tmp/.m2",
            "--env",
            "GRADLE_USER_HOME=/tmp/gradle",
        ]
        for key, value in sorted(_runtime_env(plan).items()):
            docker_command.extend(["--env", f"{key}={value}"])

        docker_command.extend(
            [
                "--mount",
                f"type=bind,source={plan.repo_dir},target=/app,rw",
            ]
        )

        if plan.host_port and plan.container_port:
            docker_command.extend(["-p", f"{plan.host_port}:{plan.container_port}"])

        docker_command.extend([plan.docker_image, "/bin/sh", "-lc", plan.start_command or ""])
        started = time.monotonic()
        completed = subprocess.run(
            docker_command,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        container_id = completed.stdout.strip()
        log_path.write_text(
            _format_host_command_log(docker_command, completed.returncode, completed.stdout, completed.stderr, started)
            + f"\nFollow logs: docker logs -f {container_name}\n"
            + f"Stop: docker stop {container_name}\n"
            + f"Remove after stop: docker rm {container_name}\n",
            encoding="utf-8",
        )
        if completed.returncode != 0:
            self._raise_with_analysis("start", log_path, "docker start failed")

        self._check_container_alive(container_name, log_path)

        return StartResult(
            plan=plan,
            container_name=container_name,
            container_id=container_id,
            docker_command=docker_command,
            log_path=log_path,
        )

    def _write_plan(self, plan: ProjectRunPlan) -> None:
        plan.project_dir.mkdir(parents=True, exist_ok=True)
        plan.logs_dir().mkdir(parents=True, exist_ok=True)
        write_env_files(plan)
        plan.plan_path().write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        plan.env_report_path().write_text(
            json.dumps(
                {
                    "required_env": plan.required_env,
                    "generated_env": plan.env_values,
                    "sensitive_env": plan.sensitive_env,
                    "env_file": str(plan.env_local_path()),
                    "dependency_services": [service.model_dump(mode="json") for service in plan.dependency_services],
                    "docker_network": plan.docker_network,
                    "note": (
                        "Sensitive values are not generated automatically. "
                        "Edit env.local manually if required."
                    ),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def _allocate_start_port(self, plan: ProjectRunPlan) -> None:
        if plan.host_port is None or plan.container_port is None:
            return

        original_port = plan.host_port
        try:
            allocated = allocate_host_port(original_port)
        except PortAllocationError as exc:
            raise GitHubRunnerError(str(exc)) from exc

        if allocated != original_port:
            self.console.print(
                f"[yellow]Host port {original_port} is occupied; using {allocated} instead.[/yellow]"
            )
            plan.host_port = allocated
            warning = f"Host port {original_port} was occupied; auto-selected {allocated}."
            if warning not in plan.warnings:
                plan.warnings.append(warning)
            self._write_plan(plan)

    def _check_container_alive(self, container_name: str, log_path: Path) -> None:
        time.sleep(2)
        completed = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", container_name],
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode != 0:
            with log_path.open("a", encoding="utf-8") as log_file:
                log_file.write("\n[inspect stderr]\n")
                log_file.write(completed.stderr)
            self._raise_with_analysis("start", log_path, "container status check failed")

        if completed.stdout.strip().lower() == "true":
            return

        logs = subprocess.run(
            ["docker", "logs", container_name],
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write("\n[container exited shortly after start]\n")
            log_file.write("\n[container stdout]\n")
            log_file.write(logs.stdout)
            log_file.write("\n[container stderr]\n")
            log_file.write(logs.stderr)
            log_file.write(f"\nCleanup: docker rm {container_name}\n")
        self._raise_with_analysis("start", log_path, "container exited shortly after start")

    def _raise_with_analysis(self, stage: str, log_path: Path, message: str) -> None:
        analysis = analyze_log(stage, log_path)
        analysis_path = write_analysis(analysis, log_path.parent / f"{stage}_failure_analysis.json")
        raise GitHubRunnerError(
            f"{message}; see {log_path}\n"
            f"Analysis: {analysis_path}\n"
            f"{analysis.to_message()}"
        )

    def _project_key(self, project: str) -> str:
        try:
            return parse_github_url(project).project_key
        except GitHubUrlError:
            if "/" in project and "__" not in project:
                owner, repo = project.split("/", 1)
                return GitHubRepoRef(owner=owner, repo=repo).project_key
            return project

    def _load_config(self) -> AgentConfig:
        try:
            return load_config(self.workspace_root)
        except ConfigError:
            return AgentConfig.default(self.workspace_root)

    def _assert_project_dir(self, path: Path) -> None:
        resolved = path.resolve()
        try:
            resolved.relative_to(self.projects_root())
        except ValueError as exc:
            raise GitHubRunnerError(f"refusing to remove path outside projects dir: {resolved}") from exc

    def _needs_confirmation(self, explicit: bool | None, default: bool) -> bool:
        return default if explicit is None else explicit

    def _print_clone_summary(self, repo: GitHubRepoRef, project_dir: Path) -> None:
        self.console.print("[bold]GitHub clone request[/bold]")
        self.console.print(f"Repository: {repo.full_name}")
        self.console.print(f"URL: {repo.clone_url}")
        self.console.print(f"Destination: {project_dir / 'repo'}")
        self.console.print("Network: github.com")
        self.console.print("Code execution: none during clone")

    def _print_install_summary(self, plan: ProjectRunPlan) -> None:
        self._print_command_summary(plan, "Install commands", plan.install_commands)
        self.console.print("Network: enabled in Docker for dependency download")
        self.console.print("Risk: dependency install scripts may execute third-party code inside the container")

    def _print_start_summary(self, plan: ProjectRunPlan) -> None:
        self.console.print("[bold]Start project in Docker[/bold]")
        self.console.print(f"Project: {plan.full_name}")
        self.console.print(f"Type: {plan.project_type}")
        self.console.print(f"Image: {plan.docker_image}")
        self.console.print(f"Command: {plan.start_command}")
        self.console.print(f"Repo mount: {plan.repo_dir} -> /app (read-write)")
        self.console.print(f"Env file: {plan.env_local_path()}")
        if plan.docker_network:
            self.console.print(f"Docker network: {plan.docker_network}")
        if plan.host_port and plan.container_port:
            self.console.print(f"Port: localhost:{plan.host_port} -> container:{plan.container_port}")
        if plan.dependency_services:
            self.console.print("Dependency services:")
            for service in plan.dependency_services:
                self.console.print(f"- {service.type}: {service.image} as {service.container_name}")
        if plan.required_env:
            self.console.print(f"Required env from examples: {', '.join(plan.required_env)}")
        if plan.sensitive_env:
            self.console.print(f"Sensitive env left blank: {', '.join(plan.sensitive_env)}")

    def _print_command_summary(self, plan: ProjectRunPlan, title: str, commands: list[str]) -> None:
        self.console.print(f"[bold]{title}[/bold]")
        self.console.print(f"Project: {plan.full_name}")
        self.console.print(f"Type: {plan.project_type}")
        self.console.print(f"Image: {plan.docker_image}")
        self.console.print(f"Repo: {plan.repo_dir}")
        for command in commands:
            self.console.print(f"- {command}")


def _format_host_command_log(command: list[str], code: int, stdout: str, stderr: str, started: float) -> str:
    return "\n".join(
        [
            f"command: {command}",
            f"returncode: {code}",
            f"duration_seconds: {round(time.monotonic() - started, 4)}",
            "",
            "[stdout]",
            stdout,
            "",
            "[stderr]",
            stderr,
            "",
        ]
    )


def _format_docker_result(command: str, result: DockerRunResult) -> str:
    return "\n".join(
        [
            f"command: {command}",
            f"docker_command: {result.command}",
            f"returncode: {result.returncode}",
            f"timed_out: {result.timed_out}",
            f"duration_seconds: {result.duration_seconds}",
            "",
            "[stdout]",
            result.stdout,
            "",
            "[stderr]",
            result.stderr,
            "",
            "-" * 80,
            "",
        ]
    )


def _dependency_cache_env() -> dict[str, str]:
    return {
        "HOME": "/tmp",
        "PIP_CACHE_DIR": "/tmp/pip-cache",
        "npm_config_cache": "/tmp/npm-cache",
        "MAVEN_CONFIG": "/tmp/.m2",
        "GRADLE_USER_HOME": "/tmp/gradle",
    }


def _runtime_env(plan: ProjectRunPlan) -> dict[str, str]:
    env = dict(plan.env_values)
    env.update(load_env_file(plan.env_file or plan.env_local_path()))
    return {key: value for key, value in env.items() if value != ""}
