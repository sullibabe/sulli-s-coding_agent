from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

from rich.console import Console
from rich.prompt import Confirm

from .run_plan import DependencyServicePlan, ProjectRunPlan


class DependencyServiceError(RuntimeError):
    """Raised when dependency service containers cannot be started."""


def enrich_plan_services(plan: ProjectRunPlan) -> ProjectRunPlan:
    service_types = _detect_service_types(plan)
    services: list[DependencyServicePlan] = []
    for service_type in service_types:
        services.append(_service_plan(plan, service_type))

    plan.dependency_services = services
    if services:
        plan.docker_network = _network_name(plan.project_key)
        _inject_service_env(plan)
    return plan


def start_dependency_services(
    plan: ProjectRunPlan,
    *,
    console: Console,
    confirm: bool = True,
) -> list[str]:
    if not plan.dependency_services:
        return []

    if confirm:
        console.print("[bold]Dependency services detected[/bold]")
        for service in plan.dependency_services:
            console.print(f"- {service.type}: {service.image} as {service.container_name}")
        console.print(f"Docker network: {plan.docker_network}")
        console.print("These service containers are started before the project container.")
        if not Confirm.ask("Start dependency services in Docker?", default=False):
            raise DependencyServiceError("dependency service start declined by user")

    _ensure_network(plan.docker_network or _network_name(plan.project_key))
    started: list[str] = []
    for service in plan.dependency_services:
        if _container_exists(service.container_name):
            if _container_running(service.container_name):
                started.append(service.container_name)
                continue
            _docker(["rm", service.container_name])
        _start_service_container(plan, service)
        started.append(service.container_name)
    time.sleep(2)
    return started


def _detect_service_types(plan: ProjectRunPlan) -> list[str]:
    text = "\n".join(
        [
            plan.readme_excerpt,
            " ".join(plan.required_env),
            " ".join(plan.package_files),
            " ".join(plan.install_commands),
            " ".join(plan.build_commands),
            plan.start_command or "",
        ]
    ).lower()

    detected: list[str] = []
    if re.search(r"\b(redis|redis_host|redis_url)\b", text):
        detected.append("redis")
    if re.search(r"\b(postgres|postgresql|pg_host|pghost|database_url)\b", text):
        detected.append("postgres")
    if re.search(r"\b(mysql|mariadb|jdbc:mysql|mysql_host)\b", text):
        detected.append("mysql")
    if "postgres" in detected and "mysql" in detected and "mysql" not in " ".join(plan.required_env).lower():
        detected.remove("mysql")
    return list(dict.fromkeys(detected))


def _service_plan(plan: ProjectRunPlan, service_type: str) -> DependencyServicePlan:
    base = f"coding-agent-{plan.project_key}-{service_type}"[:63]
    if service_type == "redis":
        return DependencyServicePlan(
            type="redis",
            name="redis",
            image="redis:7-alpine",
            container_name=base,
            internal_host=base,
            internal_port=6379,
            health_hint="redis-cli ping",
        )
    if service_type == "postgres":
        return DependencyServicePlan(
            type="postgres",
            name="postgres",
            image="postgres:16-alpine",
            container_name=base,
            internal_host=base,
            internal_port=5432,
            env={
                "POSTGRES_USER": "agent",
                "POSTGRES_PASSWORD": "agent",
                "POSTGRES_DB": "agent",
            },
            health_hint="pg_isready -U agent",
        )
    if service_type == "mysql":
        return DependencyServicePlan(
            type="mysql",
            name="mysql",
            image="mysql:8",
            container_name=base,
            internal_host=base,
            internal_port=3306,
            env={
                "MYSQL_ROOT_PASSWORD": "agent-root",
                "MYSQL_DATABASE": "agent",
                "MYSQL_USER": "agent",
                "MYSQL_PASSWORD": "agent",
            },
            health_hint="mysqladmin ping -h 127.0.0.1",
        )
    raise DependencyServiceError(f"unsupported dependency service: {service_type}")


def _inject_service_env(plan: ProjectRunPlan) -> None:
    for service in plan.dependency_services:
        if service.type == "redis":
            _set_if_relevant(plan, "REDIS_HOST", service.internal_host)
            _set_if_relevant(plan, "REDIS_PORT", str(service.internal_port))
            _set_if_relevant(plan, "REDIS_URL", f"redis://{service.internal_host}:{service.internal_port}/0")
        elif service.type == "postgres":
            url = f"postgresql://agent:agent@{service.internal_host}:{service.internal_port}/agent"
            jdbc = f"jdbc:postgresql://{service.internal_host}:{service.internal_port}/agent"
            _set_if_relevant(plan, "DATABASE_URL", url)
            _set_if_relevant(plan, "POSTGRES_HOST", service.internal_host)
            _set_if_relevant(plan, "POSTGRES_PORT", str(service.internal_port))
            _set_if_relevant(plan, "PGHOST", service.internal_host)
            _set_if_relevant(plan, "PGPORT", str(service.internal_port))
            _set_if_relevant(plan, "PGUSER", "agent")
            _set_if_relevant(plan, "PGPASSWORD", "agent")
            _set_if_relevant(plan, "PGDATABASE", "agent")
            _set_if_relevant(plan, "SPRING_DATASOURCE_URL", jdbc)
            _set_if_relevant(plan, "SPRING_DATASOURCE_USERNAME", "agent")
            _set_if_relevant(plan, "SPRING_DATASOURCE_PASSWORD", "agent")
        elif service.type == "mysql":
            url = f"mysql://agent:agent@{service.internal_host}:{service.internal_port}/agent"
            jdbc = f"jdbc:mysql://{service.internal_host}:{service.internal_port}/agent"
            _set_if_relevant(plan, "DATABASE_URL", url)
            _set_if_relevant(plan, "MYSQL_HOST", service.internal_host)
            _set_if_relevant(plan, "MYSQL_PORT", str(service.internal_port))
            _set_if_relevant(plan, "MYSQL_USER", "agent")
            _set_if_relevant(plan, "MYSQL_PASSWORD", "agent")
            _set_if_relevant(plan, "MYSQL_DATABASE", "agent")
            _set_if_relevant(plan, "SPRING_DATASOURCE_URL", jdbc)
            _set_if_relevant(plan, "SPRING_DATASOURCE_USERNAME", "agent")
            _set_if_relevant(plan, "SPRING_DATASOURCE_PASSWORD", "agent")


def _set_if_relevant(plan: ProjectRunPlan, key: str, value: str) -> None:
    upper_required = {item.upper() for item in plan.required_env}
    service_keys = {
        "REDIS_HOST",
        "REDIS_PORT",
        "REDIS_URL",
        "DATABASE_URL",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "PGHOST",
        "PGPORT",
        "PGUSER",
        "PGPASSWORD",
        "PGDATABASE",
        "MYSQL_HOST",
        "MYSQL_PORT",
        "MYSQL_USER",
        "MYSQL_PASSWORD",
        "MYSQL_DATABASE",
        "SPRING_DATASOURCE_URL",
        "SPRING_DATASOURCE_USERNAME",
        "SPRING_DATASOURCE_PASSWORD",
    }
    if key.upper() in upper_required or key in service_keys:
        plan.env_values.setdefault(key, value)
        plan.sensitive_env = [
            item for item in plan.sensitive_env if item.upper() != key.upper()
        ]


def _network_name(project_key: str) -> str:
    return f"coding-agent-{project_key}"[:63]


def _ensure_network(network: str) -> None:
    inspect = subprocess.run(
        ["docker", "network", "inspect", network],
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if inspect.returncode == 0:
        return
    _docker(["network", "create", network])


def _start_service_container(plan: ProjectRunPlan, service: DependencyServicePlan) -> None:
    command = [
        "run",
        "-d",
        "--name",
        service.container_name,
        "--network",
        plan.docker_network or _network_name(plan.project_key),
        "--security-opt",
        "no-new-privileges",
    ]
    for key, value in sorted(service.env.items()):
        command.extend(["--env", f"{key}={value}"])
    command.append(service.image)
    _docker(command)


def _container_exists(name: str) -> bool:
    return subprocess.run(
        ["docker", "container", "inspect", name],
        shell=False,
        capture_output=True,
    ).returncode == 0


def _container_running(name: str) -> bool:
    completed = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", name],
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return completed.returncode == 0 and completed.stdout.strip().lower() == "true"


def _docker(args: list[str]) -> None:
    completed = subprocess.run(
        ["docker", *args],
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        raise DependencyServiceError(completed.stderr.strip() or completed.stdout.strip())
