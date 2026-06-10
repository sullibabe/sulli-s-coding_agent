from __future__ import annotations

import json
import re
from pathlib import Path

from .repo_url import GitHubRepoRef
from .run_plan import ProjectRunPlan

README_NAMES = ("README.md", "README.rst", "README.txt", "readme.md")
ENV_EXAMPLE_NAMES = (".env.example", ".env.sample", "env.example")


def detect_project(repo: GitHubRepoRef, project_dir: Path, repo_dir: Path) -> ProjectRunPlan:
    package_files = _package_files(repo_dir)
    readme_excerpt = _readme_excerpt(repo_dir)
    required_env = _required_env(repo_dir)

    if (repo_dir / "package.json").exists():
        return _node_plan(repo, project_dir, repo_dir, package_files, readme_excerpt, required_env)
    if (repo_dir / "pom.xml").exists() or (repo_dir / "build.gradle").exists() or (repo_dir / "build.gradle.kts").exists():
        return _java_plan(repo, project_dir, repo_dir, package_files, readme_excerpt, required_env)
    if (
        (repo_dir / "pyproject.toml").exists()
        or (repo_dir / "requirements.txt").exists()
        or (repo_dir / "setup.py").exists()
    ):
        return _python_plan(repo, project_dir, repo_dir, package_files, readme_excerpt, required_env)

    return ProjectRunPlan(
        project_key=repo.project_key,
        repo_url=repo.clone_url,
        full_name=repo.full_name,
        project_type="unknown",
        project_dir=project_dir,
        repo_dir=repo_dir,
        docker_image="python:3.11",
        readme_excerpt=readme_excerpt,
        package_files=package_files,
        required_env=required_env,
        warnings=["Unsupported project type. Only Python, Node, and Java are supported in this MVP."],
    )


def _node_plan(
    repo: GitHubRepoRef,
    project_dir: Path,
    repo_dir: Path,
    package_files: list[str],
    readme_excerpt: str,
    required_env: list[str],
) -> ProjectRunPlan:
    package = _read_json(repo_dir / "package.json")
    scripts = package.get("scripts") if isinstance(package.get("scripts"), dict) else {}
    install = "npm ci" if (repo_dir / "package-lock.json").exists() else "npm install"
    start_script = _first_existing_script(scripts, ("dev", "start", "serve"))
    start_command = None if start_script is None else f"npm run {start_script} -- --host 0.0.0.0"
    port = _detect_node_port(package, readme_excerpt)

    warnings = []
    if start_command is None:
        warnings.append("No dev/start/serve script was found in package.json.")

    return ProjectRunPlan(
        project_key=repo.project_key,
        repo_url=repo.clone_url,
        full_name=repo.full_name,
        project_type="node",
        project_dir=project_dir,
        repo_dir=repo_dir,
        docker_image="node:20",
        install_commands=[install],
        build_commands=["npm run build"] if "build" in scripts else [],
        start_command=start_command,
        container_port=port,
        host_port=port,
        readme_excerpt=readme_excerpt,
        package_files=package_files,
        required_env=required_env,
        warnings=warnings,
    )


def _python_plan(
    repo: GitHubRepoRef,
    project_dir: Path,
    repo_dir: Path,
    package_files: list[str],
    readme_excerpt: str,
    required_env: list[str],
) -> ProjectRunPlan:
    install_commands: list[str] = []
    if (repo_dir / "requirements.txt").exists():
        install_commands.append("python -m pip install -r requirements.txt")
    elif (repo_dir / "pyproject.toml").exists() or (repo_dir / "setup.py").exists():
        install_commands.append("python -m pip install -e .")

    start_command = _detect_python_start(repo_dir)
    warnings = []
    if start_command is None:
        warnings.append("No obvious Python start command was detected.")

    return ProjectRunPlan(
        project_key=repo.project_key,
        repo_url=repo.clone_url,
        full_name=repo.full_name,
        project_type="python",
        project_dir=project_dir,
        repo_dir=repo_dir,
        docker_image="python:3.11",
        install_commands=install_commands,
        build_commands=["python -B -m compileall ."],
        start_command=start_command,
        container_port=8000 if start_command else None,
        host_port=8000 if start_command else None,
        readme_excerpt=readme_excerpt,
        package_files=package_files,
        required_env=required_env,
        warnings=warnings,
    )


def _java_plan(
    repo: GitHubRepoRef,
    project_dir: Path,
    repo_dir: Path,
    package_files: list[str],
    readme_excerpt: str,
    required_env: list[str],
) -> ProjectRunPlan:
    if (repo_dir / "pom.xml").exists():
        install = ["mvn -q -DskipTests dependency:resolve"]
        build = ["mvn -q -DskipTests package"]
        start = "mvn spring-boot:run"
        image = "maven:3.9-eclipse-temurin-17"
    else:
        install = ["./gradlew dependencies --no-daemon"] if (repo_dir / "gradlew").exists() else ["gradle dependencies"]
        build = ["./gradlew build -x test --no-daemon"] if (repo_dir / "gradlew").exists() else ["gradle build -x test"]
        start = "./gradlew bootRun --no-daemon" if (repo_dir / "gradlew").exists() else "gradle bootRun"
        image = "gradle:8-jdk17"

    return ProjectRunPlan(
        project_key=repo.project_key,
        repo_url=repo.clone_url,
        full_name=repo.full_name,
        project_type="java",
        project_dir=project_dir,
        repo_dir=repo_dir,
        docker_image=image,
        install_commands=install,
        build_commands=build,
        start_command=start,
        container_port=8080,
        host_port=8080,
        readme_excerpt=readme_excerpt,
        package_files=package_files,
        required_env=required_env,
        warnings=[],
    )


def _package_files(repo_dir: Path) -> list[str]:
    names = [
        "package.json",
        "package-lock.json",
        "pyproject.toml",
        "requirements.txt",
        "setup.py",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "Dockerfile",
        "docker-compose.yml",
    ]
    return [name for name in names if (repo_dir / name).exists()]


def _readme_excerpt(repo_dir: Path, *, max_chars: int = 4000) -> str:
    for name in README_NAMES:
        path = repo_dir / name
        if path.exists() and path.is_file():
            return path.read_text(encoding="utf-8", errors="replace")[:max_chars]
    return ""


def _required_env(repo_dir: Path) -> list[str]:
    env_names: set[str] = set()
    for name in ENV_EXAMPLE_NAMES:
        path = repo_dir / name
        if not path.exists() or not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key = line.split("=", 1)[0].strip()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                env_names.add(key)
    return sorted(env_names)


def _read_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _first_existing_script(scripts: dict[object, object], names: tuple[str, ...]) -> str | None:
    for name in names:
        if isinstance(scripts.get(name), str):
            return name
    return None


def _detect_node_port(package: dict[str, object], readme: str) -> int:
    text = json.dumps(package, ensure_ascii=False) + "\n" + readme
    for port in (5173, 3000, 8080, 4173):
        if str(port) in text:
            return port
    deps = {}
    for key in ("dependencies", "devDependencies"):
        value = package.get(key)
        if isinstance(value, dict):
            deps.update(value)
    if "vite" in deps:
        return 5173
    if "next" in deps:
        return 3000
    return 3000


def _detect_python_start(repo_dir: Path) -> str | None:
    if (repo_dir / "manage.py").exists():
        return "python manage.py runserver 0.0.0.0:8000"
    if (repo_dir / "main.py").exists():
        content = (repo_dir / "main.py").read_text(encoding="utf-8", errors="replace")
        if "FastAPI" in content or "fastapi" in content:
            return "python -m uvicorn main:app --host 0.0.0.0 --port 8000"
        return "python main.py"
    if (repo_dir / "app.py").exists():
        content = (repo_dir / "app.py").read_text(encoding="utf-8", errors="replace")
        if "Flask" in content or "flask" in content:
            return "python -m flask --app app run --host 0.0.0.0 --port 8000"
        return "python app.py"
    return None
