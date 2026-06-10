from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse


class GitHubUrlError(ValueError):
    """Raised when a GitHub URL is not a supported public repository URL."""


@dataclass(frozen=True, slots=True)
class GitHubRepoRef:
    owner: str
    repo: str
    branch: str | None = None

    @property
    def clone_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.repo}.git"

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"

    @property
    def project_key(self) -> str:
        return f"{_safe_part(self.owner)}__{_safe_part(self.repo)}"


def parse_github_url(value: str) -> GitHubRepoRef:
    raw = value.strip()
    if not raw:
        raise GitHubUrlError("GitHub URL must not be empty")

    parsed = urlparse(raw)
    if parsed.scheme not in {"https", "http"} or parsed.netloc.lower() != "github.com":
        raise GitHubUrlError("only public https://github.com/{owner}/{repo} URLs are supported")

    parts = [part for part in parsed.path.strip("/").split("/") if part]
    if len(parts) < 2:
        raise GitHubUrlError("GitHub URL must include owner and repo")

    owner = parts[0]
    repo = parts[1].removesuffix(".git")
    if not _valid_name(owner) or not _valid_name(repo):
        raise GitHubUrlError("GitHub owner or repo contains unsupported characters")

    branch: str | None = None
    if len(parts) >= 4 and parts[2] == "tree":
        branch = "/".join(parts[3:])

    return GitHubRepoRef(owner=owner, repo=repo, branch=branch)


def _valid_name(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_.-]+", value))


def _safe_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-").lower()
