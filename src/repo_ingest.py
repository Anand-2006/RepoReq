from __future__ import annotations

import os
import re
from pathlib import Path

import git


def repo_slug(repo_url: str) -> str:
    s = repo_url.rstrip("/").split("/")[-1]
    s = re.sub(r"\.git$", "", s)
    return s or "repo"


def clone_repo(repo_url: str, base_dir: str = "data/raw_repos", update: bool = False) -> str:
    os.makedirs(base_dir, exist_ok=True)
    target = os.path.join(base_dir, repo_slug(repo_url))

    if os.path.exists(target) and os.path.isdir(target):
        if update:
            repo = git.Repo(target)
            repo.remotes.origin.pull()
        return target

    git.Repo.clone_from(repo_url, target)
    return target


def ensure_local_repo(repo_input: str, base_dir: str = "data/raw_repos", update: bool = False) -> str:
    if os.path.exists(repo_input) and os.path.isdir(repo_input):
        return os.path.abspath(repo_input)

    if repo_input.startswith("http://") or repo_input.startswith("https://") or repo_input.endswith(".git"):
        return clone_repo(repo_input, base_dir=base_dir, update=update)

    raise ValueError(f"Unsupported repo input: {repo_input}")