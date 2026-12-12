"""
ingestion/repo_cloner.py
------------------------
Clones or updates a GitHub repo locally.
Returns the path to the local directory.
"""

import re
import shutil
from pathlib import Path

import git  # gitpython

from config import REPOS_DIR


def _repo_name_from_url(url: str) -> str:
    """
    Extract a safe directory name from a GitHub URL.
    https://github.com/tiangolo/fastapi  →  tiangolo__fastapi
    """
    url = url.rstrip("/").rstrip(".git")
    match = re.search(r"github\.com/([^/]+)/([^/]+)", url)
    if not match:
        raise ValueError(f"Cannot parse GitHub URL: {url!r}")
    owner, repo = match.group(1), match.group(2)
    return f"{owner}__{repo}"


def clone_or_update(github_url: str, force_reclone: bool = False) -> Path:
    """
    Clone the repo if it doesn't exist locally.
    If it already exists, do a `git pull` to update it.

    Args:
        github_url:    e.g. "https://github.com/tiangolo/fastapi"
        force_reclone: wipe and re-clone from scratch

    Returns:
        Path to the local repo directory.
    """
    name     = _repo_name_from_url(github_url)
    local    = REPOS_DIR / name

    if force_reclone and local.exists():
        shutil.rmtree(local)

    if local.exists():
        print(f"[cloner] Repo already exists at {local} — pulling latest…")
        repo = git.Repo(local)
        origin = repo.remotes.origin
        origin.pull()
        print("[cloner] Pull complete.")
    else:
        print(f"[cloner] Cloning {github_url} → {local} …")
        git.Repo.clone_from(github_url, local, depth=1)   # shallow clone — fast
        print("[cloner] Clone complete.")

    return local


def get_changed_files(local_path: Path, base_sha: str, head_sha: str) -> list[str]:
    """
    Return list of file paths changed between two commits.
    Used by the incremental re-indexer.
    """
    repo  = git.Repo(local_path)
    diff  = repo.git.diff("--name-only", base_sha, head_sha)
    return [f for f in diff.splitlines() if f]