"""
ingestion/reindexer.py
----------------------
Incremental re-indexer.

Instead of re-processing the entire repo on every refresh:
1. git pull to get latest changes
2. Ask git which files changed since last index
3. Delete only those files' chunks from ChromaDB
4. Re-parse and re-embed only those files
5. Invalidate BM25 cache

This takes ~5-10 seconds instead of 2 minutes.
"""

from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path

import git

from config import BASE_DIR
from ingestion.repo_cloner import clone_or_update
from ingestion.chunker import chunk_repo
from ingestion.embedder import embed_and_store, delete_chunks_for_files, get_collection
from rag.retriever import invalidate_bm25_cache


# Where we persist the last-indexed commit SHA per repo
INDEX_STATE_FILE = BASE_DIR / "index_state.json"


def _load_index_state() -> dict:
    if INDEX_STATE_FILE.exists():
        return json.loads(INDEX_STATE_FILE.read_text())
    return {}


def _save_index_state(state: dict) -> None:
    INDEX_STATE_FILE.write_text(json.dumps(state, indent=2))


def get_last_indexed_sha(repo_path: Path) -> str | None:
    state = _load_index_state()
    return state.get(str(repo_path), {}).get("sha")


def set_last_indexed_sha(repo_path: Path, sha: str) -> None:
    state = _load_index_state()
    state[str(repo_path)] = {
        "sha":        sha,
        "indexed_at": datetime.utcnow().isoformat(),
    }
    _save_index_state(state)


def get_current_sha(repo_path: Path) -> str:
    repo = git.Repo(repo_path)
    return repo.head.commit.hexsha


def get_changed_files_since(repo_path: Path, since_sha: str) -> list[str]:
    """
    Return list of file paths changed between since_sha and HEAD.
    """
    repo = git.Repo(repo_path)
    try:
        diff = repo.git.diff("--name-only", since_sha, "HEAD")
        return [f for f in diff.splitlines() if f]
    except git.GitCommandError:
        # If SHA is invalid (e.g. shallow clone), return empty → full re-index
        return []


def incremental_reindex(repo_path: Path) -> dict:
    """
    Pull latest changes and re-index only the files that changed.

    Returns a summary dict:
        {
            "status": "incremental" | "full" | "already_current",
            "files_changed": [...],
            "files_reindexed": int,
            "new_sha": "abc123",
        }
    """
    print(f"[reindexer] Checking for updates in {repo_path.name}…")

    # Pull latest
    repo_git = git.Repo(repo_path)
    origin   = repo_git.remotes.origin
    origin.pull()

    current_sha = get_current_sha(repo_path)
    last_sha    = get_last_indexed_sha(repo_path)

    # Already up to date?
    if last_sha == current_sha:
        print("[reindexer] Already up to date.")
        return {"status": "already_current", "files_changed": [], "files_reindexed": 0, "new_sha": current_sha}

    # First time? Full index.
    if not last_sha:
        print("[reindexer] No previous index found — doing full index.")
        chunks = chunk_repo(repo_path)
        embed_and_store(chunks, repo_path)
        invalidate_bm25_cache(repo_path)
        set_last_indexed_sha(repo_path, current_sha)
        return {"status": "full", "files_changed": [], "files_reindexed": len(chunks), "new_sha": current_sha}

    # Get changed files
    changed = get_changed_files_since(repo_path, last_sha)
    print(f"[reindexer] {len(changed)} file(s) changed since last index.")

    if not changed:
        set_last_indexed_sha(repo_path, current_sha)
        return {"status": "already_current", "files_changed": [], "files_reindexed": 0, "new_sha": current_sha}

    # Delete stale chunks
    delete_chunks_for_files(repo_path, changed)

    # Re-parse only changed files that still exist
    existing = [repo_path / f for f in changed if (repo_path / f).exists()]
    if existing:
        chunks = chunk_repo(repo_path, file_paths=existing)
        embed_and_store(chunks, repo_path)
    else:
        chunks = []

    # Bust BM25 cache
    invalidate_bm25_cache(repo_path)

    # Save new SHA
    set_last_indexed_sha(repo_path, current_sha)

    print(f"[reindexer] Done. Re-indexed {len(chunks)} chunks across {len(existing)} files.")
    return {
        "status":          "incremental",
        "files_changed":   changed,
        "files_reindexed": len(chunks),
        "new_sha":         current_sha,
    }


def mark_fully_indexed(repo_path: Path) -> None:
    """Call this after a full index so incremental updates work from here."""
    sha = get_current_sha(repo_path)
    set_last_indexed_sha(repo_path, sha)