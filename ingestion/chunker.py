"""
ingestion/chunker.py
--------------------
Walks every file in a cloned repo and returns all CodeChunks.
Handles skipping, progress, and deduplication.
"""

from pathlib import Path
from tqdm import tqdm

from config import CODE_EXTENSIONS
from ingestion.ast_parser import CodeChunk, parse_file


# Directories we always skip (noise, not real source code)
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env",
    "dist", "build", ".next", ".nuxt", "coverage", ".pytest_cache",
    "*.egg-info", ".mypy_cache", ".ruff_cache",
}


def _should_skip_dir(d: Path) -> bool:
    name = d.name
    return name.startswith(".") or name in SKIP_DIRS or name.endswith(".egg-info")


def chunk_repo(repo_path: Path, file_paths: list[Path] | None = None) -> list[CodeChunk]:
    """
    Walk the entire repo (or a specific list of files) and return all chunks.

    Args:
        repo_path:  Root of the cloned repo.
        file_paths: If given, only process these files (used for incremental re-index).

    Returns:
        List of CodeChunk objects ready for embedding.
    """
    if file_paths is None:
        # Collect all eligible files
        all_files: list[Path] = []
        for f in repo_path.rglob("*"):
            if not f.is_file():
                continue
            # Skip if any parent directory is blacklisted
            if any(_should_skip_dir(p) for p in f.parents):
                continue
            if f.suffix.lower() not in CODE_EXTENSIONS:
                continue
            all_files.append(f)
    else:
        all_files = [repo_path / p if not Path(p).is_absolute() else Path(p)
                     for p in file_paths]

    chunks: list[CodeChunk] = []
    print(f"[chunker] Parsing {len(all_files)} files…")

    for fpath in tqdm(all_files, desc="Parsing", unit="file"):
        try:
            file_chunks = parse_file(fpath, repo_path)
            chunks.extend(file_chunks)
        except Exception as e:
            # Never crash on a single bad file
            print(f"[chunker] Warning: could not parse {fpath}: {e}")
            continue

    print(f"[chunker] Produced {len(chunks)} chunks total.")
    return chunks