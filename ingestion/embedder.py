"""
ingestion/embedder.py
---------------------
Embeds CodeChunks with sentence-transformers (runs 100% locally, no API cost)
and stores them in ChromaDB.

Collection name = the repo name, so multiple repos can coexist in the same DB.
"""

from __future__ import annotations
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import CHROMA_DIR, EMBED_MODEL, TOP_K
from ingestion.ast_parser import CodeChunk


# ── Lazy-loaded singletons ────────────────────────────────────────────────────

_embed_model: SentenceTransformer | None = None
_chroma_client: chromadb.ClientAPI | None = None


def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        print(f"[embedder] Loading embedding model {EMBED_MODEL!r}…")
        _embed_model = SentenceTransformer(EMBED_MODEL)
    return _embed_model


def _get_client() -> chromadb.ClientAPI:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
    return _chroma_client


# ── Collection helpers ────────────────────────────────────────────────────────

def _collection_name(repo_path: Path) -> str:
    """Derive a ChromaDB-safe collection name from the repo folder name."""
    name = repo_path.name.replace("/", "_").replace("\\", "_")
    # ChromaDB: must be 3-63 chars, alphanumeric + hyphens + underscores
    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    return name[:63] or "repo"


def get_collection(repo_path: Path):
    client = _get_client()
    name   = _collection_name(repo_path)
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def collection_exists(repo_path: Path) -> bool:
    client = _get_client()
    name   = _collection_name(repo_path)
    return name in [c.name for c in client.list_collections()]


def delete_chunks_for_files(repo_path: Path, file_paths: list[str]) -> None:
    """Remove all stored chunks that came from specific files (for incremental re-index)."""
    col = get_collection(repo_path)
    for fp in file_paths:
        col.delete(where={"file_path": fp})


# ── Main pipeline ─────────────────────────────────────────────────────────────

def embed_and_store(chunks: list[CodeChunk], repo_path: Path, batch_size: int = 64) -> None:
    """
    Embed every chunk and upsert into ChromaDB.
    Safe to call repeatedly — uses upsert so duplicates are overwritten.
    """
    if not chunks:
        print("[embedder] No chunks to embed.")
        return

    model = _get_embed_model()
    col   = get_collection(repo_path)

    print(f"[embedder] Embedding {len(chunks)} chunks in batches of {batch_size}…")

    for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding", unit="batch"):
        batch = chunks[i : i + batch_size]

        texts = [c.content for c in batch]
        ids   = [f"{c.file_path}::{c.start_line}::{c.chunk_type}::{c.name}" for c in batch]
        metas = [
            {
                "file_path":  c.file_path,
                "language":   c.language,
                "chunk_type": c.chunk_type,
                "name":       c.name,
                "start_line": c.start_line,
                "end_line":   c.end_line,
                "citation":   c.citation,
            }
            for c in batch
        ]

        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        col.upsert(
            ids        = ids,
            documents  = texts,
            embeddings = embeddings,
            metadatas  = metas,
        )

    print(f"[embedder] Done. Collection now has {col.count()} chunks.")


def query_collection(
    repo_path: Path,
    query: str,
    n_results: int = TOP_K,
) -> list[dict]:
    """
    Pure vector search against ChromaDB.
    Returns list of dicts with keys: content, metadata, distance.
    """
    model = _get_embed_model()
    col   = get_collection(repo_path)

    q_embedding = model.encode([query]).tolist()
    results     = col.query(
        query_embeddings = q_embedding,
        n_results        = min(n_results, col.count() or 1),
        include          = ["documents", "metadatas", "distances"],
    )

    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({"content": doc, "metadata": meta, "score": 1 - dist})
    return hits