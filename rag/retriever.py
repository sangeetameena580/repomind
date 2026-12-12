"""
rag/retriever.py
----------------
Hybrid retrieval: combines BM25 (keyword) + vector (semantic) scores.

Why hybrid?
  - Vector alone misses exact identifiers  (e.g. "AuthMiddleware")
  - BM25 alone misses semantic meaning     (e.g. "how does auth work")
  - Combined: best of both worlds

Score fusion formula:  final = BM25_WEIGHT * bm25_norm + (1 - BM25_WEIGHT) * vector_norm
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from config import TOP_K, BM25_WEIGHT
from ingestion.embedder import query_collection, get_collection


# ── BM25 index cache (keyed by repo path string) ─────────────────────────────
_bm25_cache: dict[str, tuple[BM25Okapi, list[dict]]] = {}


def _build_bm25(repo_path: Path) -> tuple[BM25Okapi, list[dict]]:
    """
    Pull every document out of ChromaDB and build an in-memory BM25 index.
    Cached per repo so we only do this once per session.
    """
    key = str(repo_path)
    if key in _bm25_cache:
        return _bm25_cache[key]

    col   = get_collection(repo_path)
    total = col.count()
    if total == 0:
        raise ValueError("Collection is empty — index the repo first.")

    # Fetch all docs in one shot (Chroma allows this)
    result    = col.get(include=["documents", "metadatas"], limit=total)
    documents = result["documents"]
    metadatas = result["metadatas"]

    # Tokenise: lowercase split (good enough for code)
    tokenised = [doc.lower().split() for doc in documents]
    bm25      = BM25Okapi(tokenised)

    records = [
        {"content": doc, "metadata": meta}
        for doc, meta in zip(documents, metadatas)
    ]

    _bm25_cache[key] = (bm25, records)
    return bm25, records


def invalidate_bm25_cache(repo_path: Path) -> None:
    """Call this after incremental re-index so BM25 is rebuilt on next query."""
    _bm25_cache.pop(str(repo_path), None)


# ── Normalise a list of scores to [0, 1] ─────────────────────────────────────

def _normalise(scores: list[float]) -> np.ndarray:
    arr  = np.array(scores, dtype=float)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-9:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


# ── Public API ────────────────────────────────────────────────────────────────

def hybrid_search(
    repo_path: Path,
    query: str,
    top_k: int = TOP_K,
) -> list[dict]:
    """
    Run BM25 + vector search and return the top-k fused results.

    Returns:
        List of dicts:  { content, metadata, score }
        Sorted by combined score (descending).
    """
    # ── Vector search ─────────────────────────────────────────────────────────
    vec_hits  = query_collection(repo_path, query, n_results=top_k * 2)
    vec_ids   = {h["metadata"]["citation"]: h for h in vec_hits}
    vec_scores = {h["metadata"]["citation"]: h["score"] for h in vec_hits}

    # ── BM25 search ───────────────────────────────────────────────────────────
    bm25, records = _build_bm25(repo_path)
    tokenised_q   = query.lower().split()
    raw_bm25      = bm25.get_scores(tokenised_q)
    top_bm25_idx  = np.argsort(raw_bm25)[::-1][: top_k * 2]

    bm25_scores: dict[str, float] = {}
    bm25_hits:   dict[str, dict]  = {}
    for idx in top_bm25_idx:
        citation = records[idx]["metadata"]["citation"]
        bm25_scores[citation] = float(raw_bm25[idx])
        bm25_hits[citation]   = records[idx]

    # ── Fuse ──────────────────────────────────────────────────────────────────
    all_citations = list(set(vec_scores) | set(bm25_scores))

    # Build aligned score arrays
    v_arr = np.array([vec_scores.get(c, 0.0) for c in all_citations])
    b_arr = np.array([bm25_scores.get(c, 0.0) for c in all_citations])

    v_norm = _normalise(v_arr.tolist())
    b_norm = _normalise(b_arr.tolist())

    fused = BM25_WEIGHT * b_norm + (1 - BM25_WEIGHT) * v_norm

    # Build result list
    results = []
    for i, citation in enumerate(all_citations):
        rec = vec_ids.get(citation) or bm25_hits.get(citation)
        if rec:
            results.append({
                "content":  rec["content"],
                "metadata": rec["metadata"],
                "score":    float(fused[i]),
            })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]
