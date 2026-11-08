"""Retrieval entry point (FR-09): dense, sparse, or both fused with RRF.

The default mode is settings.retrieval_mode ("dense"): on this corpus the
retrieval eval measured dense ahead of hybrid (Recall@5 79% vs 73%). Keyword
matching can't cross languages, and RRF lets a chunk found by both arms outrank
the right chunk that only dense found — see decision 20 and
eval/results/retrieval.md. Hybrid and sparse stay available for the ablation.

Each arm returns its own ranked candidates from Qdrant; Reciprocal Rank Fusion
then scores every chunk by its rank in each list:

    score(chunk) = Σ over lists  1 / (rrf_k + rank)

RRF uses ranks only, so cosine similarities (0–1) and keyword scores (0–∞)
never need to be put on one scale. A chunk ranked well by both arms beats one
ranked first by a single arm.

Fusion runs here rather than inside Qdrant so the eval can run each arm on its
own (mode="dense" / "sparse") for the dense-vs-hybrid ablation, and so the
formula is unit-testable without a database.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from src.youtube_rag.config import settings
from src.youtube_rag.retrieval import vectorstore
from src.youtube_rag.retrieval.vectorstore import SearchHit

MODES: tuple[str, ...] = ("hybrid", "dense", "sparse")


def rrf_fuse(rankings: Sequence[list[SearchHit]], k: int | None = None) -> list[SearchHit]:
    """Merge ranked lists into one, best first; each hit's score becomes its RRF score.

    A chunk is identified by (video_id, chunk_index); the first list it appears
    in supplies the returned hit. Ties keep first-seen order.
    """
    k = settings.rrf_k if k is None else k
    scores: dict[tuple[str, int], float] = {}
    hits: dict[tuple[str, int], SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            key = (hit.chunk.video_id, hit.chunk.chunk_index)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            hits.setdefault(key, hit)
    ordered = sorted(scores, key=scores.__getitem__, reverse=True)
    return [replace(hits[key], score=scores[key]) for key in ordered]


def hybrid_search(
    question: str,
    top_k: int | None = None,
    video_ids: list[str] | None = None,
    mode: str | None = None,
) -> list[SearchHit]:
    """The *top_k* chunks most relevant to *question*, best first.

    Args:
        top_k: chunks to return; defaults to settings.rerank_top_n (what the
            LLM sees).
        video_ids: restrict the search to these videos (the agent uses this to
            look inside one lecture).
        mode: "dense", "sparse" or "hybrid"; defaults to settings.retrieval_mode.
            Single-arm hits keep that arm's own score; hybrid hits get the RRF score.

    Raises:
        ValueError: unknown *mode*.
    """
    mode = mode or settings.retrieval_mode
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    top_k = settings.rerank_top_n if top_k is None else top_k

    rankings: list[list[SearchHit]] = []
    if mode in ("hybrid", "dense"):
        from src.youtube_rag.retrieval import embedder  # loads bge-m3 lazily

        rankings.append(
            vectorstore.search_dense(embedder.embed_query(question), video_ids=video_ids)
        )
    if mode in ("hybrid", "sparse"):
        rankings.append(vectorstore.search_sparse(question, video_ids=video_ids))

    if mode != "hybrid":
        return rankings[0][:top_k]
    return rrf_fuse(rankings)[:top_k]
