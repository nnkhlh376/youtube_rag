"""Tests for src.youtube_rag.retrieval.hybrid (RRF fusion).

Qdrant and bge-m3 are both mocked: search_dense / search_sparse return canned
rankings and embed_query returns a fixed vector.
"""
from __future__ import annotations

import pytest

from src.youtube_rag.ingestion.chunker import Chunk
from src.youtube_rag.retrieval import embedder, hybrid, vectorstore
from src.youtube_rag.retrieval.vectorstore import SearchHit


def _hit(name: str, score: float = 0.5) -> SearchHit:
    """A hit whose chunk is identified by *name* (video "v", index = ord(name))."""
    return SearchHit(
        chunk=Chunk(
            text=f"text {name}",
            timestamp_start=0.0,
            timestamp_end=1.0,
            chunk_index=ord(name),
            video_id="v",
        ),
        score=score,
    )


def _names(hits: list[SearchHit]) -> list[str]:
    return [h.chunk.text.removeprefix("text ") for h in hits]


# ── rrf_fuse ─────────────────────────────────────────────────────────────────

def test_rrf_ranks_a_chunk_found_by_both_arms_first() -> None:
    dense = [_hit("A"), _hit("B")]
    sparse = [_hit("C"), _hit("D"), _hit("A")]

    fused = hybrid.rrf_fuse([dense, sparse], k=60)

    # A: 1/61 + 1/63 ≈ 0.0323 · C: 1/61 ≈ 0.0164 · B: 1/62 ≈ 0.0161 · D: 1/62
    assert _names(fused) == ["A", "C", "B", "D"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 63)
    assert fused[1].score == pytest.approx(1 / 61)


def test_rrf_ignores_the_arms_own_scores() -> None:
    # Sparse scores are unbounded; a huge one must not dominate.
    dense = [_hit("A", score=0.9), _hit("B", score=0.8)]
    sparse = [_hit("B", score=1000.0)]

    fused = hybrid.rrf_fuse([dense, sparse], k=60)

    assert _names(fused) == ["B", "A"]


def test_rrf_identifies_chunks_by_video_and_index() -> None:
    same_index_other_video = SearchHit(
        chunk=Chunk(text="text X", timestamp_start=0, timestamp_end=1,
                    chunk_index=ord("A"), video_id="w"),
        score=0.5,
    )
    fused = hybrid.rrf_fuse([[_hit("A")], [same_index_other_video]], k=60)
    assert len(fused) == 2


def test_rrf_defaults_k_from_settings(mocker) -> None:
    mocker.patch.object(hybrid.settings, "rrf_k", 0)
    assert hybrid.rrf_fuse([[_hit("A")]])[0].score == pytest.approx(1.0)


def test_rrf_of_nothing_is_empty() -> None:
    assert hybrid.rrf_fuse([[], []]) == []


# ── hybrid_search ────────────────────────────────────────────────────────────

@pytest.fixture
def arms(mocker):
    """Mock both search arms and the query embedder."""
    mocker.patch.object(embedder, "embed_query", return_value=[0.1] * 4)
    dense = mocker.patch.object(
        vectorstore, "search_dense", return_value=[_hit("A", 0.9), _hit("B", 0.8)]
    )
    sparse = mocker.patch.object(
        vectorstore, "search_sparse", return_value=[_hit("C", 7.0), _hit("A", 5.0)]
    )
    return dense, sparse


def test_hybrid_search_fuses_both_arms_and_truncates(arms) -> None:
    hits = hybrid.hybrid_search("ridge là gì", top_k=2, mode="hybrid")
    assert _names(hits) == ["A", "C"]


def test_mode_defaults_to_the_configured_retrieval_mode(arms, mocker) -> None:
    dense, sparse = arms
    mocker.patch.object(hybrid.settings, "retrieval_mode", "dense")

    hits = hybrid.hybrid_search("q")

    sparse.assert_not_called()
    assert _names(hits) == ["A", "B"]

    mocker.patch.object(hybrid.settings, "retrieval_mode", "hybrid")
    assert _names(hybrid.hybrid_search("q", top_k=2)) == ["A", "C"]


def test_hybrid_search_defaults_to_rerank_top_n(arms, mocker) -> None:
    mocker.patch.object(hybrid.settings, "rerank_top_n", 1)
    assert len(hybrid.hybrid_search("q")) == 1


def test_hybrid_search_passes_video_filter_to_both_arms(arms) -> None:
    dense, sparse = arms

    hybrid.hybrid_search("q", video_ids=["v"], mode="hybrid")

    assert dense.call_args.kwargs["video_ids"] == ["v"]
    assert sparse.call_args.kwargs["video_ids"] == ["v"]


def test_dense_mode_skips_the_sparse_arm_and_keeps_cosine_scores(arms) -> None:
    dense, sparse = arms

    hits = hybrid.hybrid_search("q", mode="dense")

    sparse.assert_not_called()
    assert [h.score for h in hits] == [0.9, 0.8]


def test_sparse_mode_skips_the_dense_arm_and_the_embedder(arms) -> None:
    dense, _ = arms

    hits = hybrid.hybrid_search("q", mode="sparse")

    dense.assert_not_called()
    embedder.embed_query.assert_not_called()
    assert _names(hits) == ["C", "A"]


def test_unknown_mode_is_rejected(arms) -> None:
    with pytest.raises(ValueError, match="mode"):
        hybrid.hybrid_search("q", mode="bm25")
