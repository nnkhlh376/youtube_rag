"""Tests for src.youtube_rag.retrieval.vectorstore.

No running Qdrant is needed — vectorstore._get_client() is mocked, so these
tests assert on the requests that *would* be sent.
"""
from __future__ import annotations

import pytest
from qdrant_client import models

from src.youtube_rag.ingestion.chunker import Chunk
from src.youtube_rag.retrieval import sparse, vectorstore


def _make_chunk(index: int = 0, video_id: str = "vid123", source: str = "youtube") -> Chunk:
    return Chunk(
        text=f"chunk text {index}",
        timestamp_start=float(index * 10),
        timestamp_end=float(index * 10 + 9),
        chunk_index=index,
        video_id=video_id,
        video_title="Demo Video",
        source=source,
    )


@pytest.fixture
def client(mocker):
    """A mock QdrantClient wired into vectorstore."""
    fake = mocker.MagicMock()
    mocker.patch.object(vectorstore, "_get_client", return_value=fake)
    return fake


def _conditions(query_filter: models.Filter) -> dict[str, str | list[str]]:
    """{field: value} for every condition in a Filter's must-list (MatchAny → list)."""
    return {
        c.key: c.match.any if isinstance(c.match, models.MatchAny) else c.match.value
        for c in query_filter.must
    }


# ── point IDs ────────────────────────────────────────────────────────────────

def test_point_id_is_stable_across_calls() -> None:
    assert vectorstore._point_id("vid", 3) == vectorstore._point_id("vid", 3)


def test_point_id_differs_per_video_and_index() -> None:
    assert vectorstore._point_id("vid", 0) != vectorstore._point_id("vid", 1)
    assert vectorstore._point_id("vidA", 0) != vectorstore._point_id("vidB", 0)


# ── create_collection ────────────────────────────────────────────────────────

def _existing_collection(client, sparse_vectors) -> None:
    client.collection_exists.return_value = True
    client.get_collection.return_value.config.params.sparse_vectors = sparse_vectors


def test_create_collection_keeps_existing_one_but_ensures_indexes(client) -> None:
    _existing_collection(client, {vectorstore.SPARSE_VECTOR: models.SparseVectorParams()})

    vectorstore.create_collection()

    client.create_collection.assert_not_called()
    client.delete_collection.assert_not_called()
    # Indexes are back-filled on an existing collection too (e.g. "source",
    # which was added after the first collections were created).
    indexed = {c.kwargs["field_name"] for c in client.create_payload_index.call_args_list}
    assert indexed == set(vectorstore.INDEXED_FIELDS)


@pytest.mark.parametrize("sparse_vectors", [None, {}])
def test_create_collection_rejects_a_pre_hybrid_collection(client, sparse_vectors) -> None:
    _existing_collection(client, sparse_vectors)

    with pytest.raises(RuntimeError, match="reset"):
        vectorstore.create_collection()
    client.create_collection.assert_not_called()


def test_create_collection_creates_dense_and_sparse_vectors(client) -> None:
    client.collection_exists.return_value = False

    vectorstore.create_collection()

    kwargs = client.create_collection.call_args.kwargs
    dense = kwargs["vectors_config"][vectorstore.DENSE_VECTOR]
    assert dense.size == vectorstore.VECTOR_SIZE
    assert dense.distance == models.Distance.COSINE
    sparse_params = kwargs["sparse_vectors_config"][vectorstore.SPARSE_VECTOR]
    assert sparse_params.modifier == models.Modifier.IDF
    indexed = {c.kwargs["field_name"] for c in client.create_payload_index.call_args_list}
    assert indexed == {"video_id", "source"}


def test_create_collection_with_recreate_drops_the_old_one_first(client) -> None:
    client.collection_exists.return_value = True

    vectorstore.create_collection(recreate=True)

    client.delete_collection.assert_called_once()
    client.create_collection.assert_called_once()


# ── upsert_chunks ────────────────────────────────────────────────────────────

def test_upsert_chunks_rejects_mismatched_lengths(client) -> None:
    with pytest.raises(ValueError, match="must match"):
        vectorstore.upsert_chunks([_make_chunk()], [[0.1], [0.2]])
    client.upsert.assert_not_called()


def test_upsert_chunks_empty_writes_nothing(client) -> None:
    assert vectorstore.upsert_chunks([], []) == 0
    client.upsert.assert_not_called()


def test_upsert_chunks_writes_payload_with_timestamps_and_source(client) -> None:
    chunks = [_make_chunk(0), _make_chunk(1, video_id="file-abc", source="file")]
    vectors = [[0.1] * 4, [0.2] * 4]

    written = vectorstore.upsert_chunks(chunks, vectors)

    assert written == 2
    points = client.upsert.call_args.kwargs["points"]
    assert [p.id for p in points] == [
        vectorstore._point_id("vid123", 0),
        vectorstore._point_id("file-abc", 1),
    ]
    assert points[0].payload["source"] == "youtube"
    assert points[0].vector[vectorstore.DENSE_VECTOR] == [0.1] * 4
    assert points[0].vector[vectorstore.SPARSE_VECTOR] == sparse.document_vector("chunk text 0")
    assert points[1].payload == {
        "text": "chunk text 1",
        "timestamp_start": 10.0,
        "timestamp_end": 19.0,
        "chunk_index": 1,
        "video_id": "file-abc",
        "video_title": "Demo Video",
        "source": "file",
    }


def test_upsert_chunks_splits_into_batches(client, mocker) -> None:
    mocker.patch.object(vectorstore, "UPSERT_BATCH_SIZE", 2)
    chunks = [_make_chunk(i) for i in range(5)]
    vectors = [[0.1] * 4 for _ in range(5)]

    vectorstore.upsert_chunks(chunks, vectors)

    batch_sizes = [len(call.kwargs["points"]) for call in client.upsert.call_args_list]
    assert batch_sizes == [2, 2, 1]


# ── search ───────────────────────────────────────────────────────────────────

def _scored_point(mocker, score: float = 0.9, drop: tuple[str, ...] = (), **overrides):
    payload = {
        "text": "hello world",
        "timestamp_start": 26.0,
        "timestamp_end": 40.0,
        "chunk_index": 2,
        "video_id": "vid123",
        "video_title": "Demo Video",
        "source": "youtube",
    }
    payload.update(overrides)
    for key in drop:
        payload.pop(key)
    point = mocker.MagicMock()
    point.payload = payload
    point.score = score
    return point


def test_search_dense_reconstructs_chunk_and_keeps_timestamps(client, mocker) -> None:
    client.query_points.return_value.points = [
        _scored_point(mocker, score=0.87, video_id="file-abc", source="file"),
    ]

    hits = vectorstore.search_dense([0.1] * 4, top_k=5)

    assert len(hits) == 1
    assert hits[0].score == 0.87
    assert hits[0].chunk.timestamp_start == 26.0
    assert hits[0].chunk.video_id == "file-abc"
    assert hits[0].chunk.source == "file"
    assert client.query_points.call_args.kwargs["limit"] == 5
    assert client.query_points.call_args.kwargs["using"] == vectorstore.DENSE_VECTOR


def test_search_treats_points_without_source_as_youtube(client, mocker) -> None:
    # Points written before the "source" field existed.
    client.query_points.return_value.points = [_scored_point(mocker, drop=("source",))]

    hits = vectorstore.search_dense([0.1] * 4)

    assert hits[0].chunk.source == "youtube"


def test_search_dense_defaults_limit_to_dense_top_k(client, mocker) -> None:
    client.query_points.return_value.points = []
    mocker.patch.object(vectorstore.settings, "dense_top_k", 42)

    vectorstore.search_dense([0.1] * 4)

    assert client.query_points.call_args.kwargs["limit"] == 42


def test_search_without_filters_sends_no_filter(client) -> None:
    client.query_points.return_value.points = []

    vectorstore.search_dense([0.1] * 4)

    assert client.query_points.call_args.kwargs["query_filter"] is None


def test_search_with_video_ids_matches_any_of_them(client) -> None:
    client.query_points.return_value.points = []

    vectorstore.search_dense([0.1] * 4, video_ids=["vid123", "vid456"])

    query_filter = client.query_points.call_args.kwargs["query_filter"]
    assert _conditions(query_filter) == {"video_id": ["vid123", "vid456"]}


def test_search_with_source_filters_on_it(client) -> None:
    client.query_points.return_value.points = []

    vectorstore.search_dense([0.1] * 4, source="file")

    query_filter = client.query_points.call_args.kwargs["query_filter"]
    assert _conditions(query_filter) == {"source": "file"}


def test_search_combines_video_and_source_filters(client) -> None:
    client.query_points.return_value.points = []

    vectorstore.search_dense([0.1] * 4, video_ids=["file-abc"], source="file")

    query_filter = client.query_points.call_args.kwargs["query_filter"]
    assert _conditions(query_filter) == {"video_id": ["file-abc"], "source": "file"}


def test_search_tolerates_a_point_with_no_payload(client, mocker) -> None:
    point = mocker.MagicMock()
    point.payload = None
    point.score = 0.5
    client.query_points.return_value.points = [point]

    hits = vectorstore.search_dense([0.1] * 4)

    assert hits[0].chunk.text == ""
    assert hits[0].chunk.timestamp_start == 0.0


def test_search_sparse_queries_the_sparse_vector_with_the_question(client, mocker) -> None:
    client.query_points.return_value.points = [_scored_point(mocker, score=3.2)]
    mocker.patch.object(vectorstore.settings, "sparse_top_k", 17)

    hits = vectorstore.search_sparse("Hồi quy Ridge", video_ids=["vid123"])

    kwargs = client.query_points.call_args.kwargs
    assert kwargs["using"] == vectorstore.SPARSE_VECTOR
    assert kwargs["query"] == sparse.query_vector("Hồi quy Ridge")
    assert kwargs["limit"] == 17
    assert _conditions(kwargs["query_filter"]) == {"video_id": ["vid123"]}
    assert hits[0].score == 3.2


def test_search_sparse_with_no_words_skips_the_query(client) -> None:
    assert vectorstore.search_sparse("?!  …") == []
    client.query_points.assert_not_called()


# ── count / delete_video ─────────────────────────────────────────────────────

def test_count_filters_by_source(client) -> None:
    client.count.return_value.count = 7

    assert vectorstore.count(source="file") == 7
    assert _conditions(client.count.call_args.kwargs["count_filter"]) == {"source": "file"}


def test_delete_video_selects_only_that_video(client) -> None:
    vectorstore.delete_video("vid123")

    selector = client.delete.call_args.kwargs["points_selector"]
    assert _conditions(selector.filter) == {"video_id": "vid123"}


def test_is_indexed_checks_for_points_of_that_video(client) -> None:
    client.count.return_value.count = 0
    assert vectorstore.is_indexed("vid123") is False

    client.count.return_value.count = 4
    assert vectorstore.is_indexed("vid123") is True
    assert _conditions(client.count.call_args.kwargs["count_filter"]) == {"video_id": "vid123"}
