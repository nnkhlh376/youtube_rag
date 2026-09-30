"""Tests for src.youtube_rag.retrieval.embedder.

The real SentenceTransformer model is never loaded here — it's ~2GB and
needs network on first use. Instead we mock embedder._get_model() to return
a stub with the same .encode(...) interface.
"""
from __future__ import annotations

import numpy as np

from src.youtube_rag.retrieval import embedder


class _StubModel:
    """Mimics SentenceTransformer.encode() just enough for these tests."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def encode(self, texts, **kwargs):
        self.calls.append({"texts": texts, "kwargs": kwargs})
        if isinstance(texts, str):
            return np.array([0.1, 0.2, 0.3])
        return np.array([[0.1, 0.2, 0.3] for _ in texts])


def test_embed_texts_empty_list_returns_empty_list_without_loading_model(mocker) -> None:
    spy = mocker.patch.object(embedder, "_get_model")
    assert embedder.embed_texts([]) == []
    spy.assert_not_called()


def test_embed_texts_returns_plain_list_of_lists(mocker) -> None:
    stub = _StubModel()
    mocker.patch.object(embedder, "_get_model", return_value=stub)

    result = embedder.embed_texts(["a", "b"])

    assert result == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
    assert isinstance(result, list)
    assert all(isinstance(v, list) for v in result)


def test_embed_texts_passes_batch_size_and_normalizes(mocker) -> None:
    stub = _StubModel()
    mocker.patch.object(embedder, "_get_model", return_value=stub)
    mocker.patch.object(embedder.settings, "embedding_batch_size", 64)

    embedder.embed_texts(["a", "b", "c"])

    kwargs = stub.calls[0]["kwargs"]
    assert kwargs["batch_size"] == 64
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["show_progress_bar"] is True


def test_embed_query_returns_single_flat_vector(mocker) -> None:
    stub = _StubModel()
    mocker.patch.object(embedder, "_get_model", return_value=stub)

    result = embedder.embed_query("hello")

    assert result == [0.1, 0.2, 0.3]
    kwargs = stub.calls[0]["kwargs"]
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["show_progress_bar"] is False


def test_get_model_is_lazy_and_cached(mocker) -> None:
    mocker.patch.object(embedder, "_model", None)
    fake_cls = mocker.patch("sentence_transformers.SentenceTransformer")
    fake_cls.return_value = _StubModel()

    m1 = embedder._get_model()
    m2 = embedder._get_model()

    assert m1 is m2
    fake_cls.assert_called_once_with(embedder.settings.embedding_model)
