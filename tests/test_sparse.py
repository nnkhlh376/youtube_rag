"""Tests for src.youtube_rag.retrieval.sparse (keyword vectors)."""
from __future__ import annotations

import unicodedata

import pytest

from src.youtube_rag.retrieval import sparse


def _weights(vector) -> dict[int, float]:
    return dict(zip(vector.indices, vector.values, strict=True))


# ── tokenize ─────────────────────────────────────────────────────────────────

def test_tokenize_splits_vietnamese_into_lowercase_syllables() -> None:
    assert sparse.tokenize("Hồi quy Ridge là gì?") == ["hồi", "quy", "ridge", "là", "gì"]


def test_tokenize_treats_composed_and_decomposed_diacritics_alike() -> None:
    composed = unicodedata.normalize("NFC", "Hồi quy")
    decomposed = unicodedata.normalize("NFD", "Hồi quy")
    assert composed != decomposed
    assert sparse.tokenize(composed) == sparse.tokenize(decomposed)


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("MSE, MAE & R²", ["mse", "mae", "r²"]),
        ("L2-regularization", ["l2", "regularization"]),
        ("snake_case", ["snake", "case"]),
        ("?! …", []),
    ],
)
def test_tokenize_splits_on_punctuation_and_keeps_digits(text: str, tokens: list[str]) -> None:
    assert sparse.tokenize(text) == tokens


# ── vectors ──────────────────────────────────────────────────────────────────

def test_token_ids_are_stable_across_processes() -> None:
    # crc32, not hash(): hash() is salted per process, which would make the
    # query and the stored chunks disagree.
    assert sparse._token_id("ridge") == 1537537904


def test_document_vector_saturates_repeated_words(mocker) -> None:
    mocker.patch.object(sparse.settings, "bm25_k1", 1.2)

    weights = _weights(sparse.document_vector("lasso lasso lasso ridge"))

    once, thrice = weights[sparse._token_id("ridge")], weights[sparse._token_id("lasso")]
    assert once == pytest.approx(1.0)                    # tf=1 → (k1+1)/(1+k1)
    assert thrice == pytest.approx(3 * 2.2 / (3 + 1.2))  # ≈1.57, not 3
    assert once < thrice < 3 * once


def test_document_vector_indices_are_sorted_and_unique() -> None:
    vector = sparse.document_vector("b a b c a")
    assert vector.indices == sorted(set(vector.indices))


def test_query_vector_counts_each_word_once() -> None:
    weights = _weights(sparse.query_vector("gradient gradient descent"))
    assert weights == {
        sparse._token_id("gradient"): 1.0,
        sparse._token_id("descent"): 1.0,
    }


def test_query_and_document_vectors_share_indices() -> None:
    query = set(sparse.query_vector("Hồi quy LASSO").indices)
    document = set(sparse.document_vector("hôm nay ta học hồi quy lasso").indices)
    assert query <= document


def test_empty_text_gives_an_empty_vector() -> None:
    assert sparse.query_vector("").indices == []
    assert sparse.document_vector("...").indices == []
