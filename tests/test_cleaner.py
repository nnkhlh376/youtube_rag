"""Tests for src.youtube_rag.ingestion.cleaner.

The punctuation model is mocked — no network access or real model download.
"""
from __future__ import annotations

from src.youtube_rag.ingestion import cleaner
from src.youtube_rag.ingestion.transcript import Segment


def _mock_model(mocker, restore_punctuation_return: str):
    model_instance = mocker.Mock()
    model_instance.restore_punctuation.return_value = restore_punctuation_return
    mocker.patch(
        "deepmultilingualpunctuation.PunctuationModel", return_value=model_instance
    )
    return model_instance


def test_deep_punctuation_restores_and_realigns_segments(mocker) -> None:
    segments = [
        Segment(start=0.0, end=1.0, text="xin chao cac ban"),
        Segment(start=1.0, end=2.5, text="hom nay minh hoc rag"),
    ]
    # Same 8 words back, now punctuated — confidence check needs >=20% of
    # segments ending in sentence-final punctuation, so end both here.
    _mock_model(mocker, "Xin chào các bạn. Hôm nay mình học rag.")

    result = cleaner._deep_punctuation(segments)

    assert [s.text for s in result] == [
        "Xin chào các bạn.",
        "Hôm nay mình học rag.",
    ]
    # Timestamps must be untouched by punctuation restoration.
    assert result[0].start == 0.0
    assert result[0].end == 1.0
    assert result[1].start == 1.0
    assert result[1].end == 2.5


def test_deep_punctuation_falls_back_when_word_count_changes(mocker) -> None:
    segments = [Segment(start=0.0, end=1.0, text="xin chao cac ban")]
    # Model returns a different word count than it was given — can't realign.
    _mock_model(mocker, "Xin chào.")

    result = cleaner._deep_punctuation(segments)

    # Falls back to the gap-based splitter on the original segments.
    assert result == cleaner._gap_based_sentences(segments)


def test_deep_punctuation_falls_back_when_confidence_low(mocker) -> None:
    segments = [
        Segment(start=0.0, end=1.0, text="xin chao"),
        Segment(start=1.0, end=2.0, text="cac ban"),
        Segment(start=2.0, end=3.0, text="hom nay"),
        Segment(start=3.0, end=4.0, text="minh hoc rag"),
        Segment(start=4.0, end=5.0, text="rat vui"),
    ]
    # Same word count back, but no punctuation added anywhere — below the
    # 20% confidence threshold, so this should trigger the gap-based fallback.
    flat_text = " ".join(w for s in segments for w in s.text.split())
    _mock_model(mocker, flat_text)

    result = cleaner._deep_punctuation(segments)

    assert result == cleaner._gap_based_sentences(segments)


def test_restore_punctuation_uses_deep_model_when_available(mocker) -> None:
    segments = [Segment(start=0.0, end=1.0, text="xin chao cac ban")]
    _mock_model(mocker, "Xin chào các bạn.")

    result = cleaner._restore_punctuation(segments)

    assert result[0].text == "Xin chào các bạn."
