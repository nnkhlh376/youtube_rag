"""Tests for src.youtube_rag.ingestion.cleaner.

The punctuation model is mocked — no network access or real model download.
"""
from __future__ import annotations

import sys

from src.youtube_rag.ingestion import cleaner
from src.youtube_rag.ingestion.transcript import Segment


def _mock_model(mocker, restore_punctuation_return: str):
    model_instance = mocker.Mock()
    model_instance.restore_punctuation.return_value = restore_punctuation_return
    # deepmultilingualpunctuation is an optional extra — install a stand-in
    # module so these tests run whether or not the real one is installed.
    fake_module = mocker.Mock()
    fake_module.PunctuationModel.return_value = model_instance
    mocker.patch.dict(sys.modules, {"deepmultilingualpunctuation": fake_module})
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


# ── clean(): caption kind decides whether punctuation is restored ────────────

def test_clean_skips_punctuation_restoration_for_non_auto_captions(mocker) -> None:
    restore = mocker.patch.object(cleaner, "_restore_punctuation")
    segments = [
        Segment(start=0.0, end=1.0, text="Hello there."),
        Segment(start=1.1, end=2.0, text="How are you?"),
    ]

    result = cleaner.clean(segments, is_auto_generated=False)

    restore.assert_not_called()
    assert [s.text for s in result] == ["Hello there.", "How are you?"]


# ── _gap_based_sentences ─────────────────────────────────────────────────────

def test_gap_based_splits_at_long_pauses() -> None:
    segments = [
        Segment(start=0.0, end=1.0, text="a"),
        Segment(start=1.1, end=2.0, text="b"),   # 0.1s gap → same sentence
        Segment(start=4.0, end=5.0, text="c"),   # 2.0s gap → new sentence
    ]

    result = cleaner._gap_based_sentences(segments)

    assert [s.text for s in result] == ["a b", "c"]
    assert (result[0].start, result[0].end) == (0.0, 2.0)
    assert (result[1].start, result[1].end) == (4.0, 5.0)


def test_gap_based_caps_sentence_length_for_continuous_speech(mocker) -> None:
    mocker.patch.object(cleaner, "MAX_SENTENCE_S", 10.0)
    # 30 back-to-back one-second segments with no pause anywhere — without
    # the cap this all merged into a single 30-second "sentence".
    segments = [Segment(start=float(i), end=float(i + 1), text=f"w{i}") for i in range(30)]

    result = cleaner._gap_based_sentences(segments)

    assert [s.start for s in result] == [0.0, 10.0, 20.0]
    assert all(s.end - s.start <= 10.0 for s in result)
    # Every word kept, in order.
    assert " ".join(s.text for s in result).split() == [f"w{i}" for i in range(30)]


def test_gap_based_keeps_a_single_oversized_segment_whole(mocker) -> None:
    mocker.patch.object(cleaner, "MAX_SENTENCE_S", 10.0)
    segments = [
        Segment(start=0.0, end=25.0, text="one long segment"),
        Segment(start=25.1, end=26.0, text="next"),
    ]

    result = cleaner._gap_based_sentences(segments)

    assert [s.text for s in result] == ["one long segment", "next"]
