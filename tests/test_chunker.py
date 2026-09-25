"""Tests for src.youtube_rag.ingestion.chunker.

Windowing/overlap tests mock _token_count with a simple word-count function
so the arithmetic is exact and doesn't depend on tiktoken's real BPE output.
"""
from __future__ import annotations

from src.youtube_rag.ingestion import chunker
from src.youtube_rag.ingestion.transcript import Segment


def _mock_word_count_tokenizer(mocker) -> None:
    mocker.patch.object(chunker, "_token_count", side_effect=lambda t: len(t.split()))


def test_chunk_empty_segments_returns_empty_list() -> None:
    assert chunker.chunk([], video_id="vid") == []


def test_chunk_windows_and_overlaps_across_whole_segments(mocker) -> None:
    _mock_word_count_tokenizer(mocker)
    mocker.patch.object(chunker.settings, "chunk_size_tokens", 6)
    mocker.patch.object(chunker.settings, "chunk_overlap_pct", 0.5)
    mocker.patch.object(chunker, "MIN_CHUNK_TOKENS", 2)

    segments = [
        Segment(start=0.0, end=1.0, text="a b c"),
        Segment(start=1.0, end=2.0, text="d e f"),
        Segment(start=2.0, end=3.0, text="g h i"),
        Segment(start=3.0, end=4.0, text="j k l"),
        Segment(start=4.0, end=5.0, text="m n o"),
    ]

    chunks = chunker.chunk(segments, video_id="vid123", video_title="Demo")

    assert [c.text for c in chunks] == [
        "a b c d e f",
        "d e f g h i",
        "g h i j k l",
        "j k l m n o",
    ]
    # Consecutive chunks overlap by one segment (50% overlap of a 2-segment window).
    assert [(c.timestamp_start, c.timestamp_end) for c in chunks] == [
        (0.0, 2.0),
        (1.0, 3.0),
        (2.0, 4.0),
        (3.0, 5.0),
    ]
    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]
    assert all(c.video_id == "vid123" and c.video_title == "Demo" for c in chunks)


def test_chunk_oversized_single_segment_is_not_split(mocker) -> None:
    _mock_word_count_tokenizer(mocker)
    mocker.patch.object(chunker.settings, "chunk_size_tokens", 6)
    mocker.patch.object(chunker.settings, "chunk_overlap_pct", 0.5)
    mocker.patch.object(chunker, "MIN_CHUNK_TOKENS", 2)

    long_text = " ".join(f"word{i}" for i in range(10))  # 10 words > window of 6
    segments = [Segment(start=0.0, end=9.0, text=long_text)]

    chunks = chunker.chunk(segments, video_id="vid")

    assert len(chunks) == 1
    assert chunks[0].text == long_text
    assert chunks[0].timestamp_start == 0.0
    assert chunks[0].timestamp_end == 9.0


def test_chunk_drops_short_tail_chunk_with_real_tokenizer() -> None:
    segments = [Segment(start=0.0, end=1.0, text="hello world")]

    assert chunker.chunk(segments, video_id="vid") == []
