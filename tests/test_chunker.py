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


def test_chunk_keeps_only_chunk_even_if_short_with_real_tokenizer() -> None:
    # A short video's only window must not be dropped — losing it would mean
    # the whole video is never indexed, which is worse than one small chunk.
    segments = [Segment(start=0.0, end=1.0, text="hello world")]

    chunks = chunker.chunk(segments, video_id="vid")

    assert len(chunks) == 1
    assert chunks[0].text == "hello world"


def test_chunk_keeps_small_midstream_window_but_drops_real_tail_residual(mocker) -> None:
    _mock_word_count_tokenizer(mocker)
    mocker.patch.object(chunker.settings, "chunk_size_tokens", 6)
    mocker.patch.object(chunker.settings, "chunk_overlap_pct", 0.5)
    mocker.patch.object(chunker, "MIN_CHUNK_TOKENS", 3)

    segments = [
        Segment(start=0.0, end=1.0, text="a b"),  # 2 words, fits
        # 8 words alone exceeds the window of 6 — forces the first window to
        # stop early and small, even though it's NOT the end of the video.
        Segment(start=1.0, end=2.0, text="w1 w2 w3 w4 w5 w6 w7 w8"),
        Segment(start=2.0, end=3.0, text="z"),  # 1 word — genuine tail residue
    ]

    chunks = chunker.chunk(segments, video_id="vid")

    # The small first window is kept (more content follows — not a residual).
    assert chunks[0].text == "a b"
    # The oversized segment becomes its own chunk, unsplit.
    assert chunks[1].text == "w1 w2 w3 w4 w5 w6 w7 w8"
    # The short trailing residue after real chunks already exist is dropped.
    assert all(c.text != "z" for c in chunks)


def test_chunk_carries_source_onto_every_chunk(mocker) -> None:
    _mock_word_count_tokenizer(mocker)
    mocker.patch.object(chunker.settings, "chunk_size_tokens", 6)
    mocker.patch.object(chunker.settings, "chunk_overlap_pct", 0.5)
    mocker.patch.object(chunker, "MIN_CHUNK_TOKENS", 2)
    segments = [
        Segment(start=0.0, end=1.0, text="a b c"),
        Segment(start=1.0, end=2.0, text="d e f"),
        Segment(start=2.0, end=3.0, text="g h i"),
    ]

    file_chunks = chunker.chunk(segments, video_id="file-abc", source="file")
    default_chunks = chunker.chunk(segments, video_id="vid")

    assert file_chunks and all(c.source == "file" for c in file_chunks)
    assert default_chunks and all(c.source == "youtube" for c in default_chunks)
