"""Timestamp-aware sliding window chunker.

Week 2, Day 3.

Each output chunk records the timestamp_start/end of its constituent segments
so the UI can generate a YouTube deep-link:
    https://youtube.com/watch?v={video_id}&t={int(timestamp_start)}

Chunk size and overlap are read from settings (CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_PCT).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import tiktoken

from src.youtube_rag.config import settings
from src.youtube_rag.ingestion.transcript import Segment

logger = logging.getLogger(__name__)

# Chunks shorter than this (the leftover tail at the end of a video) are dropped.
MIN_CHUNK_TOKENS: int = 50

_tokenizer: tiktoken.Encoding | None = None


def _get_tokenizer() -> tiktoken.Encoding:
    """Lazily load the encoding — it fetches data on first use, so don't
    pay that cost (or need network) just for importing this module."""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = tiktoken.get_encoding("cl100k_base")
    return _tokenizer


@dataclass
class Chunk:
    """One indexable chunk ready for embedding and storage."""
    text: str
    timestamp_start: float   # seconds — start of first segment in this chunk
    timestamp_end: float     # seconds — end of last segment in this chunk
    chunk_index: int
    video_id: str
    video_title: str = ""
    source: str = "youtube"  # "youtube" | "file" — decides how a citation links back


def chunk(
    segments: list[Segment],
    video_id: str,
    video_title: str = "",
    source: str = "youtube",
) -> list[Chunk]:
    """Split *segments* into overlapping token-bounded chunks.

    The window slides over whole *segments*, never splitting one mid-sentence
    — a window grows by adding segments until the next one would push it past
    chunk_size_tokens, then the next window starts far enough back (in
    tokens) to give the configured overlap. A single segment longer than
    chunk_size_tokens still becomes its own (oversized) chunk rather than
    being cut in half.

    Known tradeoffs of sliding at segment (not token) granularity:
      - Actual overlap only approximates chunk_overlap_pct — it's rounded to
        whole segments, so it drifts further from the target with longer or
        more unevenly-sized segments.
      - The final chunk takes whatever segments are left after the last full
        window, so it can overlap heavily with the second-to-last chunk if
        little content remains — occasional near-duplicate chunks near the
        end of a video are expected, not a bug to chase.
    """
    if not segments:
        return []

    token_counts = [_token_count(s.text) for s in segments]
    window_tokens = settings.chunk_size_tokens
    step_tokens = int(window_tokens * (1 - settings.chunk_overlap_pct))

    chunks: list[Chunk] = []
    n = len(segments)
    start = 0

    while start < n:
        end = start
        total = 0
        while end < n and total + token_counts[end] <= window_tokens:
            total += token_counts[end]
            end += 1
        if end == start:   # single segment already exceeds the window
            end = start + 1

        window = segments[start:end]
        text = " ".join(s.text for s in window)

        # Only drop for being short when this is genuinely a leftover tail
        # *after* real chunks already exist — never drop a video's only
        # window just because the whole thing is under MIN_CHUNK_TOKENS,
        # and never drop a short window that has more segments after it
        # (that would leave a hole in coverage, not trim a residual).
        is_leftover_tail = end >= n and chunks
        if not is_leftover_tail or _token_count(text) >= MIN_CHUNK_TOKENS:
            chunks.append(Chunk(
                text=text,
                timestamp_start=window[0].start,
                timestamp_end=window[-1].end,
                chunk_index=len(chunks),
                video_id=video_id,
                video_title=video_title,
                source=source,
            ))

        if end >= n:
            break

        # Advance the window start by ~step_tokens (in whole segments) so
        # consecutive chunks overlap instead of jumping straight to `end`.
        new_start = start
        advanced = 0
        while new_start < end and advanced < step_tokens:
            advanced += token_counts[new_start]
            new_start += 1
        start = new_start if new_start > start else start + 1

    logger.info("Chunked %d segments into %d chunks for video=%s.", n, len(chunks), video_id)
    return chunks


def _token_count(text: str) -> int:
    return len(_get_tokenizer().encode(text))
