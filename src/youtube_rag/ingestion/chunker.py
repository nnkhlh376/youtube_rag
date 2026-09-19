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

_TOKENIZER = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    """One indexable chunk ready for embedding and storage."""
    text: str
    timestamp_start: float   # seconds — start of first segment in this chunk
    timestamp_end: float     # seconds — end of last segment in this chunk
    chunk_index: int
    video_id: str
    video_title: str = ""


def chunk(
    segments: list[Segment],
    video_id: str,
    video_title: str = "",
) -> list[Chunk]:
    """Split *segments* into overlapping token-bounded chunks.

    TODO (Week 2, Day 3):
    1. Tokenize each segment's text.
    2. Slide a window of settings.chunk_size_tokens tokens across segments,
       advancing by (1 - settings.chunk_overlap_pct) * chunk_size each step.
    3. Each window → one Chunk, with timestamp_start from its first segment
       and timestamp_end from its last.
    4. Drop chunks shorter than 50 tokens (end-of-video residual).
    """
    raise NotImplementedError("Implement in Week 2 Day 3")


def _token_count(text: str) -> int:
    return len(_TOKENIZER.encode(text))
