"""Keyword (BM25-style) sparse vectors for the sparse arm of hybrid retrieval.

Dense bge-m3 vectors match meaning; these match exact words — names and
jargon like "LASSO", "MSE" or "Ridge" that a dense vector blurs together.

How BM25 maps onto Qdrant:
  - Term frequency is computed here, with BM25's saturation (a word said ten
    times is not worth ten times one mention).
  - IDF is computed by Qdrant over the whole collection (the sparse vector is
    configured with Modifier.IDF), so it stays correct as videos are added.
  - Length normalisation is skipped (BM25's b = 0): the chunker cuts every
    chunk to ~chunk_size_tokens, so lengths barely vary.

Vietnamese is tokenised into syllables ("học máy" → "học", "máy"), not words.
IDF already pushes filler syllables ("à", "cái", "thì") towards zero, so no
stopword list is needed.
"""
from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter

from qdrant_client import models

from src.youtube_rag.config import settings

# Letters (any script, incl. Vietnamese) and digits; everything else separates.
_TOKEN_RE = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Lower-cased syllables/words of *text*.

    NFC first: the same Vietnamese letter ("ồ") can arrive precomposed or as a
    base letter plus combining marks, and the two forms would never match.
    """
    return _TOKEN_RE.findall(unicodedata.normalize("NFC", text).casefold())


def _token_id(token: str) -> int:
    """Stable uint32 index for a token.

    Not hash(): Python salts str hashes per process, so ingest and query would
    disagree. A rare crc32 collision only merges two words' counts.
    """
    return zlib.crc32(token.encode("utf-8"))


def _to_sparse(weights: Counter[int]) -> models.SparseVector:
    indices = sorted(weights)
    return models.SparseVector(indices=indices, values=[float(weights[i]) for i in indices])


def document_vector(text: str) -> models.SparseVector:
    """Sparse vector for a stored chunk: saturated term frequency per token."""
    k1 = settings.bm25_k1
    counts = Counter(_token_id(t) for t in tokenize(text))
    return _to_sparse(Counter({i: tf * (k1 + 1) / (tf + k1) for i, tf in counts.items()}))


def query_vector(text: str) -> models.SparseVector:
    """Sparse vector for a question: each distinct token counts once."""
    return _to_sparse(Counter({_token_id(t): 1 for t in set(tokenize(text))}))
