"""Local embeddings via bge-m3 (sentence-transformers).

Week 3, Day 3.

Only settings.embedding_provider="local" is implemented — this module always
loads settings.embedding_model (bge-m3 by default) on the CPU/GPU sentence-
transformers picks automatically. An OpenAI branch (embedding_provider=
"openai") is not implemented yet; add one only when actually needed (e.g.
comparing providers in Week 6), keeping this module's local path untouched.

Usage:
    python -m src.youtube_rag.retrieval.embedder "some text to embed"
"""
from __future__ import annotations

import logging

from src.youtube_rag.config import settings

logger = logging.getLogger(__name__)

_model = None  # lazy-loaded — see _get_model()


def _get_model():
    """Lazily load the SentenceTransformer model — it downloads/loads several
    GB on first use, so don't pay that cost (or need it at all) just for
    importing this module."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model=%s …", settings.embedding_model)
        _model = SentenceTransformer(settings.embedding_model)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed many texts (e.g. all chunks of a video) for indexing.

    Encodes in batches of settings.embedding_batch_size with a progress bar —
    use this for ingestion, not single queries.
    """
    if not texts:
        return []

    model = _get_model()
    vectors = model.encode(
        texts,
        batch_size=settings.embedding_batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,  # cosine similarity == dot product
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """Embed a single query string for search.

    bge-m3 needs no special query prefix (unlike e.g. e5 models), so this is
    just a plain single-text encode — no batching, no progress bar.
    """
    model = _get_model()
    vector = model.encode(
        text,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return vector.tolist()


# ── CLI entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if sys.stdout.encoding.lower() != "utf-8":
        # Windows consoles default to a legacy codepage that can't encode
        # Vietnamese diacritics — force UTF-8, same as transcript.py's CLI.
        sys.stdout.reconfigure(encoding="utf-8")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    if len(sys.argv) < 2:
        print('Usage: python -m src.youtube_rag.retrieval.embedder "some text"')
        sys.exit(1)

    text = sys.argv[1]
    vector = embed_query(text)
    print(f"model={settings.embedding_model}  dims={len(vector)}")
    print(f"first 8 values: {vector[:8]}")
