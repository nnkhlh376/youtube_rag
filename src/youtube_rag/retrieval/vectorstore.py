"""Qdrant wrapper: create / upsert / search / delete.

Week 3, Day 4.

Point IDs are derived from (video_id, chunk_index) via uuid5, so re-ingesting
the same video overwrites its points instead of duplicating them. The payload
carries timestamp_start/end all the way through, which is what lets answer.py
build a citation link for each chunk in Week 4.

YouTube videos and local files share one collection; the "source" payload
field ("youtube" | "file") tells them apart for filtering and citation links.

Usage (dev CLI):
    python -m src.youtube_rag.retrieval.vectorstore ingest "https://youtube.com/watch?v=..." [...]
    python -m src.youtube_rag.retrieval.vectorstore ingest-playlist "https://youtube.com/playlist?list=..."
    python -m src.youtube_rag.retrieval.vectorstore ingest-file "C:/path/to/video.mp4"
    python -m src.youtube_rag.retrieval.vectorstore search "your question"
    python -m src.youtube_rag.retrieval.vectorstore info
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from qdrant_client import QdrantClient, models

from src.youtube_rag.config import settings
from src.youtube_rag.ingestion.chunker import Chunk

if TYPE_CHECKING:
    from src.youtube_rag.ingestion.transcript import BatchResult, Transcript

logger = logging.getLogger(__name__)

# bge-m3 emits 1024-dim vectors. Switching embedding_model means the stored
# vectors are no longer comparable — recreate the collection when you do.
VECTOR_SIZE: int = 1024

# Points are upserted in batches of this size rather than one giant request.
UPSERT_BATCH_SIZE: int = 256

# Payload fields that get a keyword index, so filtering/deleting on them stays
# fast as the collection grows.
INDEXED_FIELDS: tuple[str, ...] = ("video_id", "source")

# Fixed namespace: the same (video_id, chunk_index) must always hash to the
# same point ID across runs, otherwise re-ingesting duplicates everything.
_POINT_NAMESPACE = uuid.UUID("7b2e0f5a-3c41-4e2f-9a6d-5e8c1d0b4a37")

_client: QdrantClient | None = None


def _get_client() -> QdrantClient:
    """Lazily connect — importing this module shouldn't require a running Qdrant."""
    global _client
    if _client is None:
        logger.info("Connecting to Qdrant at %s …", settings.qdrant_url)
        _client = QdrantClient(url=settings.qdrant_url)
    return _client


@dataclass
class SearchHit:
    """One retrieved chunk plus its similarity score."""
    chunk: Chunk
    score: float


# ── Collection management ─────────────────────────────────────────────────────

def create_collection(recreate: bool = False) -> None:
    """Create the collection if missing, and make sure its payload indexes exist.

    Args:
        recreate: drop an existing collection first. Needed when the embedding
            model changes, since old vectors live in a different space.
    """
    client = _get_client()
    name = settings.qdrant_collection

    exists = client.collection_exists(name)
    if exists and recreate:
        logger.warning("Dropping existing collection %r.", name)
        client.delete_collection(name)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )
        logger.info("Created collection %r (size=%d, cosine).", name, VECTOR_SIZE)

    # Idempotent — also back-fills indexes added after a collection was created.
    for field in INDEXED_FIELDS:
        client.create_payload_index(
            collection_name=name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


# ── Writing ───────────────────────────────────────────────────────────────────

def _point_id(video_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{video_id}:{chunk_index}"))


def upsert_chunks(chunks: list[Chunk], vectors: list[list[float]]) -> int:
    """Store *chunks* with their *vectors*. Returns the number of points written.

    Raises:
        ValueError: chunks and vectors have different lengths — almost always a
            bug upstream, and silently zipping them would misalign every payload.
    """
    if len(chunks) != len(vectors):
        raise ValueError(
            f"Got {len(chunks)} chunks but {len(vectors)} vectors — they must match."
        )
    if not chunks:
        return 0

    points = [
        models.PointStruct(
            id=_point_id(c.video_id, c.chunk_index),
            vector=vector,
            payload={
                "text": c.text,
                "timestamp_start": c.timestamp_start,
                "timestamp_end": c.timestamp_end,
                "chunk_index": c.chunk_index,
                "video_id": c.video_id,
                "video_title": c.video_title,
                "source": c.source,
            },
        )
        for c, vector in zip(chunks, vectors, strict=True)
    ]

    client = _get_client()
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(
            collection_name=settings.qdrant_collection,
            points=points[start:start + UPSERT_BATCH_SIZE],
            wait=True,
        )
    logger.info("Upserted %d points for video=%s.", len(points), chunks[0].video_id)
    return len(points)


def delete_video(video_id: str) -> None:
    """Remove every point belonging to *video_id*.

    Call this before re-ingesting a video: upsert alone only overwrites the
    indices it writes, so a shorter re-run would leave the old tail behind.
    """
    _get_client().delete(
        collection_name=settings.qdrant_collection,
        points_selector=models.FilterSelector(filter=_build_filter(video_id=video_id)),
        wait=True,
    )
    logger.info("Deleted all points for video=%s.", video_id)


# ── Reading ───────────────────────────────────────────────────────────────────

def search(
    query_vector: list[float],
    top_k: int | None = None,
    video_id: str | None = None,
    source: str | None = None,
) -> list[SearchHit]:
    """Return the nearest chunks to *query_vector*, closest first.

    Args:
        top_k: defaults to settings.dense_top_k (the dense arm of Week 4's
            hybrid retrieval, not the final count shown to a user).
        video_id: restrict the search to a single video.
        source: restrict to "youtube" or "file" chunks.
    """
    limit = top_k if top_k is not None else settings.dense_top_k

    response = _get_client().query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        limit=limit,
        query_filter=_build_filter(video_id=video_id, source=source),
        with_payload=True,
    )
    return [_to_hit(point) for point in response.points]


def count(video_id: str | None = None, source: str | None = None) -> int:
    """Number of stored points, optionally narrowed to one video or source."""
    result = _get_client().count(
        collection_name=settings.qdrant_collection,
        count_filter=_build_filter(video_id=video_id, source=source),
        exact=True,
    )
    return result.count


def _build_filter(
    video_id: str | None = None,
    source: str | None = None,
) -> models.Filter | None:
    """AND together whichever conditions are given; None when there are none."""
    conditions = [
        models.FieldCondition(key=key, match=models.MatchValue(value=value))
        for key, value in (("video_id", video_id), ("source", source))
        if value
    ]
    return models.Filter(must=conditions) if conditions else None


def _to_hit(point) -> SearchHit:
    """Rebuild a Chunk from a stored payload so callers keep working with Chunk."""
    payload = point.payload or {}
    return SearchHit(
        chunk=Chunk(
            text=payload.get("text", ""),
            timestamp_start=payload.get("timestamp_start", 0.0),
            timestamp_end=payload.get("timestamp_end", 0.0),
            chunk_index=payload.get("chunk_index", 0),
            video_id=payload.get("video_id", ""),
            video_title=payload.get("video_title", ""),
            # Points written before "source" existed were all from YouTube.
            source=payload.get("source", "youtube"),
        ),
        score=point.score,
    )


# ── CLI entrypoint ────────────────────────────────────────────────────────────

def _mmss(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def _index_transcript(t: Transcript) -> int:
    """Dev-only pipeline glue: clean → chunk → embed → upsert → catalog.

    Returns the number of chunks written (0 if the transcript produced none).
    Week 7 moves this behind the /ingest API route; it lives here for now so
    ingestion is runnable from one command.
    """
    from src.youtube_rag.ingestion import catalog, chunker, cleaner
    from src.youtube_rag.retrieval import embedder

    # Only auto captions need punctuation restored — running it on manual
    # captions or Whisper output merges away their real sentence boundaries.
    segments = cleaner.clean(t.segments, is_auto_generated=t.is_auto_generated)
    chunks = chunker.chunk(
        segments, video_id=t.video_id, video_title=t.title, source=t.source
    )
    if not chunks:
        print(f"No chunks produced for video={t.video_id} — nothing to index.")
        return 0

    vectors = embedder.embed_texts([c.text for c in chunks])
    create_collection()
    delete_video(t.video_id)   # clear stale points before re-indexing
    written = upsert_chunks(chunks, vectors)
    catalog.upsert_video(t)
    print(
        f"Indexed {written} chunks for video={t.video_id} {t.title!r} "
        f"(source={t.source}, captions={t.caption_kind}, lang={t.language or '?'}, "
        f"{len(t.segments)} segments → {len(segments)} after cleaning)."
    )
    return written


def _index_batch(batch: BatchResult) -> bool:
    """Index every extracted transcript, then report what failed and why.

    A video that fails to index (or yields no chunks) joins the extraction
    failures instead of aborting the rest. Returns True only if all succeeded.
    """
    from src.youtube_rag.ingestion.transcript import short_error

    failed = dict(batch.failed)
    indexed = 0
    for video_id, t in batch.transcripts.items():
        try:
            if _index_transcript(t):
                indexed += 1
            else:
                failed[video_id] = "no chunks produced (empty transcript?)"
        except Exception as exc:  # batch boundary: reported below
            failed[video_id] = short_error(exc)

    print(f"\nIndexed {indexed}/{indexed + len(failed)} videos.")
    if failed:
        print(f"Skipped {len(failed)}:")
        for video_id, reason in failed.items():
            print(f"  - {video_id}: {reason}")
    return not failed


def _cli_search(question: str, top_k: int = 5) -> None:
    from src.youtube_rag.retrieval import embedder

    hits = search(embedder.embed_query(question), top_k=top_k)
    if not hits:
        print("No results — is anything indexed yet? Try the 'ingest' command.")
        return

    for rank, hit in enumerate(hits, start=1):
        c = hit.chunk
        title = c.video_title or c.video_id
        print(f"\n[{rank}] score={hit.score:.4f}  [{title} @ {_mmss(c.timestamp_start)}]")
        if c.source == "youtube":
            print(f"    https://youtube.com/watch?v={c.video_id}&t={int(c.timestamp_start)}")
        else:
            print(f"    (local file, video_id={c.video_id})")
        print(f"    {c.text[:300]}{'…' if len(c.text) > 300 else ''}")


if __name__ == "__main__":
    import sys

    from src.youtube_rag.ingestion import transcript

    if sys.stdout.encoding.lower() != "utf-8":
        # Windows consoles default to a legacy codepage that can't encode
        # Vietnamese diacritics — same guard as transcript.py's CLI.
        sys.stdout.reconfigure(encoding="utf-8")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    args = sys.argv[1:]
    command = args[0] if args else "info"

    if command == "ingest" and len(args) >= 2:
        sys.exit(0 if _index_batch(transcript.extract_many(args[1:])) else 1)
    elif command == "ingest-playlist" and len(args) >= 2:
        sys.exit(0 if _index_batch(transcript.extract_playlist(args[1])) else 1)
    elif command == "ingest-file" and len(args) >= 2:
        _index_transcript(transcript.extract_file(args[1]))
    elif command == "search" and len(args) >= 2:
        _cli_search(args[1])
    elif command == "info":
        name = settings.qdrant_collection
        if not _get_client().collection_exists(name):
            print(f"Collection {name!r} does not exist yet — run 'ingest' first.")
        else:
            print(
                f"Collection {name!r}: {count()} points "
                f"(youtube={count(source='youtube')}, file={count(source='file')}), "
                f"vector size {VECTOR_SIZE}."
            )
    else:
        print(
            "Usage:\n"
            "  python -m src.youtube_rag.retrieval.vectorstore ingest <youtube_url> [...]\n"
            "  python -m src.youtube_rag.retrieval.vectorstore ingest-playlist <playlist_url>\n"
            "  python -m src.youtube_rag.retrieval.vectorstore ingest-file <video_file>\n"
            "  python -m src.youtube_rag.retrieval.vectorstore search <question>\n"
            "  python -m src.youtube_rag.retrieval.vectorstore info"
        )
        sys.exit(1)
