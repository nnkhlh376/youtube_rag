"""Qdrant wrapper: create / upsert / search / delete.

Each point holds two named vectors: "dense" (bge-m3, matches meaning) and
"sparse" (BM25-style keyword weights, see sparse.py). hybrid.py searches both
and fuses the rankings.

Point IDs are derived from (video_id, chunk_index) via uuid5, so re-ingesting
the same video overwrites its points instead of duplicating them. The payload
carries timestamp_start/end all the way through, which is what lets answer.py
build a citation link for each chunk in Week 4.

YouTube videos and local files share one collection; the "source" payload
field ("youtube" | "file") tells them apart for filtering and citation links.

Usage (dev CLI):
    python -m src.youtube_rag.retrieval.vectorstore ingest <youtube_url> [...] [--force]
    python -m src.youtube_rag.retrieval.vectorstore ingest-playlist <playlist_url> [--force]
    (ingest skips videos already indexed unless --force; see transcript.extract_many)
    python -m src.youtube_rag.retrieval.vectorstore ingest-file "C:/path/to/video.mp4"
    python -m src.youtube_rag.retrieval.vectorstore search "question" [--mode dense|sparse|hybrid]
    python -m src.youtube_rag.retrieval.vectorstore info
    python -m src.youtube_rag.retrieval.vectorstore reset   # drop + recreate the collection
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from qdrant_client import QdrantClient, models

from src.youtube_rag.config import settings
from src.youtube_rag.ingestion.chunker import Chunk
from src.youtube_rag.retrieval import sparse

if TYPE_CHECKING:
    from src.youtube_rag.ingestion.transcript import BatchResult, Transcript

logger = logging.getLogger(__name__)

# bge-m3 emits 1024-dim vectors. Switching embedding_model means the stored
# vectors are no longer comparable — recreate the collection when you do.
VECTOR_SIZE: int = 1024

# Names of the two vectors stored on every point.
DENSE_VECTOR: str = "dense"
SPARSE_VECTOR: str = "sparse"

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
            model or the vector layout changes.

    Raises:
        RuntimeError: an existing collection predates the dense + sparse layout.
            Writing to it would fail point by point, so stop early instead.
    """
    client = _get_client()
    name = settings.qdrant_collection

    exists = client.collection_exists(name)
    if exists and recreate:
        logger.warning("Dropping existing collection %r.", name)
        client.delete_collection(name)
        exists = False

    if exists:
        sparse_config = client.get_collection(name).config.params.sparse_vectors or {}
        if SPARSE_VECTOR not in sparse_config:
            raise RuntimeError(
                f"Collection {name!r} has no {SPARSE_VECTOR!r} vector (created before "
                "hybrid retrieval). Run the 'reset' command, then ingest again."
            )
    else:
        client.create_collection(
            collection_name=name,
            vectors_config={
                DENSE_VECTOR: models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            },
            # Qdrant computes IDF over the collection; sparse.py supplies term
            # frequencies only.
            sparse_vectors_config={
                SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF),
            },
        )
        logger.info("Created collection %r (dense %d-dim cosine + sparse).", name, VECTOR_SIZE)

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
    """Store *chunks* with their dense *vectors*. Returns the number of points written.

    The sparse (keyword) vector is computed here from each chunk's text.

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
            vector={
                DENSE_VECTOR: vector,
                SPARSE_VECTOR: sparse.document_vector(c.text),
            },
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

def search_dense(
    query_vector: list[float],
    top_k: int | None = None,
    video_ids: list[str] | None = None,
    source: str | None = None,
) -> list[SearchHit]:
    """Chunks closest in meaning to *query_vector* (bge-m3), best first.

    Args:
        top_k: defaults to settings.dense_top_k — the candidate pool for
            hybrid fusion, not the final count shown to a user.
        video_ids: restrict the search to these videos.
        source: restrict to "youtube" or "file" chunks.
    """
    return _query(
        query_vector,
        using=DENSE_VECTOR,
        limit=top_k if top_k is not None else settings.dense_top_k,
        query_filter=_build_filter(video_ids=video_ids, source=source),
    )


def search_sparse(
    question: str,
    top_k: int | None = None,
    video_ids: list[str] | None = None,
    source: str | None = None,
) -> list[SearchHit]:
    """Chunks sharing the most (and rarest) words with *question*, best first.

    Same arguments as search_dense(); top_k defaults to settings.sparse_top_k.
    """
    vector = sparse.query_vector(question)
    if not vector.indices:
        return []  # nothing to match on, e.g. a question of only punctuation
    return _query(
        vector,
        using=SPARSE_VECTOR,
        limit=top_k if top_k is not None else settings.sparse_top_k,
        query_filter=_build_filter(video_ids=video_ids, source=source),
    )


def _query(query, using: str, limit: int, query_filter: models.Filter | None) -> list[SearchHit]:
    response = _get_client().query_points(
        collection_name=settings.qdrant_collection,
        query=query,
        using=using,
        limit=limit,
        query_filter=query_filter,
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
    video_ids: list[str] | None = None,
) -> models.Filter | None:
    """AND together whichever conditions are given; None when there are none.

    *video_ids* matches any of the listed videos.
    """
    conditions = [
        models.FieldCondition(key=key, match=models.MatchValue(value=value))
        for key, value in (("video_id", video_id), ("source", source))
        if value
    ]
    if video_ids:
        conditions.append(
            models.FieldCondition(key="video_id", match=models.MatchAny(any=list(video_ids)))
        )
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


def is_indexed(video_id: str) -> bool:
    """True if *video_id* already has points — batch ingest skips it (FR-08)."""
    return count(video_id=video_id) > 0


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
    if batch.skipped:
        print(f"Already indexed, not fetched: {len(batch.skipped)} (use --force to redo).")
    if failed:
        print(f"Skipped {len(failed)}:")
        for video_id, reason in failed.items():
            print(f"  - {video_id}: {reason}")
    return not failed


def _cli_search(question: str, mode: str | None = None, top_k: int = 5) -> None:
    from src.youtube_rag.retrieval import hybrid

    hits = hybrid.hybrid_search(question, top_k=top_k, mode=mode)
    if not hits:
        print("No results — is anything indexed yet? Try the 'ingest' command.")
        return

    print(f"mode={mode or settings.retrieval_mode}")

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

    force = "--force" in args
    args = [a for a in args if a != "--force"]

    if command in ("ingest", "ingest-playlist") and len(args) >= 2:
        # Fail on a stale collection layout before spending any YouTube requests.
        create_collection()
        skip = None if force else is_indexed
        if command == "ingest":
            batch = transcript.extract_many(args[1:], skip=skip)
        else:
            batch = transcript.extract_playlist(args[1], skip=skip)
        sys.exit(0 if _index_batch(batch) else 1)
    elif command == "ingest-file" and len(args) >= 2:
        _index_transcript(transcript.extract_file(args[1]))
    elif command == "search" and len(args) >= 2:
        mode = args[args.index("--mode") + 1] if "--mode" in args[:-1] else None
        _cli_search(args[1], mode=mode)
    elif command == "reset":
        create_collection(recreate=True)
        print(f"Collection {settings.qdrant_collection!r} recreated (empty). Ingest again.")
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
            "  python -m src.youtube_rag.retrieval.vectorstore ingest <youtube_url> [...] "
            "[--force]\n"
            "  python -m src.youtube_rag.retrieval.vectorstore ingest-playlist <playlist_url> "
            "[--force]\n"
            "  python -m src.youtube_rag.retrieval.vectorstore ingest-file <video_file>\n"
            "  python -m src.youtube_rag.retrieval.vectorstore search <question> "
            "[--mode dense|sparse|hybrid]\n"
            "  python -m src.youtube_rag.retrieval.vectorstore info\n"
            "  python -m src.youtube_rag.retrieval.vectorstore reset"
        )
        sys.exit(1)
