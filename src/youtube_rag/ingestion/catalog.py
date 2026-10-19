"""Video catalog: one SQLite row per ingested video (SRS FR-07).

Qdrant holds chunks; the catalog holds what is true of a whole video — title,
channel, duration, language — so the API can list the corpus and the agent's
list_videos tool (Week 6) has something to read without scanning Qdrant.
The summary column stays empty until FR-28 fills it.

Usage (dev):
    python -m src.youtube_rag.ingestion.catalog            # list the catalog
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.youtube_rag.config import settings
from src.youtube_rag.ingestion.transcript import Transcript, watch_url

_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id     TEXT PRIMARY KEY,
    title        TEXT NOT NULL DEFAULT '',
    channel      TEXT NOT NULL DEFAULT '',
    duration_s   REAL,
    url          TEXT NOT NULL DEFAULT '',
    language     TEXT NOT NULL DEFAULT '',
    source       TEXT NOT NULL,
    caption_kind TEXT NOT NULL,
    summary      TEXT,
    ingested_at  TEXT NOT NULL
)
"""

_COLUMNS = (
    "video_id, title, channel, duration_s, url, language, "
    "source, caption_kind, summary, ingested_at"
)


@dataclass
class VideoRecord:
    """One catalog row."""
    video_id: str
    title: str
    channel: str
    duration_s: float | None
    url: str               # YouTube watch URL; empty for local files
    language: str
    source: str            # "youtube" | "file"
    caption_kind: str      # "manual" | "auto" | "whisper"
    summary: str | None    # filled by FR-28; None until then
    ingested_at: str       # ISO 8601, UTC


def _connect(db_path: str | Path | None) -> sqlite3.Connection:
    path = Path(db_path or settings.catalog_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(_SCHEMA)
    return conn


def upsert_video(t: Transcript, db_path: str | Path | None = None) -> VideoRecord:
    """Insert or replace the row for *t*'s video and return it.

    Re-ingesting replaces every field and clears the summary: the transcript
    may have changed, so a summary of the old one could be wrong.
    """
    record = VideoRecord(
        video_id=t.video_id,
        title=t.title,
        channel=t.channel,
        duration_s=t.duration_s,
        url=watch_url(t.video_id) if t.source == "youtube" else "",
        language=t.language,
        source=t.source,
        caption_kind=t.caption_kind,
        summary=None,
        ingested_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    with closing(_connect(db_path)) as conn, conn:
        conn.execute(
            f"INSERT OR REPLACE INTO videos ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record.video_id, record.title, record.channel, record.duration_s,
                record.url, record.language, record.source, record.caption_kind,
                record.summary, record.ingested_at,
            ),
        )
    return record


def get_video(video_id: str, db_path: str | Path | None = None) -> VideoRecord | None:
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            f"SELECT {_COLUMNS} FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()
    return VideoRecord(*row) if row else None


def list_videos(db_path: str | Path | None = None) -> list[VideoRecord]:
    """Every video in the catalog, most recently ingested first."""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            f"SELECT {_COLUMNS} FROM videos ORDER BY ingested_at DESC, video_id"
        ).fetchall()
    return [VideoRecord(*row) for row in rows]


def delete_video(video_id: str, db_path: str | Path | None = None) -> None:
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))


# ── CLI entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    videos = list_videos()
    if not videos:
        print(f"Catalog {settings.catalog_path} is empty — ingest something first.")
    for v in videos:
        minutes = f"{v.duration_s / 60:.1f} min" if v.duration_s else "? min"
        print(
            f"{v.video_id}  [{v.source}/{v.caption_kind}, {v.language or '?'}, {minutes}]  "
            f"{v.title or '(no title)'}{' · ' + v.channel if v.channel else ''}"
        )
    print(f"\n— {len(videos)} videos —")
