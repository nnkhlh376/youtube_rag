"""Tests for src.youtube_rag.ingestion.catalog.

Every test writes to its own SQLite file under pytest's tmp_path.
"""
from __future__ import annotations

from src.youtube_rag.ingestion import catalog
from src.youtube_rag.ingestion.transcript import Transcript


def _youtube(video_id: str = "dQw4w9WgXcQ", **overrides) -> Transcript:
    fields = dict(
        segments=[], video_id=video_id, caption_kind="manual",
        title="Bài 3: Attention", channel="ML Course", duration_s=1834.0, language="vi",
    )
    fields.update(overrides)
    return Transcript(**fields)


def test_upsert_then_get_round_trips_every_field(tmp_path) -> None:
    db = tmp_path / "catalog.sqlite"

    written = catalog.upsert_video(_youtube(), db)
    stored = catalog.get_video("dQw4w9WgXcQ", db)

    assert stored == written
    assert stored.title == "Bài 3: Attention"
    assert stored.channel == "ML Course"
    assert stored.duration_s == 1834.0
    assert stored.language == "vi"
    assert stored.source == "youtube"
    assert stored.caption_kind == "manual"
    assert stored.summary is None
    assert stored.url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_local_files_get_no_url(tmp_path) -> None:
    db = tmp_path / "catalog.sqlite"
    t = Transcript(
        segments=[], video_id="file-0123456789abcdef", caption_kind="whisper",
        source="file", title="lecture-recording", duration_s=141.0, language="vi",
    )

    record = catalog.upsert_video(t, db)

    assert record.url == ""
    assert record.source == "file"


def test_reingesting_replaces_the_row_instead_of_duplicating_it(tmp_path) -> None:
    db = tmp_path / "catalog.sqlite"
    catalog.upsert_video(_youtube(title="Old title"), db)

    catalog.upsert_video(_youtube(title="New title"), db)

    videos = catalog.list_videos(db)
    assert len(videos) == 1
    assert videos[0].title == "New title"


def test_get_returns_none_for_an_unknown_video(tmp_path) -> None:
    assert catalog.get_video("nope", tmp_path / "catalog.sqlite") is None


def test_list_and_delete(tmp_path) -> None:
    db = tmp_path / "catalog.sqlite"
    catalog.upsert_video(_youtube("aaaaaaaaaaa"), db)
    catalog.upsert_video(_youtube("bbbbbbbbbbb"), db)

    catalog.delete_video("aaaaaaaaaaa", db)

    assert [v.video_id for v in catalog.list_videos(db)] == ["bbbbbbbbbbb"]


def test_creates_the_parent_directory(tmp_path) -> None:
    db = tmp_path / "nested" / "dir" / "catalog.sqlite"

    catalog.upsert_video(_youtube(), db)

    assert db.is_file()
