"""Quickly classify a batch of videos by vi/en caption availability + length.

Meant to fill in the two `manual_check_captions_*.py` scripts faster than
opening each video by hand to look for the "CC" button. Hits the real
YouTube network — run it on your own machine, not in this sandbox.

Usage:
    uv run python -m scripts.check_video_captions <url_or_id> [<url_or_id> ...]

Or edit VIDEO_URLS below and run with no arguments.
"""
from __future__ import annotations

import sys

import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi

from src.youtube_rag.ingestion.transcript import _parse_video_id

VIDEO_URLS: list[str] = [
    # Paste candidate video URLs (or bare video IDs) here, one per line.
]


def _to_video_id(video_or_url: str) -> str:
    try:
        return _parse_video_id(video_or_url)
    except ValueError:
        return video_or_url  # assume it's already a bare video ID


def _duration_minutes(video_id: str) -> float | None:
    """Best-effort video length without downloading anything."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
            info = ydl.extract_info(url, download=False)
        duration = info.get("duration")
        return duration / 60 if duration else None
    except Exception:
        return None


def check_one(video_or_url: str) -> None:
    video_id = _to_video_id(video_or_url)
    duration_min = _duration_minutes(video_id)
    duration_str = f"{duration_min:.1f} min" if duration_min is not None else "unknown length"

    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=["vi", "en"])
        kind = "auto-generated" if fetched.is_generated else "manual"
        print(
            f"[CÓ transcript vi/en]     {video_id}  ({duration_str})  "
            f"lang={fetched.language_code} ({kind})"
        )
    except Exception as exc:
        print(f"[KHÔNG có transcript vi/en]  {video_id}  ({duration_str})  — {type(exc).__name__}")


def main() -> None:
    targets = sys.argv[1:] or VIDEO_URLS
    if not targets:
        print("Usage: uv run python -m scripts.check_video_captions <url1> <url2> ...")
        print("(or paste URLs into VIDEO_URLS at the top of this file)")
        return

    for target in targets:
        check_one(target)


if __name__ == "__main__":
    main()
