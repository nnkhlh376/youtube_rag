"""Transcript extraction: YouTube captions → faster-whisper fallback.

Usage:
    python -m src.ingestion.transcript "https://youtube.com/watch?v=..."

Whisper fallback is hard-capped at settings.whisper_max_minutes (default 15).
For longer videos with no captions, the function raises ValueError with a
clear message — do not silently swallow it.
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yt_dlp
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)

from src.youtube_rag.config import settings

logger = logging.getLogger(__name__)


@dataclass
class Segment:
    """One timestamped transcript segment."""
    start: float   # seconds from video start
    end: float     # seconds
    text: str


# ── Public API ────────────────────────────────────────────────────────────────

def extract(
    video_url: str,
    lang_priority: list[str] | None = None,
    whisper_prompt: str | None = None,
    force_whisper: bool = False,
) -> list[Segment]:
    """Return timestamped segments for *video_url*.

    Strategy:
      1. Try manually-uploaded captions (best quality).
      2. Try auto-generated captions (no punctuation — cleaner.py fixes this).
      3. Fall back to Whisper if no captions exist at all.

    Args:
        whisper_prompt: optional domain vocabulary hint (e.g. "RAG, embedding,
            chunking") passed to Whisper if the Whisper fallback runs. Ignored
            when captions are found.
        force_whisper: skip the caption lookup entirely and go straight to
            Whisper, even if captions exist. Testing/debugging only — almost
            every YouTube video has auto-generated captions now, which makes
            it hard to find a real video that naturally exercises this path.

    Raises:
        ValueError: video exceeds whisper_max_minutes limit.
        RuntimeError: yt-dlp failed (private, age-restricted, deleted).
    """
    video_id = _parse_video_id(video_url)
    langs = lang_priority or ["vi", "en"]

    if not force_whisper:
        try:
            segments = _from_captions(video_id, langs)
            logger.info("Got %d caption segments for %s.", len(segments), video_id)
            return segments
        except (TranscriptsDisabled, NoTranscriptFound):
            logger.info("No captions for %s — running Whisper fallback.", video_id)

    return _from_whisper(video_url, video_id, whisper_prompt)


def extract_playlist(
    playlist_url: str,
    lang_priority: list[str] | None = None,
) -> dict[str, list[Segment]]:
    """Return {video_id: segments} for every video in *playlist_url*."""
    video_ids = _playlist_video_ids(playlist_url)
    logger.info("Playlist has %d videos.", len(video_ids))
    results: dict[str, list[Segment]] = {}
    for vid in video_ids:
        url = f"https://www.youtube.com/watch?v={vid}"
        try:
            results[vid] = extract(url, lang_priority)
        except Exception as exc:
            logger.warning("Skipping %s: %s", vid, exc)
    return results


# ── YouTube captions ──────────────────────────────────────────────────────────

def _from_captions(video_id: str, langs: list[str]) -> list[Segment]:
    transcript_list = YouTubeTranscriptApi().list(video_id)

    # manual captions first (have punctuation)
    for lang in langs:
        try:
            t = transcript_list.find_manually_created_transcript([lang])
            return _to_segments(t.fetch().to_raw_data())
        except Exception:
            pass

    # auto-generated captions (no punctuation — cleaner.py handles it)
    for lang in langs:
        try:
            t = transcript_list.find_generated_transcript([lang])
            logger.info(
                "Using auto-generated captions (lang=%s) — will need punctuation fix.", lang
            )
            return _to_segments(t.fetch().to_raw_data())
        except Exception:
            pass

    raise NoTranscriptFound(video_id, langs, {})


def _to_segments(raw: list[dict]) -> list[Segment]:
    return [
        Segment(
            start=entry["start"],
            end=entry["start"] + entry.get("duration", 0),
            text=entry["text"].strip(),
        )
        for entry in raw
        if entry.get("text", "").strip()
    ]


# ── Whisper fallback ──────────────────────────────────────────────────────────

def _from_whisper(
    video_url: str, video_id: str, prompt: str | None = None
) -> list[Segment]:
    audio_path = Path(f"/tmp/yt_rag_{video_id}.mp3")
    try:
        _download_audio(video_url, audio_path)
        _assert_duration_ok(audio_path)
        return _transcribe(audio_path, prompt)
    finally:
        if audio_path.exists():
            audio_path.unlink()
            logger.debug("Deleted temp audio %s.", audio_path)


def _download_audio(video_url: str, output_path: Path) -> None:
    ydl_opts = {
        "format": "worstaudio/worst",      # smallest file = faster download
        "outtmpl": str(output_path.with_suffix("")),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "mp3"}],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        # yt-dlp raises DownloadError for private/age-restricted — let it propagate
        ydl.download([video_url])


def _assert_duration_ok(audio_path: Path) -> None:
    """Raise ValueError if audio is longer than the configured cap."""
    duration_s = _probe_duration(audio_path)
    cap_s = settings.whisper_max_minutes * 60
    if duration_s > cap_s:
        raise ValueError(
            f"Audio is {duration_s / 60:.1f} min — Whisper fallback is capped at "
            f"{settings.whisper_max_minutes} min on CPU (set WHISPER_MAX_MINUTES to raise "
            "the cap, or upload captions manually for long videos)."
        )


def _probe_duration(audio_path: Path) -> float:
    """Return audio duration in seconds using ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return float(json.loads(result.stdout)["format"]["duration"])
    except (FileNotFoundError, KeyError, subprocess.CalledProcessError) as exc:
        # ffprobe not installed or failed — skip the check with a warning
        logger.warning("Could not probe audio duration (%s); skipping duration check.", exc)
        return 0.0


def _transcribe(audio_path: Path, prompt: str | None = None) -> list[Segment]:
    from faster_whisper import WhisperModel  # deferred: ~2 s import

    logger.info("Loading Whisper model=%s …", settings.whisper_model_size)
    model = WhisperModel(
        settings.whisper_model_size,
        device="cpu",
        compute_type="int8",
    )
    whisper_segments, info = model.transcribe(
        str(audio_path),
        language=None,
        vad_filter=True,
        initial_prompt=prompt,
    )
    logger.info(
        "Detected language: %s (%.0f%% confidence).",
        info.language,
        info.language_probability * 100,
    )

    return [
        Segment(start=s.start, end=s.end, text=s.text.strip())
        for s in whisper_segments
        if s.text.strip()
    ]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_video_id(url: str) -> str:
    patterns = [
        r"(?:v=)([A-Za-z0-9_-]{11})",
        r"(?:youtu\.be/)([A-Za-z0-9_-]{11})",
        r"(?:embed/)([A-Za-z0-9_-]{11})",
        r"(?:shorts/)([A-Za-z0-9_-]{11})",
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    raise ValueError(f"Cannot parse a YouTube video ID from: {url!r}")


def _playlist_video_ids(playlist_url: str) -> list[str]:
    ydl_opts = {"quiet": True, "extract_flat": True, "skip_download": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(playlist_url, download=False)
    entries = info.get("entries") or []
    return [e["id"] for e in entries if e.get("id")]


# ── CLI entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if sys.stdout.encoding.lower() != "utf-8":
        # Windows consoles default to a legacy codepage (cp1252/cp850) that
        # can't encode Vietnamese diacritics or symbols like "♪" — force UTF-8.
        sys.stdout.reconfigure(encoding="utf-8")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    if len(sys.argv) < 2:
        print("Usage: python -m src.ingestion.transcript <youtube_url>")
        sys.exit(1)

    segs = extract(sys.argv[1])
    for s in segs:
        minutes, seconds = divmod(int(s.start), 60)
        print(f"[{minutes:02d}:{seconds:02d}]  {s.text}")
    print(f"\n— {len(segs)} segments total —")
