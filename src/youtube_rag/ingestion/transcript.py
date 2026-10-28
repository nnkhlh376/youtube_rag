"""Transcript extraction: YouTube captions → faster-whisper fallback,
plus local video/audio files via Whisper.

Usage:
    python -m src.youtube_rag.ingestion.transcript "https://youtube.com/watch?v=..."
    python -m src.youtube_rag.ingestion.transcript "C:/path/to/video.mp4"

Whisper fallback is hard-capped at settings.whisper_max_minutes (default 15).
For longer videos with no captions, the function raises ValueError with a
clear message — do not silently swallow it.
"""
from __future__ import annotations

import hashlib
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yt_dlp
from youtube_transcript_api import (
    NoTranscriptFound,
    RequestBlocked,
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


@dataclass
class Transcript:
    """Segments plus where they came from — later steps need both.

    caption_kind decides whether cleaner.py restores punctuation; source
    decides how a citation links back (YouTube deep-link vs in-app player).
    title/channel/duration_s/language feed the video catalog (catalog.py).
    """
    segments: list[Segment]
    video_id: str
    caption_kind: str          # "manual" | "auto" | "whisper"
    source: str = "youtube"    # "youtube" | "file"
    title: str = ""
    channel: str = ""
    duration_s: float | None = None
    language: str = ""         # caption language code, or what Whisper detected

    @property
    def is_auto_generated(self) -> bool:
        """Only YouTube's auto captions lack punctuation; manual and Whisper have it."""
        return self.caption_kind == "auto"


@dataclass
class BatchResult:
    """Outcome of extracting many videos: what worked, and why the rest didn't."""
    transcripts: dict[str, Transcript] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)   # video ID (or URL) → error
    skipped: list[str] = field(default_factory=list)       # already indexed, not fetched


class RateLimited(RuntimeError):
    """YouTube is refusing this IP (HTTP 429 / IpBlocked). Retrying makes it worse."""


def is_rate_limited(exc: BaseException) -> bool:
    """True when *exc* means YouTube is throttling or blocking this machine's IP."""
    return isinstance(exc, (RequestBlocked, RateLimited)) or "429" in str(exc)


# ── Public API ────────────────────────────────────────────────────────────────

def extract(
    video_url: str,
    lang_priority: list[str] | None = None,
    whisper_prompt: str | None = None,
) -> Transcript:
    """Return the transcript for *video_url*.

    Strategy:
      1. Try manually-uploaded captions (best quality).
      2. Try auto-generated captions (no punctuation — cleaner.py fixes this).
      3. Fall back to Whisper if no captions exist at all.

    Then fetch the video's title, channel and duration (no download).

    Args:
        whisper_prompt: optional domain vocabulary hint (e.g. "RAG, embedding,
            chunking") passed to Whisper if the Whisper fallback runs. Ignored
            when captions are found.

    Raises:
        ValueError: video exceeds whisper_max_minutes limit.
        RuntimeError: yt-dlp failed (private, age-restricted, deleted).
    """
    video_id = _parse_video_id(video_url)
    # Every network call below uses a URL rebuilt from the ID, never the
    # caller's string: yt-dlp accepts URLs from thousands of sites, so passing
    # user input through would let it fetch arbitrary addresses (SSRF).
    url = watch_url(video_id)
    langs = lang_priority or ["vi", "en"]

    try:
        segments, kind, language = _from_captions(video_id, langs)
        logger.info("Got %d %s caption segments for %s.", len(segments), kind, video_id)
    except (TranscriptsDisabled, NoTranscriptFound):
        logger.info("No captions for %s — running Whisper fallback.", video_id)
        segments, language = _from_whisper(url, video_id, whisper_prompt)
        kind = "whisper"

    meta = _fetch_youtube_metadata(url)
    return Transcript(
        segments=segments,
        video_id=video_id,
        caption_kind=kind,
        title=meta.get("title", ""),
        channel=meta.get("channel", ""),
        duration_s=meta.get("duration_s"),
        language=language,
    )


def extract_file(
    file_path: str | Path,
    whisper_prompt: str | None = None,
) -> Transcript:
    """Transcribe a local video/audio file with Whisper.

    The video_id is derived from the file's content, so re-ingesting the same
    file overwrites its Qdrant points instead of duplicating them. The
    filename (minus extension) becomes the title shown in citations.

    Raises:
        FileNotFoundError: *file_path* doesn't exist.
        ValueError: file is longer than whisper_max_minutes.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")

    duration_s = _assert_duration_ok(path)
    segments, language = _transcribe(path, whisper_prompt)
    video_id = _file_video_id(path)
    logger.info(
        "Transcribed %d segments from %s (video_id=%s).", len(segments), path.name, video_id
    )
    return Transcript(
        segments=segments,
        video_id=video_id,
        caption_kind="whisper",
        source="file",
        title=path.stem,
        duration_s=duration_s,
        language=language,
    )


def extract_many(
    video_urls: list[str],
    lang_priority: list[str] | None = None,
    skip: Callable[[str], bool] | None = None,
) -> BatchResult:
    """Extract every video in *video_urls*, skipping the ones that fail.

    One bad video — private, deleted, too long for Whisper, a network error —
    must not abort the whole batch (FR-01). Each failure is recorded with its
    error message so the caller can report it, rather than only logged.
    A URL that appears twice is extracted once.

    YouTube blocks an IP that fetches many captions in a row, so:
      - videos for which *skip(video_id)* is true (already indexed, FR-08) are
        never fetched;
      - fetches are spaced settings.youtube_request_delay_s apart;
      - once YouTube rate-limits us, the remaining videos are not attempted —
        every further request would only extend the block.
    """
    result = BatchResult()
    blocked: str | None = None
    fetched_any = False
    for url in video_urls:
        try:
            key = _parse_video_id(url)
        except ValueError as exc:
            result.failed[url] = short_error(exc)
            continue
        if key in result.transcripts or key in result.failed or key in result.skipped:
            continue
        if blocked:
            result.failed[key] = f"not attempted: {blocked}"
            continue
        if skip and skip(key):
            result.skipped.append(key)
            continue
        if fetched_any:
            time.sleep(settings.youtube_request_delay_s)
        fetched_any = True
        try:
            result.transcripts[key] = extract(url, lang_priority)
        except Exception as exc:  # batch boundary: recorded below, not swallowed
            result.failed[key] = short_error(exc)
            logger.warning("Skipping %s: %s", key, result.failed[key])
            if is_rate_limited(exc):
                blocked = "YouTube is rate-limiting this IP — wait a few hours or switch network"
                logger.error("Stopping the batch: %s.", blocked)
    return result


def short_error(exc: Exception, limit: int = 200) -> str:
    """One-line "Type: message" for batch reports.

    Some libraries raise multi-paragraph messages (youtube-transcript-api's
    VideoUnavailable is eight lines of boilerplate around "The video is no
    longer available"), which would bury the report.
    """
    text = f"{type(exc).__name__}: {' '.join(str(exc).split())}"
    return text if len(text) <= limit else text[: limit - 1] + "…"


def extract_playlist(
    playlist_url: str,
    lang_priority: list[str] | None = None,
    skip: Callable[[str], bool] | None = None,
) -> BatchResult:
    """Extract every video in a YouTube playlist; failures are collected, not raised.

    *skip* works as in extract_many().

    Raises:
        ValueError: *playlist_url* has no playlist ID (``list=``).
    """
    video_ids = _playlist_video_ids(_playlist_url(_parse_playlist_id(playlist_url)))
    logger.info("Playlist has %d videos.", len(video_ids))
    return extract_many([watch_url(vid) for vid in video_ids], lang_priority, skip)


# ── YouTube captions ──────────────────────────────────────────────────────────

def _from_captions(video_id: str, langs: list[str]) -> tuple[list[Segment], str, str]:
    """Return (segments, caption_kind, language) — caption_kind is "manual" or "auto"."""
    transcript_list = YouTubeTranscriptApi().list(video_id)

    # Only "this language isn't available" falls through to the next option.
    # Anything else — a network error or YouTube blocking us mid-fetch — must
    # propagate: treating it as "no captions" would silently download the
    # audio and run Whisper for minutes instead.

    # manual captions first (have punctuation)
    for lang in langs:
        try:
            t = transcript_list.find_manually_created_transcript([lang])
        except NoTranscriptFound:
            continue
        return _to_segments(t.fetch().to_raw_data()), "manual", lang

    # auto-generated captions (no punctuation — cleaner.py handles it)
    for lang in langs:
        try:
            t = transcript_list.find_generated_transcript([lang])
        except NoTranscriptFound:
            continue
        logger.info(
            "Using auto-generated captions (lang=%s) — will need punctuation fix.", lang
        )
        return _to_segments(t.fetch().to_raw_data()), "auto", lang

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


def _fetch_youtube_metadata(url: str) -> dict:
    """Return {"title", "channel", "duration_s"} for a video, without downloading it.

    Metadata only makes citations and the catalog nicer — the transcript is
    already in hand — so a yt-dlp failure here degrades to an empty dict
    (citations fall back to the video ID) with a warning, instead of failing
    the whole ingest.

    Raises:
        RateLimited: YouTube answered 429. Indexing the video without its title
            would stick, since re-runs skip indexed videos — fail it instead.
    """
    opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        if is_rate_limited(exc):
            raise RateLimited(f"metadata for {url}: {exc}") from exc
        logger.warning(
            "Could not fetch metadata for %s (%s) — citations will show the video ID.",
            url, exc,
        )
        return {}
    return {
        "title": info.get("title") or "",
        "channel": info.get("channel") or info.get("uploader") or "",
        "duration_s": info.get("duration"),
    }


# ── Whisper fallback ──────────────────────────────────────────────────────────

def _from_whisper(
    video_url: str, video_id: str, prompt: str | None = None
) -> tuple[list[Segment], str]:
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


def _assert_duration_ok(audio_path: Path) -> float:
    """Return the audio duration in seconds; raise ValueError if over the cap."""
    duration_s = _probe_duration(audio_path)
    cap_s = settings.whisper_max_minutes * 60
    if duration_s > cap_s:
        raise ValueError(
            f"Audio is {duration_s / 60:.1f} min — Whisper fallback is capped at "
            f"{settings.whisper_max_minutes} min on CPU (set WHISPER_MAX_MINUTES to raise "
            "the cap, or upload captions manually for long videos)."
        )
    return duration_s


def _probe_duration(audio_path: Path) -> float:
    """Return audio duration in seconds.

    Reads it with PyAV, which faster-whisper already uses to decode audio, so
    no ffprobe binary is needed. Fails closed: if the duration can't be read,
    raise instead of guessing — this used to return 0.0, which let a file of
    any length slip past the whisper_max_minutes cap.

    Raises:
        ValueError: the duration can't be determined.
    """
    import av  # deferred: only needed on the Whisper path

    try:
        with av.open(str(audio_path)) as container:
            duration = container.duration
    except av.FFmpegError as exc:
        raise ValueError(f"Could not read the duration of {audio_path.name}: {exc}") from exc

    if duration is None:
        raise ValueError(
            f"Could not read the duration of {audio_path.name} — refusing to run "
            "Whisper on audio of unknown length."
        )
    return duration / av.time_base


def _transcribe(audio_path: Path, prompt: str | None = None) -> tuple[list[Segment], str]:
    """Return (segments, detected language code)."""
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

    segments = [
        Segment(start=s.start, end=s.end, text=s.text.strip())
        for s in whisper_segments
        if s.text.strip()
    ]
    return segments, info.language


# ── Helpers ───────────────────────────────────────────────────────────────────

def _file_video_id(path: Path) -> str:
    """'file-' + the first 16 hex chars of the SHA-256 of the file's bytes.

    Content-based, so moving or renaming the file keeps the same ID. The
    prefix and length mean it can never collide with an 11-char YouTube ID.
    """
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return f"file-{digest.hexdigest()[:16]}"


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


def _parse_playlist_id(url: str) -> str:
    m = re.search(r"[?&]list=([A-Za-z0-9_-]+)", url)
    if not m:
        raise ValueError(f"Cannot parse a YouTube playlist ID from: {url!r}")
    return m.group(1)


def watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def _playlist_url(playlist_id: str) -> str:
    return f"https://www.youtube.com/playlist?list={playlist_id}"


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
        print("Usage: python -m src.youtube_rag.ingestion.transcript <youtube_url | video_file>")
        sys.exit(1)

    target = sys.argv[1]
    result = extract_file(target) if Path(target).is_file() else extract(target)
    for s in result.segments:
        minutes, seconds = divmod(int(s.start), 60)
        print(f"[{minutes:02d}:{seconds:02d}]  {s.text}")
    print(
        f"\n— {len(result.segments)} segments "
        f"({result.caption_kind}, lang={result.language or '?'}, video_id={result.video_id}) —"
        f"\n— {result.title or '(no title)'}"
        f"{' · ' + result.channel if result.channel else ''} —"
    )
