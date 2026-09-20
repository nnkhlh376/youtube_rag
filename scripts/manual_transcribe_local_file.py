"""Manually test Whisper transcription on a local audio/video file.

Calls faster-whisper directly via _transcribe(), bypassing the entire
YouTube-specific pipeline (extract(), caption lookup, and the 15-minute
duration cap — that check lives in _from_whisper(), which this script
skips entirely). Useful for verifying Whisper itself works without needing
a real YouTube video that lacks captions (increasingly rare) and without
any internet access — accepts any local file ffmpeg can decode, including
video files with an audio track (e.g. .mp4).

Usage:
    uv run python -m scripts.manual_transcribe_local_file "C:/path/to/baigiang.mp4"

Note: no length cap here — a long file just takes a long time. The first
run also downloads the Whisper model (~1 min extra, one-time).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from src.youtube_rag.ingestion.transcript import _transcribe


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: uv run python -m scripts.manual_transcribe_local_file "path/to/file"')
        return

    audio_path = Path(sys.argv[1])
    if not audio_path.exists():
        print(f"File not found: {audio_path}")
        return

    print(f"Transcribing {audio_path} ... (no length cap here — may take a while)")
    start = time.monotonic()
    segments = _transcribe(audio_path)
    elapsed = time.monotonic() - start

    for s in segments:
        minutes, seconds = divmod(int(s.start), 60)
        print(f"[{minutes:02d}:{seconds:02d}]  {s.text}")

    print(f"\n— {len(segments)} segments, {elapsed:.1f}s to transcribe —")


if __name__ == "__main__":
    main()
