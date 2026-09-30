"""Manual check: real videos that SHOULD have captions (manual or auto).

This is NOT a pytest test — it hits the real YouTube network, which
tests/test_transcript.py deliberately never does (mocked, network-free).
Run it by hand, on your own machine, after `git pull` + `uv sync`:

    uv run python -m scripts.manual_check_captions_available

Expected: every video below prints "OK" with a segment count and doesn't
fall back to Whisper (check the log line — it should NOT say "running
Whisper fallback").

NOTE ON THE LIST BELOW: I (Claude) can't browse YouTube from this sandbox
(network to youtube.com is blocked here), so I can only vouch for the first
entry with real confidence — it's one of the most universally-referenced
videos on the internet. The other 4 slots are left for you to fill with
videos you've actually opened and confirmed have a "CC" button under the
player. Takes 10 seconds per video, and guarantees the test data is real
instead of me guessing IDs that might not exist or might not match what
you need.
"""
from __future__ import annotations

from src.youtube_rag.ingestion.transcript import extract

VIDEOS_WITH_CAPTIONS = [
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "Rick Astley - Never Gonna Give You Up"),
    # TODO: paste 4 more — pick videos where you can see the "CC" button
    # under the video player. Good sources: TED talks, official music
    # videos with lyrics, big tech-channel tutorials (they almost always
    # have manual or good auto captions).
    # ("https://www.youtube.com/watch?v=...", "description"),
    # ("https://www.youtube.com/watch?v=...", "description"),
    # ("https://www.youtube.com/watch?v=...", "description"),
    # ("https://www.youtube.com/watch?v=...", "description"),
]


def main() -> None:
    for url, label in VIDEOS_WITH_CAPTIONS:
        print(f"\n=== {label} ===\n{url}")
        try:
            result = extract(url)
            segments = result.segments
            if result.caption_kind == "whisper":
                print(f"FAIL — expected captions but fell back to Whisper "
                      f"({len(segments)} segments)")
                continue
            first = "(no segments)"
            if segments:
                first = f"[{segments[0].start:.0f}s] {segments[0].text[:60]}"
            print(f"OK — {len(segments)} {result.caption_kind} caption segments. First: {first}")
        except Exception as exc:
            print(f"FAIL — {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
