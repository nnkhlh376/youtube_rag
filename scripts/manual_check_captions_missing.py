"""Manual check: real videos that should have NO vi/en captions, forcing
the Whisper fallback — plus one long video that should hit the 15-minute
cap and raise ValueError on purpose.

NOT a pytest test (see manual_check_captions_available.py for why). Run:

    uv run python -m scripts.manual_check_captions_missing

I (Claude) could not fill in real video links here with confidence — this
sandbox has no YouTube access to verify caption status, and guessing IDs
risks handing you broken test data. Videos with zero captions are also
genuinely uncommon now (YouTube auto-captions almost everything with
speech), so these need to be videos you've actually checked by hand:

  - VIDEOS_WITHOUT_CAPTIONS (under 15 min, no CC button at all): look at
    small/personal channels with very few views, or silent videos (no
    speech = no auto-caption, but Whisper will just return ~0 segments —
    still a valid "doesn't crash" test).
  - LONG_VIDEO_EXPECTED_TO_BREAK (over 15 min, no CC button): raw/unedited
    long recordings are your best bet — full livestream VODs, unedited
    lecture recordings, raw gameplay captures. Confirm no CC button AND
    check the duration shown on the video page is > 15:00.

One more thing worth knowing before you deploy this in Week 6: YouTube is
known to sometimes throttle/block requests coming from cloud provider IP
ranges (AWS/GCP/Azure/etc.), which can raise TranscriptsDisabled even when
the video actually has captions. If this ever happens in production, it's
not necessarily a bug in this code — worth logging the raw HTTP response
if it comes up.
"""
from __future__ import annotations

from src.youtube_rag.ingestion.transcript import extract

# Under 15 min, no vi/en captions at all — expected to succeed via Whisper.
VIDEOS_WITHOUT_CAPTIONS: list[tuple[str, str]] = [
    # TODO: paste up to 5 — open the video, confirm there's no "CC" button.
    # ("https://www.youtube.com/watch?v=...", "description"),
]

# Over 15 min, no vi/en captions — expected to raise ValueError (the cap).
LONG_VIDEO_EXPECTED_TO_BREAK: tuple[str, str] | None = None
# LONG_VIDEO_EXPECTED_TO_BREAK = ("https://www.youtube.com/watch?v=...", "description")


def main() -> None:
    for url, label in VIDEOS_WITHOUT_CAPTIONS:
        print(f"\n=== {label} ===\n{url}")
        try:
            result = extract(url)
            if result.caption_kind != "whisper":
                print(f"FAIL — expected no captions but found {result.caption_kind} captions")
                continue
            print(f"OK (via Whisper) — {len(result.segments)} segments.")
        except Exception as exc:
            print(f"FAIL — {type(exc).__name__}: {exc}")

    if LONG_VIDEO_EXPECTED_TO_BREAK is None:
        print("\nSkipping the long-video break test — fill in LONG_VIDEO_EXPECTED_TO_BREAK first.")
        return

    url, label = LONG_VIDEO_EXPECTED_TO_BREAK
    print(f"\n=== {label} (EXPECTED to raise ValueError — no captions, >15 min) ===\n{url}")
    try:
        extract(url)
        print("UNEXPECTED — did not raise. Either it has captions now, or it's under 15 min.")
    except ValueError as exc:
        print(f"OK — got the expected break: {exc}")
    except Exception as exc:
        print(f"FAIL — wrong exception type {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
