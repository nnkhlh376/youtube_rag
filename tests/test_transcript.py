"""Tests for src.youtube_rag.ingestion.transcript.

All external calls (YouTube captions API, yt-dlp, ffprobe, faster-whisper) are
mocked — these tests never hit the network or touch the filesystem.
"""
from __future__ import annotations

import pytest
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled

from src.youtube_rag.ingestion import transcript

# ── _parse_video_id ──────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "url,expected_id",
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s", "dQw4w9WgXcQ"),
    ],
)
def test_parse_video_id_accepts_known_url_formats(url: str, expected_id: str) -> None:
    assert transcript._parse_video_id(url) == expected_id


def test_parse_video_id_rejects_non_youtube_url() -> None:
    with pytest.raises(ValueError, match="Cannot parse a YouTube video ID"):
        transcript._parse_video_id("https://example.com/not-a-video")


# ── extract(): caption path ──────────────────────────────────────────────────

def _fake_raw_transcript() -> list[dict]:
    return [
        {"text": "Xin chao", "start": 0.0, "duration": 1.5},
        {"text": "day la video demo", "start": 1.5, "duration": 2.0},
    ]


def test_extract_prefers_manually_created_captions(mocker) -> None:
    fetched = mocker.Mock()
    fetched.to_raw_data.return_value = _fake_raw_transcript()

    manual_transcript = mocker.Mock()
    manual_transcript.fetch.return_value = fetched

    transcript_list = mocker.Mock()
    transcript_list.find_manually_created_transcript.return_value = manual_transcript

    api_instance = mocker.Mock()
    api_instance.list.return_value = transcript_list
    mocker.patch.object(transcript, "YouTubeTranscriptApi", return_value=api_instance)

    segments = transcript.extract("https://youtu.be/dQw4w9WgXcQ")

    assert [s.text for s in segments] == ["Xin chao", "day la video demo"]
    assert segments[0].start == 0.0
    assert segments[0].end == 1.5
    transcript_list.find_generated_transcript.assert_not_called()


def test_extract_falls_back_to_generated_captions_when_no_manual(mocker) -> None:
    fetched = mocker.Mock()
    fetched.to_raw_data.return_value = _fake_raw_transcript()

    generated_transcript = mocker.Mock()
    generated_transcript.fetch.return_value = fetched

    transcript_list = mocker.Mock()
    transcript_list.find_manually_created_transcript.side_effect = NoTranscriptFound(
        "vid", ["vi"], {}
    )
    transcript_list.find_generated_transcript.return_value = generated_transcript

    api_instance = mocker.Mock()
    api_instance.list.return_value = transcript_list
    mocker.patch.object(transcript, "YouTubeTranscriptApi", return_value=api_instance)

    segments = transcript.extract("https://youtu.be/dQw4w9WgXcQ")

    assert len(segments) == 2
    transcript_list.find_generated_transcript.assert_called()


# ── extract(): Whisper fallback ──────────────────────────────────────────────

def test_extract_falls_back_to_whisper_when_no_captions_exist(mocker) -> None:
    api_instance = mocker.Mock()
    api_instance.list.side_effect = TranscriptsDisabled("dQw4w9WgXcQ")
    mocker.patch.object(transcript, "YouTubeTranscriptApi", return_value=api_instance)

    mocker.patch.object(transcript, "_download_audio")
    mocker.patch.object(transcript, "_probe_duration", return_value=120.0)  # 2 min, under cap
    whisper_segments = [transcript.Segment(start=0.0, end=1.0, text="hello")]
    mock_transcribe = mocker.patch.object(
        transcript, "_transcribe", return_value=whisper_segments
    )

    segments = transcript.extract("https://youtu.be/dQw4w9WgXcQ")

    assert segments == whisper_segments
    mock_transcribe.assert_called_once()


def test_force_whisper_skips_caption_lookup_even_when_captions_exist(mocker) -> None:
    manual_transcript = mocker.Mock()
    transcript_list = mocker.Mock()
    transcript_list.find_manually_created_transcript.return_value = manual_transcript

    api_instance = mocker.Mock()
    api_instance.list.return_value = transcript_list
    mocker.patch.object(transcript, "YouTubeTranscriptApi", return_value=api_instance)

    mocker.patch.object(transcript, "_download_audio")
    mocker.patch.object(transcript, "_probe_duration", return_value=120.0)
    whisper_segments = [transcript.Segment(start=0.0, end=1.0, text="forced")]
    mock_transcribe = mocker.patch.object(
        transcript, "_transcribe", return_value=whisper_segments
    )

    segments = transcript.extract("https://youtu.be/dQw4w9WgXcQ", force_whisper=True)

    assert segments == whisper_segments
    mock_transcribe.assert_called_once()
    api_instance.list.assert_not_called()


def test_whisper_fallback_raises_when_audio_exceeds_cap(mocker) -> None:
    api_instance = mocker.Mock()
    api_instance.list.side_effect = NoTranscriptFound("dQw4w9WgXcQ", ["vi", "en"], {})
    mocker.patch.object(transcript, "YouTubeTranscriptApi", return_value=api_instance)

    mocker.patch.object(transcript, "_download_audio")
    # 20 minutes — over the default 15-minute whisper_max_minutes cap
    mocker.patch.object(transcript, "_probe_duration", return_value=20 * 60.0)
    mock_transcribe = mocker.patch.object(transcript, "_transcribe")

    with pytest.raises(ValueError, match="Whisper fallback is capped"):
        transcript.extract("https://youtu.be/dQw4w9WgXcQ")

    mock_transcribe.assert_not_called()
