"""Tests for src.youtube_rag.ingestion.transcript.

All external calls (YouTube captions API, yt-dlp, faster-whisper) are mocked —
these tests never hit the network. The only filesystem use is pytest's
tmp_path, for the extract_file() and _probe_duration() tests.
"""
from __future__ import annotations

import wave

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

    result = transcript.extract("https://youtu.be/dQw4w9WgXcQ")

    segments = result.segments
    assert [s.text for s in segments] == ["Xin chao", "day la video demo"]
    assert segments[0].start == 0.0
    assert segments[0].end == 1.5
    assert result.caption_kind == "manual"
    assert result.is_auto_generated is False
    assert result.video_id == "dQw4w9WgXcQ"
    assert result.source == "youtube"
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

    result = transcript.extract("https://youtu.be/dQw4w9WgXcQ")

    assert len(result.segments) == 2
    # Auto captions are the only kind that needs punctuation restored.
    assert result.caption_kind == "auto"
    assert result.is_auto_generated is True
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

    result = transcript.extract("https://youtu.be/dQw4w9WgXcQ")

    assert result.segments == whisper_segments
    assert result.caption_kind == "whisper"
    assert result.is_auto_generated is False
    assert result.source == "youtube"
    mock_transcribe.assert_called_once()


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


# ── extract_file(): local video/audio ────────────────────────────────────────

def test_extract_file_transcribes_with_whisper_and_marks_source_file(mocker, tmp_path) -> None:
    video = tmp_path / "Calibrating pH meter.mp4"
    video.write_bytes(b"fake video bytes")
    mocker.patch.object(transcript, "_probe_duration", return_value=216.0)
    whisper_segments = [transcript.Segment(start=0.0, end=6.0, text="In this video, ...")]
    mock_transcribe = mocker.patch.object(
        transcript, "_transcribe", return_value=whisper_segments
    )

    result = transcript.extract_file(video)

    assert result.segments == whisper_segments
    assert result.source == "file"
    assert result.caption_kind == "whisper"
    assert result.is_auto_generated is False
    assert result.title == "Calibrating pH meter"
    assert result.video_id == transcript._file_video_id(video)
    mock_transcribe.assert_called_once()


def test_extract_file_raises_for_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        transcript.extract_file(tmp_path / "does-not-exist.mp4")


def test_extract_file_respects_whisper_cap(mocker, tmp_path) -> None:
    video = tmp_path / "long.mp4"
    video.write_bytes(b"fake video bytes")
    mocker.patch.object(transcript, "_probe_duration", return_value=20 * 60.0)
    mock_transcribe = mocker.patch.object(transcript, "_transcribe")

    with pytest.raises(ValueError, match="Whisper fallback is capped"):
        transcript.extract_file(video)

    mock_transcribe.assert_not_called()


# ── _file_video_id ───────────────────────────────────────────────────────────

def test_file_video_id_depends_only_on_content(tmp_path) -> None:
    a = tmp_path / "a.mp4"
    renamed_copy = tmp_path / "renamed.mp4"
    different = tmp_path / "b.mp4"
    a.write_bytes(b"same bytes")
    renamed_copy.write_bytes(b"same bytes")
    different.write_bytes(b"other bytes")

    assert transcript._file_video_id(a) == transcript._file_video_id(renamed_copy)
    assert transcript._file_video_id(a) != transcript._file_video_id(different)


def test_file_video_id_cannot_collide_with_youtube_ids(tmp_path) -> None:
    f = tmp_path / "x.mp4"
    f.write_bytes(b"bytes")

    video_id = transcript._file_video_id(f)

    assert video_id.startswith("file-")
    assert len(video_id) == len("file-") + 16
    assert len(video_id) != 11   # YouTube IDs are always exactly 11 chars


def test_network_error_while_fetching_captions_is_not_treated_as_no_captions(mocker) -> None:
    manual_transcript = mocker.Mock()
    manual_transcript.fetch.side_effect = ConnectionError("connection reset")

    transcript_list = mocker.Mock()
    transcript_list.find_manually_created_transcript.return_value = manual_transcript

    api_instance = mocker.Mock()
    api_instance.list.return_value = transcript_list
    mocker.patch.object(transcript, "YouTubeTranscriptApi", return_value=api_instance)
    mock_download = mocker.patch.object(transcript, "_download_audio")
    mock_transcribe = mocker.patch.object(transcript, "_transcribe")

    with pytest.raises(ConnectionError):
        transcript.extract("https://youtu.be/dQw4w9WgXcQ")

    # Must not fall back to downloading + Whisper on a transient error.
    transcript_list.find_generated_transcript.assert_not_called()
    mock_download.assert_not_called()
    mock_transcribe.assert_not_called()


# ── _probe_duration ──────────────────────────────────────────────────────────

def _write_silent_wav(path, seconds: float, rate: int = 8000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))


def test_probe_duration_reads_a_real_file(tmp_path) -> None:
    audio = tmp_path / "two_seconds.wav"
    _write_silent_wav(audio, 2.0)

    assert transcript._probe_duration(audio) == pytest.approx(2.0, abs=0.05)


def test_probe_duration_fails_closed_on_unreadable_file(tmp_path) -> None:
    garbage = tmp_path / "not_audio.mp4"
    garbage.write_bytes(b"this is not a media file")

    with pytest.raises(ValueError, match="Could not read the duration"):
        transcript._probe_duration(garbage)


def test_extract_file_refuses_to_transcribe_when_duration_unknown(mocker, tmp_path) -> None:
    # Before the fix, an unreadable duration came back as 0.0 and passed the cap.
    garbage = tmp_path / "not_audio.mp4"
    garbage.write_bytes(b"this is not a media file")
    mock_transcribe = mocker.patch.object(transcript, "_transcribe")

    with pytest.raises(ValueError):
        transcript.extract_file(garbage)

    mock_transcribe.assert_not_called()
