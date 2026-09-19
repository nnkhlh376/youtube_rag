"""Transcript cleaning: punctuation restoration and noise removal.

Week 2, Day 1-2.

Punctuation restoration strategy (addresses review risk):
  - For auto-generated captions (which have no punctuation), we attempt
    deepmultilingualpunctuation if the [punctuation] extra is installed.
  - deepmultilingualpunctuation was trained mostly on European languages.
    For Vietnamese, quality is uncertain.  We detect this at runtime:
    if fewer than 20% of sentences end with a sentence-final mark after
    restoration, we assume the model failed and fall back to
    TIMESTAMP_GAP chunking (splits at pauses > GAP_THRESHOLD_S seconds).
  - Manually-uploaded captions already have punctuation — skip restoration.

Install the optional model:
    uv pip install -e ".[punctuation]"
"""
from __future__ import annotations

import logging
import re

from src.youtube_rag.ingestion.transcript import Segment

logger = logging.getLogger(__name__)

# Gap (seconds) between segments treated as a sentence boundary in the fallback.
GAP_THRESHOLD_S: float = 1.5
# If fewer than this fraction of "sentences" end with punctuation after
# deepmultilingualpunctuation, we fall back to gap-based splitting.
PUNCTUATION_CONFIDENCE_THRESHOLD: float = 0.20

FILLER_PATTERN = re.compile(
    r"\b(uh+|um+|hmm+|like|you know|so|actually|basically|literally)\b",
    flags=re.IGNORECASE,
)
BRACKET_PATTERN = re.compile(r"\[.*?\]")    # [Music], [Applause], [Laughter]
STUTTER_PATTERN = re.compile(r"\b(\w+)( \1){2,}\b", flags=re.IGNORECASE)


def clean(segments: list[Segment], is_auto_generated: bool = True) -> list[Segment]:
    """Return cleaned segments.

    Args:
        segments: Raw segments from transcript.py.
        is_auto_generated: True if captions were auto-generated (no punctuation).
                           False for manually-uploaded captions.
    """
    cleaned = [_clean_segment(s) for s in segments]
    cleaned = [s for s in cleaned if s.text]   # drop empty segments

    if is_auto_generated:
        cleaned = _restore_punctuation(cleaned)

    return cleaned


def _clean_segment(seg: Segment) -> Segment:
    text = seg.text
    text = BRACKET_PATTERN.sub("", text)     # remove [Music] etc.
    text = STUTTER_PATTERN.sub(r"\1", text)  # collapse repeated words
    text = FILLER_PATTERN.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return Segment(start=seg.start, end=seg.end, text=text)


def _restore_punctuation(segments: list[Segment]) -> list[Segment]:
    """Attempt deep punctuation model; fall back to gap-based splitting."""
    try:
        return _deep_punctuation(segments)
    except ImportError:
        logger.info(
            "deepmultilingualpunctuation not installed "
            "(run: uv pip install -e '[punctuation]'). "
            "Using timestamp-gap fallback."
        )
        return _gap_based_sentences(segments)


def _deep_punctuation(segments: list[Segment]) -> list[Segment]:
    """TODO (Week 2, Day 1): implement deepmultilingualpunctuation restoration.

    Steps:
    1. Concatenate all segment texts into one string.
    2. Run the model to restore punctuation.
    3. Re-align the punctuated text back to the original segments using
       character offsets (so timestamps are preserved).
    4. Call _confidence_check(); if it fails, fall back to _gap_based_sentences().
    """
    from deepmultilingualpunctuation import PunctuationModel  # noqa: F401
    raise NotImplementedError("Implement in Week 2 Day 1")


def _confidence_check(segments: list[Segment]) -> bool:
    """Return True if punctuation restoration looks plausible."""
    total = len(segments)
    if total == 0:
        return False
    ending_with_punct = sum(
        1 for s in segments
        if s.text and s.text[-1] in ".!?…"
    )
    ratio = ending_with_punct / total
    if ratio < PUNCTUATION_CONFIDENCE_THRESHOLD:
        logger.warning(
            "Only %.0f%% of segments end with sentence-final punctuation after "
            "restoration (threshold=%.0f%%). Falling back to timestamp-gap splitting.",
            ratio * 100,
            PUNCTUATION_CONFIDENCE_THRESHOLD * 100,
        )
        return False
    return True


def _gap_based_sentences(segments: list[Segment]) -> list[Segment]:
    """Merge consecutive segments into sentences using pause duration.

    A pause >= GAP_THRESHOLD_S seconds is treated as a sentence boundary.
    The merged segment inherits the start of its first child and the end
    of its last child.  This is the safe fallback when punctuation
    restoration fails — chunker.py can work with these merged segments.
    """
    if not segments:
        return []

    merged: list[Segment] = []
    current_texts: list[str] = [segments[0].text]
    current_start = segments[0].start
    current_end = segments[0].end

    for prev, curr in zip(segments, segments[1:], strict=False):
        gap = curr.start - prev.end
        if gap >= GAP_THRESHOLD_S:
            # flush current sentence
            merged.append(Segment(
                start=current_start,
                end=current_end,
                text=" ".join(current_texts).strip(),
            ))
            current_texts = [curr.text]
            current_start = curr.start
        else:
            current_texts.append(curr.text)
        current_end = curr.end

    merged.append(Segment(
        start=current_start,
        end=current_end,
        text=" ".join(current_texts).strip(),
    ))

    logger.info("Gap-based splitting: %d raw segments → %d sentences.", len(segments), len(merged))
    return [s for s in merged if s.text]
