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
# The fallback also closes a sentence once it would span longer than this,
# even without a pause. YouTube auto captions overlap — each line is shown
# until after the next one starts, so curr.start - prev.end is almost always
# negative and GAP_THRESHOLD_S never fires on them. Without this cap a whole
# auto-captioned video merges into one "sentence" that chunker.py then
# refuses to split; with it, auto captions are effectively cut every 30s.
MAX_SENTENCE_S: float = 30.0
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
    """Restore punctuation, re-aligned back onto the original timestamps.

    The model only adds punctuation to existing words — it never splits,
    merges, or drops one — so the punctuated text should have exactly as
    many words as went in. We use that to map each punctuated word back to
    the segment it came from by position, rather than by character offset
    (which breaks the moment punctuation makes the text longer than the
    original).
    """
    from deepmultilingualpunctuation import PunctuationModel

    word_owner: list[int] = []
    all_words: list[str] = []
    for i, seg in enumerate(segments):
        words = seg.text.split()
        all_words.extend(words)
        word_owner.extend([i] * len(words))

    if not all_words:
        return segments

    model = PunctuationModel()
    punctuated_words = model.restore_punctuation(" ".join(all_words)).split()

    if len(punctuated_words) != len(all_words):
        logger.warning(
            "Punctuation model changed word count (%d -> %d) — cannot "
            "realign to timestamps. Falling back to gap-based splitting.",
            len(all_words), len(punctuated_words),
        )
        return _gap_based_sentences(segments)

    rebuilt_texts: list[list[str]] = [[] for _ in segments]
    for owner, word in zip(word_owner, punctuated_words, strict=True):
        rebuilt_texts[owner].append(word)

    restored = [
        Segment(start=seg.start, end=seg.end, text=" ".join(words))
        for seg, words in zip(segments, rebuilt_texts, strict=True)
    ]

    if not _confidence_check(restored):
        return _gap_based_sentences(segments)

    return restored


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

    A pause >= GAP_THRESHOLD_S seconds is treated as a sentence boundary, and
    so is reaching MAX_SENTENCE_S — a sentence never grows past that span
    (unless a single segment is already longer on its own).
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
        too_long = curr.end - current_start > MAX_SENTENCE_S
        if gap >= GAP_THRESHOLD_S or too_long:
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
