"""Citation guardrail (FR-14, NFR-01): only claims backed by a real excerpt survive.

The model sees excerpts 1..n. If it cites an ID outside that set, the citation
is dropped; a part left with no valid citation is dropped too, because an
unsupported claim must not reach the user. The model is not asked to fix its
answer — that would cost another call (CLAUDE.md decision 9).

What was dropped is reported, so traces and the eval can count how often the
model cites excerpts that don't exist.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.youtube_rag.generation.base import AnswerPart, Excerpt, Generation


@dataclass
class ValidatedAnswer:
    parts: list[AnswerPart]
    insufficient_context: bool
    dropped_citations: list[int] = field(default_factory=list)   # unknown IDs, as cited
    dropped_parts: int = 0                                         # parts left uncited


def validate(generation: Generation, excerpts: list[Excerpt]) -> ValidatedAnswer:
    """Keep only citations to *excerpts*, and only parts that still have one.

    Citations are de-duplicated within a part, keeping their order. When every
    part is dropped, the answer becomes insufficient_context.
    """
    known = {e.id for e in excerpts}
    parts: list[AnswerPart] = []
    dropped_citations: list[int] = []
    dropped_parts = 0

    for part in generation.answer_parts:
        valid = [c for c in dict.fromkeys(part.citations) if c in known]
        dropped_citations += [c for c in part.citations if c not in known]
        if valid and part.text.strip():
            parts.append(AnswerPart(text=part.text.strip(), citations=valid))
        else:
            dropped_parts += 1

    return ValidatedAnswer(
        parts=parts,
        insufficient_context=generation.insufficient_context or not parts,
        dropped_citations=dropped_citations,
        dropped_parts=dropped_parts,
    )
