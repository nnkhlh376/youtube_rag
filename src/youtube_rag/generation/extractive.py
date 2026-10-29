"""Extractive fallback (NFR-09): when the LLM fails, show what retrieval found.

No model call, no cost. Each retrieved excerpt becomes one part — a short
snippet of the transcript with its [Video title @ mm:ss] citation — under a
notice saying no generated answer was available. The app never shows a bare
error because the LLM is down, out of credit or rate-limited (decision 10).

"Not enough information" from the model is a valid answer, not a failure, so
it never lands here.
"""
from __future__ import annotations

from src.youtube_rag.generation.base import Excerpt
from src.youtube_rag.generation.renderer import RenderedAnswer, RenderedPart, citation_for

NOTICE = (
    "Không tạo được câu trả lời tự động lúc này — dưới đây là các đoạn video "
    "liên quan nhất."
)
SNIPPET_CHARS = 300


def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """The first ~*limit* characters of *text*, cut at a word boundary."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0] or text[:limit]
    return cut + "…"


def extractive_answer(excerpts: list[Excerpt]) -> RenderedAnswer:
    """One cited snippet per excerpt, in retrieval order."""
    return RenderedAnswer(
        parts=[
            RenderedPart(text=snippet(e.chunk.text), citations=[citation_for(e)])
            for e in excerpts
        ],
        insufficient_context=not excerpts,
        notice=NOTICE,
    )
