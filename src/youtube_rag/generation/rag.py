"""Plain RAG (FR-26): one hybrid retrieval, one LLM call. The eval's baseline.

    question → hybrid_search (top rerank_top_n chunks) → excerpts 1..n
             → generate() → validate() (drop unknown IDs) → render() ([title @ mm:ss])
             ↘ LLM failed → extractive answer (the excerpts themselves, NFR-09)
    every run → one trace line (FR-17)

answer() never raises because of the LLM: a provider failure, a refusal or
malformed output becomes the extractive answer, with the reason recorded.

Usage (dev CLI):
    python -m src.youtube_rag.generation.rag "câu hỏi"
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from src.youtube_rag.config import settings
from src.youtube_rag.generation import renderer, trace
from src.youtube_rag.generation.base import (
    Excerpt,
    Generation,
    GenerationError,
    Usage,
    generate,
    make_excerpts,
)
from src.youtube_rag.generation.extractive import extractive_answer
from src.youtube_rag.generation.renderer import RenderedAnswer
from src.youtube_rag.generation.validator import ValidatedAnswer, validate

logger = logging.getLogger(__name__)

# How an answer was produced — recorded in traces and shown by UIs.
MODE_LLM = "llm"                 # the model answered (possibly insufficient_context)
MODE_EXTRACTIVE = "extractive"   # the model failed; excerpts shown instead
MODE_NO_HITS = "no_hits"         # nothing retrieved; no model call


@dataclass
class RagAnswer:
    question: str
    excerpts: list[Excerpt]
    answer: RenderedAnswer                # what users see
    mode: str
    usage: Usage                          # what this run cost, failed attempts included
    generation: Generation | None = None  # the model's raw answer (MODE_LLM only)
    validated: ValidatedAnswer | None = None
    error: str | None = None              # why the LLM failed (MODE_EXTRACTIVE)
    retrieval_mode: str = ""
    retrieval_ms: int = 0
    generation_ms: int = 0


def answer(
    question: str,
    video_ids: list[str] | None = None,
    retrieval_mode: str | None = None,
) -> RagAnswer:
    """Answer *question* from the corpus, with citations; writes a trace line.

    Args:
        video_ids: restrict retrieval to these videos.
        retrieval_mode: "dense", "sparse" or "hybrid"; defaults to
            settings.retrieval_mode.
    """
    from src.youtube_rag.retrieval import hybrid

    retrieval_mode = retrieval_mode or settings.retrieval_mode
    started = time.perf_counter()
    hits = hybrid.hybrid_search(question, video_ids=video_ids, mode=retrieval_mode)
    excerpts = make_excerpts([h.chunk for h in hits])
    retrieved = time.perf_counter()

    result = RagAnswer(
        question=question,
        excerpts=excerpts,
        answer=RenderedAnswer(parts=[], insufficient_context=True),
        mode=MODE_NO_HITS,
        usage=Usage(),
        retrieval_mode=retrieval_mode,
        retrieval_ms=_ms(started, retrieved),
    )
    if excerpts:
        try:
            result.generation = generate(question, excerpts)
        except GenerationError as exc:
            logger.warning("LLM failed, answering extractively: %s", exc)
            result.mode, result.error, result.usage = MODE_EXTRACTIVE, str(exc), exc.usage
            result.answer = extractive_answer(excerpts)
        else:
            result.mode, result.usage = MODE_LLM, result.generation.usage
            result.validated = validate(result.generation, excerpts)
            result.answer = renderer.render(result.validated, excerpts)
        result.generation_ms = _ms(retrieved, time.perf_counter())

    trace.write(trace.record_for(result))
    return result


def _ms(start: float, end: float) -> int:
    return round((end - start) * 1000)


def _print(result: RagAnswer) -> None:
    """Dev output: the rendered answer, then guardrail drops, errors and cost."""
    print(renderer.to_text(result.answer))
    v = result.validated
    if v and (v.dropped_citations or v.dropped_parts):
        print(
            f"\nguardrail: dropped unknown citations {v.dropped_citations}, "
            f"{v.dropped_parts} uncited part(s)"
        )
    if result.error:
        print(f"\nLLM error: {result.error}")
    g = result.generation
    print(
        f"\nmode={result.mode}  model={g.model if g else '-'}  "
        f"attempts={g.attempts if g else '-'}  "
        f"tokens in/out={result.usage.input_tokens}/{result.usage.output_tokens}  "
        f"cost=${result.usage.cost_usd:.4f}  "
        f"retrieve={result.retrieval_ms}ms  generate={result.generation_ms}ms"
    )


if __name__ == "__main__":
    import sys

    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese on Windows consoles
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s  %(message)s")

    if len(sys.argv) < 2:
        print('Usage: python -m src.youtube_rag.generation.rag "question"')
        sys.exit(1)
    _print(answer(sys.argv[1]))
