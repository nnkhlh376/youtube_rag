"""Plain RAG (FR-26): one hybrid retrieval, one LLM call. The eval's baseline.

    question → hybrid_search (top rerank_top_n chunks) → excerpts 1..n
             → generate() → validate() (drop unknown IDs) → render() ([title @ mm:ss])

Still to come: the extractive fallback when the LLM fails (#39) and a trace
line per run (#40). Until then GenerationError propagates.

Usage (dev CLI):
    python -m src.youtube_rag.generation.rag "câu hỏi"
"""
from __future__ import annotations

from dataclasses import dataclass

from src.youtube_rag.config import settings
from src.youtube_rag.generation import renderer
from src.youtube_rag.generation.base import Excerpt, Generation, generate, make_excerpts
from src.youtube_rag.generation.prompt import PROMPT_VERSION
from src.youtube_rag.generation.renderer import RenderedAnswer
from src.youtube_rag.generation.validator import ValidatedAnswer, validate


@dataclass
class RagAnswer:
    question: str
    excerpts: list[Excerpt]
    generation: Generation        # the model's raw answer, usage and cost
    validated: ValidatedAnswer    # after the guardrail, with what it dropped
    answer: RenderedAnswer        # what users see: parts with clickable citations


def answer(question: str, video_ids: list[str] | None = None) -> RagAnswer:
    """Retrieve excerpts for *question* and have the LLM answer from them.

    With nothing retrieved, the LLM isn't called: the answer is
    insufficient_context at zero cost.

    Raises:
        GenerationError: the LLM failed (the extractive fallback arrives in #39).
    """
    from src.youtube_rag.retrieval import hybrid

    hits = hybrid.hybrid_search(question, video_ids=video_ids)
    excerpts = make_excerpts([h.chunk for h in hits])
    if excerpts:
        generation = generate(question, excerpts)
    else:
        generation = Generation(
            answer_parts=[],
            insufficient_context=True,
            model=settings.llm_model,
            prompt_version=PROMPT_VERSION,
            attempts=0,
        )
    validated = validate(generation, excerpts)
    return RagAnswer(
        question=question,
        excerpts=excerpts,
        generation=generation,
        validated=validated,
        answer=renderer.render(validated, excerpts),
    )


def _print(result: RagAnswer) -> None:
    """Dev output: the rendered answer, then what the guardrail dropped and the cost."""
    g, v = result.generation, result.validated
    print(renderer.to_text(result.answer))
    if v.dropped_citations or v.dropped_parts:
        print(
            f"\nguardrail: dropped unknown citations {v.dropped_citations}, "
            f"{v.dropped_parts} uncited part(s)"
        )
    print(
        f"\nmodel={g.model}  prompt={g.prompt_version}  attempts={g.attempts}  "
        f"tokens in/out={g.usage.input_tokens}/{g.usage.output_tokens}  "
        f"cost=${g.usage.cost_usd:.4f}"
    )


if __name__ == "__main__":
    import logging
    import sys

    from src.youtube_rag.generation.base import GenerationError

    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese on Windows consoles
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s  %(message)s")

    if len(sys.argv) < 2:
        print('Usage: python -m src.youtube_rag.generation.rag "question"')
        sys.exit(1)
    try:
        _print(answer(sys.argv[1]))
    except GenerationError as exc:
        print(f"LLM failed: {exc}")
        sys.exit(1)
