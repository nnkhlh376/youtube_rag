"""Plain RAG (FR-26): one hybrid retrieval, one LLM call. The eval's baseline.

    question → hybrid_search (top rerank_top_n chunks) → excerpts 1..n → generate()

Still to come: dropping citations to unknown IDs and rendering
[Video title @ mm:ss] links (#38), the extractive fallback when the LLM fails
(#39), and a trace line per run (#40). Until then GenerationError propagates.

Usage (dev CLI):
    python -m src.youtube_rag.generation.rag "câu hỏi"
"""
from __future__ import annotations

from dataclasses import dataclass

from src.youtube_rag.config import settings
from src.youtube_rag.generation.base import Excerpt, Generation, generate, make_excerpts
from src.youtube_rag.generation.prompt import PROMPT_VERSION


@dataclass
class RagAnswer:
    question: str
    excerpts: list[Excerpt]
    generation: Generation


def answer(question: str, video_ids: list[str] | None = None) -> RagAnswer:
    """Retrieve excerpts for *question* and have the LLM answer from them.

    With nothing retrieved, the LLM isn't called: the answer is
    insufficient_context at zero cost.

    Raises:
        GenerationError: the LLM failed (the extractive fallback arrives in #39).
    """
    from src.youtube_rag.retrieval import hybrid

    excerpts = make_excerpts([h.chunk for h in hybrid.hybrid_search(question, video_ids=video_ids)])
    if not excerpts:
        return RagAnswer(
            question=question,
            excerpts=[],
            generation=Generation(
                answer_parts=[],
                insufficient_context=True,
                model=settings.llm_model,
                prompt_version=PROMPT_VERSION,
                attempts=0,
            ),
        )
    return RagAnswer(question=question, excerpts=excerpts, generation=generate(question, excerpts))


def _mmss(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def _print(result: RagAnswer) -> None:
    """Dev output: answer parts with raw IDs, then what each ID points to."""
    g = result.generation
    if g.insufficient_context:
        print("Không đủ thông tin trong các đoạn tìm được để trả lời.")
    for part in g.answer_parts:
        print(f"- {part.text} {''.join(f'[{c}]' for c in part.citations)}")

    by_id = {e.id: e.chunk for e in result.excerpts}
    cited = sorted({c for p in g.answer_parts for c in p.citations})
    print()
    for cid in cited:
        chunk = by_id.get(cid)
        if chunk is None:
            print(f"[{cid}] (unknown ID — validator.py will drop this, #38)")
            continue
        link = f"https://youtube.com/watch?v={chunk.video_id}&t={int(chunk.timestamp_start)}"
        title = chunk.video_title or chunk.video_id
        print(f"[{cid}] {title} @ {_mmss(chunk.timestamp_start)}  {link}")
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
