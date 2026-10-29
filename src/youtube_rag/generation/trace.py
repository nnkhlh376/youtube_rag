"""Run traces (FR-17): one JSON line per answered question.

Each line records what is needed to explain, cost and reproduce a run:
question, config (model, effort, prompt version, retrieval settings), the
steps with their latency, the retrieved chunks, tokens and cost, the answer
with its citation IDs, what the guardrail dropped, and whether the answer came
from the LLM or the extractive fallback (and why).

The same shape serves the agent later: it simply has more steps.
Nothing secret is written — no API key, no request headers.

Usage:
    python -m src.youtube_rag.generation.trace      # totals: runs, cost, modes
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from src.youtube_rag.config import settings

if TYPE_CHECKING:
    from src.youtube_rag.generation.rag import RagAnswer

logger = logging.getLogger(__name__)


def record_for(result: RagAnswer) -> dict:
    """The trace line for one plain-RAG run."""
    g, v = result.generation, result.validated
    return {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "pipeline": "rag",
        "question": result.question,
        "config": {
            "model": settings.llm_model,
            "effort": settings.llm_effort,
            "prompt_version": g.prompt_version if g else None,
            "retrieval_mode": result.retrieval_mode,
            "top_k": settings.rerank_top_n,
            "dense_top_k": settings.dense_top_k,
            "sparse_top_k": settings.sparse_top_k,
            "rrf_k": settings.rrf_k,
        },
        "steps": [
            {
                "name": "retrieve",
                "latency_ms": result.retrieval_ms,
                "hits": [
                    {
                        "id": e.id,
                        "video_id": e.chunk.video_id,
                        "chunk_index": e.chunk.chunk_index,
                        "start": e.chunk.timestamp_start,
                    }
                    for e in result.excerpts
                ],
            },
            {
                "name": "generate",
                "latency_ms": result.generation_ms,
                "attempts": g.attempts if g else None,
            },
        ],
        "mode": result.mode,
        "error": result.error,
        "usage": {
            "input_tokens": result.usage.input_tokens,
            "output_tokens": result.usage.output_tokens,
            "cost_usd": round(result.usage.cost_usd, 6),
        },
        "insufficient_context": result.answer.insufficient_context,
        "answer": [
            {"text": p.text, "citations": [c.excerpt_id for c in p.citations]}
            for p in result.answer.parts
        ],
        "dropped_citations": v.dropped_citations if v else [],
        "dropped_parts": v.dropped_parts if v else 0,
    }


def write(record: dict, path: str | Path | None = None) -> None:
    """Append *record* as one JSON line. A failure only warns — the answer matters more."""
    if not settings.trace_enabled:
        return
    target = Path(path or settings.trace_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("Could not write trace to %s: %s", target, exc)


def read(path: str | Path | None = None) -> list[dict]:
    """All trace records; malformed lines are skipped."""
    target = Path(path or settings.trace_path)
    if not target.exists():
        return []
    records = []
    for line in target.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def summarize(records: list[dict]) -> dict:
    """Totals for a budget check: runs, spend, mean cost per run, runs per mode."""
    costs = [r.get("usage", {}).get("cost_usd", 0.0) for r in records]
    modes: dict[str, int] = {}
    for r in records:
        modes[r.get("mode", "?")] = modes.get(r.get("mode", "?"), 0) + 1
    return {
        "runs": len(records),
        "total_cost_usd": round(sum(costs), 4),
        "mean_cost_usd": round(sum(costs) / len(costs), 4) if costs else 0.0,
        "modes": modes,
    }


if __name__ == "__main__":
    s = summarize(read())
    print(
        f"{s['runs']} runs in {settings.trace_path}  ·  total ${s['total_cost_usd']:.4f}  ·  "
        f"mean ${s['mean_cost_usd']:.4f}/run  ·  modes {s['modes']}"
    )
