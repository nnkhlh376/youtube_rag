"""Retrieval evaluation (FR-19, FR-20): how often the right moments are retrieved.

No LLM call, so it costs nothing and can run after every change. For each
answerable question in questions.jsonl and each retrieval mode (dense, sparse,
hybrid) it retrieves the top chunks and scores them against the gold spans.

A retrieved chunk is relevant to a gold span when it comes from the same video
and its midpoint falls inside the span. Gold spans are whole chunks and
neighbouring chunks overlap by ~12%, so "touches the span" would also credit
the neighbours (decision 18).

Metrics, averaged over questions:
  - Recall@k: share of a question's gold spans hit in the top k. Compare and
    synthesis questions have several spans, so this rewards covering them all.
  - Hit@k: share of questions with at least one relevant chunk in the top k.
  - Video recall@k: share of a question's gold videos present in the top k.
  - MRR: 1 / rank of the first relevant chunk (0 if none in the top MAX_K).
Out-of-corpus questions have no gold spans and are skipped here; they are
scored on answers (abstention), not retrieval.

Usage (from the repo root; needs Qdrant running):
    uv run python -m eval.run_eval              # all questions, all modes
    uv run python -m eval.run_eval --smoke      # the 5 smoke questions
Writes eval/results/retrieval.md (summary tables) and retrieval.json (per question).
"""
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from eval.make_review import TYPE_LABEL, TYPE_ORDER, load
from src.youtube_rag.config import settings
from src.youtube_rag.ingestion.chunker import Chunk

HERE = Path(__file__).parent
RESULTS = HERE / "results"
MODES = ("dense", "sparse", "hybrid")
KS = (1, 3, 5, 10)
MAX_K = max(KS)
HEADLINE_K = 5   # what plain RAG puts in the prompt (settings.rerank_top_n)


def relevant_span(chunk: Chunk, gold: list[dict]) -> int | None:
    """Index of the gold span this chunk's midpoint falls in, or None."""
    mid = (chunk.timestamp_start + chunk.timestamp_end) / 2
    for i, span in enumerate(gold):
        if span["video_id"] == chunk.video_id and span["start"] <= mid <= span["end"]:
            return i
    return None


@dataclass
class QuestionScore:
    id: str
    type: str
    language: str
    mode: str
    retrieved: list[dict]                       # top MAX_K: video_id, start, gold span or None
    recall: dict[int, float] = field(default_factory=dict)
    hit: dict[int, float] = field(default_factory=dict)
    video_recall: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0


def score_question(question: dict, chunks: list[Chunk], mode: str) -> QuestionScore:
    """Score one question's ranked chunks (best first) against its gold spans."""
    gold = question["gold"]
    spans = [relevant_span(c, gold) for c in chunks[:MAX_K]]
    gold_videos = {s["video_id"] for s in gold}
    result = QuestionScore(
        id=question["id"], type=question["type"], language=question["language"], mode=mode,
        retrieved=[
            {"video_id": c.video_id, "start": round(c.timestamp_start), "gold_span": s}
            for c, s in zip(chunks[:MAX_K], spans, strict=True)
        ],
    )
    for k in KS:
        top = spans[:k]
        found = {s for s in top if s is not None}
        result.recall[k] = len(found) / len(gold)
        result.hit[k] = float(bool(found))
        videos = {c.video_id for c in chunks[:k]}
        result.video_recall[k] = len(gold_videos & videos) / len(gold_videos)
    first = next((rank for rank, s in enumerate(spans, start=1) if s is not None), None)
    result.mrr = 1 / first if first else 0.0
    return result


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(scores: list[QuestionScore]) -> dict:
    """Mean of each metric over *scores*."""
    return {
        "questions": len(scores),
        **{f"recall@{k}": mean([s.recall[k] for s in scores]) for k in KS},
        **{f"hit@{k}": mean([s.hit[k] for s in scores]) for k in KS},
        **{f"video_recall@{k}": mean([s.video_recall[k] for s in scores]) for k in KS},
        "mrr": mean([s.mrr for s in scores]),
    }


Search = Callable[[str, int, str], list[Chunk]]


def _hybrid_search(question: str, top_k: int, mode: str) -> list[Chunk]:
    from src.youtube_rag.retrieval import hybrid

    return [h.chunk for h in hybrid.hybrid_search(question, top_k=top_k, mode=mode)]


def evaluate(
    questions: list[dict], modes=MODES, search: Search = _hybrid_search
) -> list[QuestionScore]:
    """Score every answerable question under every mode."""
    answerable = [q for q in questions if q["gold"]]
    return [
        score_question(q, search(q["question"], MAX_K, mode), mode)
        for mode in modes
        for q in answerable
    ]


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def report(scores: list[QuestionScore], modes=MODES) -> str:
    """Markdown: overall table per mode, then Recall@5 by question type and language."""
    k = HEADLINE_K
    by_mode = {m: [s for s in scores if s.mode == m] for m in modes}
    lines = [
        "# Retrieval evaluation",
        "",
        f"Run {datetime.now(UTC):%Y-%m-%d %H:%M} UTC · embedding `{settings.embedding_model}` · "
        f"rrf_k={settings.rrf_k} · candidates per arm {settings.dense_top_k}/"
        f"{settings.sparse_top_k} · {len(next(iter(by_mode.values()), []))} answerable "
        "questions (out-of-corpus questions are scored on answers, not here).",
        "",
        "A chunk counts as relevant when its midpoint falls inside a gold span of the same "
        "video. Recall@k = share of a question's gold spans found in the top k, averaged "
        "over questions. Plain RAG sends the top 5 to the LLM.",
        "",
        "| Mode | Recall@1 | Recall@3 | **Recall@5** | Recall@10 | Hit@5 | Video recall@5 | MRR |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode, group in by_mode.items():
        s = summarize(group)
        lines.append(
            f"| {mode} | {_pct(s['recall@1'])} | {_pct(s['recall@3'])} | "
            f"**{_pct(s[f'recall@{k}'])}** | {_pct(s['recall@10'])} | {_pct(s[f'hit@{k}'])} | "
            f"{_pct(s[f'video_recall@{k}'])} | {s['mrr']:.2f} |"
        )

    lines += ["", f"## Recall@{k} by question type", "",
              "| Type | Questions | " + " | ".join(modes) + " |",
              "|---|---|" + "---|" * len(modes)]
    for type_ in TYPE_ORDER:
        cells = [summarize([s for s in group if s.type == type_]) for group in by_mode.values()]
        if not cells[0]["questions"]:
            continue
        lines.append(
            f"| {TYPE_LABEL[type_]} | {cells[0]['questions']} | "
            + " | ".join(_pct(c[f"recall@{k}"]) for c in cells) + " |"
        )

    lines += ["", f"## Recall@{k} by question language", "",
              "| Language | Questions | " + " | ".join(modes) + " |",
              "|---|---|" + "---|" * len(modes)]
    for lang in ("vi", "en"):
        cells = [summarize([s for s in group if s.language == lang]) for group in by_mode.values()]
        if cells[0]["questions"]:
            lines.append(
                f"| {lang} | {cells[0]['questions']} | "
                + " | ".join(_pct(c[f"recall@{k}"]) for c in cells) + " |"
            )

    misses = [s for s in by_mode.get("hybrid", []) if not s.hit[k]]
    if misses:
        lines += ["", f"## Hybrid misses (nothing relevant in the top {k})", ""]
        lines += [f"- {s.id} ({TYPE_LABEL[s.type]}, {s.language})" for s in misses]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--smoke", action="store_true", help="only the 5 smoke questions")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    questions = load()
    if args.smoke:
        questions = [q for q in questions if q.get("smoke")]

    scores = evaluate(questions, modes=args.modes)
    RESULTS.mkdir(exist_ok=True)
    suffix = "-smoke" if args.smoke else ""
    markdown = report(scores, modes=args.modes)
    (RESULTS / f"retrieval{suffix}.md").write_text(markdown, encoding="utf-8")
    (RESULTS / f"retrieval{suffix}.json").write_text(
        json.dumps(
            {
                "summary": {m: summarize([s for s in scores if s.mode == m]) for m in args.modes},
                "questions": [s.__dict__ for s in scores],
            },
            ensure_ascii=False, indent=1,
        ),
        encoding="utf-8",
    )
    print(markdown)
    print(f"Wrote {RESULTS / f'retrieval{suffix}.md'} and .json")


if __name__ == "__main__":
    main()
