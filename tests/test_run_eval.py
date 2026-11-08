"""Tests for eval/run_eval.py's scoring — no Qdrant, no model: search is faked."""
from __future__ import annotations

import pytest

from eval import run_eval
from src.youtube_rag.ingestion.chunker import Chunk


def _chunk(video: str, start: float, end: float, index: int = 0) -> Chunk:
    return Chunk(text="t", timestamp_start=start, timestamp_end=end,
                 chunk_index=index, video_id=video)


QUESTION = {
    "id": "q99", "type": "compare", "language": "vi", "question": "Ridge khác LASSO?",
    "gold": [{"video_id": "ridge", "start": 100, "end": 300},
             {"video_id": "lasso", "start": 0, "end": 120}],
}


# ── relevance ────────────────────────────────────────────────────────────────

def test_a_chunk_is_relevant_when_its_midpoint_is_inside_the_span() -> None:
    assert run_eval.relevant_span(_chunk("ridge", 120, 280), QUESTION["gold"]) == 0
    assert run_eval.relevant_span(_chunk("lasso", 0, 100), QUESTION["gold"]) == 1


def test_a_neighbour_that_only_overlaps_the_edge_is_not_relevant() -> None:
    # Overlaps the gold span by 30 s, but its midpoint (390) is outside it.
    assert run_eval.relevant_span(_chunk("ridge", 270, 510), QUESTION["gold"]) is None


def test_the_same_times_in_another_video_are_not_relevant() -> None:
    assert run_eval.relevant_span(_chunk("other", 120, 280), QUESTION["gold"]) is None


# ── score_question ───────────────────────────────────────────────────────────

def test_recall_counts_how_many_gold_spans_are_covered() -> None:
    ranked = [
        _chunk("other", 0, 60),          # 1: miss
        _chunk("ridge", 120, 280),       # 2: span 0
        _chunk("ridge", 150, 250, 1),    # 3: span 0 again — no extra credit
        _chunk("x", 0, 10),              # 4
        _chunk("y", 0, 10),              # 5
        _chunk("lasso", 10, 90),         # 6: span 1
    ]

    s = run_eval.score_question(QUESTION, ranked, "hybrid")

    assert s.recall[1] == 0
    assert s.recall[3] == pytest.approx(0.5)
    assert s.recall[5] == pytest.approx(0.5)
    assert s.recall[10] == pytest.approx(1.0)
    assert s.hit[1] == 0 and s.hit[3] == 1
    assert s.mrr == pytest.approx(1 / 2)
    assert s.video_recall[5] == pytest.approx(0.5)     # ridge yes, lasso not until rank 6
    assert [r["gold_span"] for r in s.retrieved[:3]] == [None, 0, 0]


def test_nothing_relevant_scores_zero() -> None:
    s = run_eval.score_question(QUESTION, [_chunk("other", 0, 60)], "dense")
    assert s.recall[5] == 0 and s.hit[5] == 0 and s.mrr == 0


# ── evaluate / report ────────────────────────────────────────────────────────

def test_evaluate_runs_each_mode_and_skips_out_of_corpus_questions() -> None:
    questions = [QUESTION, {**QUESTION, "id": "q98", "type": "out_of_corpus", "gold": []}]
    calls = []

    def fake_search(question, top_k, mode):
        calls.append((question, top_k, mode))
        return [_chunk("ridge", 120, 280)]

    scores = run_eval.evaluate(questions, modes=("dense", "hybrid"), search=fake_search)

    assert [(s.id, s.mode) for s in scores] == [("q99", "dense"), ("q99", "hybrid")]
    assert {c[1] for c in calls} == {run_eval.MAX_K}


def test_summary_averages_over_questions() -> None:
    hit = run_eval.score_question(QUESTION, [_chunk("ridge", 120, 280), _chunk("lasso", 0, 100)],
                                  "dense")
    miss = run_eval.score_question(QUESTION, [], "dense")

    summary = run_eval.summarize([hit, miss])

    assert summary["questions"] == 2
    assert summary["recall@5"] == pytest.approx(0.5)
    assert summary["mrr"] == pytest.approx(0.5)


def test_report_has_a_row_per_mode_and_lists_hybrid_misses() -> None:
    scores = [
        run_eval.score_question(QUESTION, [_chunk("ridge", 120, 280)], "dense"),
        run_eval.score_question(QUESTION, [], "hybrid"),
    ]

    text = run_eval.report(scores, modes=("dense", "hybrid"))

    assert "| dense | " in text and "| hybrid | " in text
    assert "**50%**" in text                      # dense Recall@5
    assert "- q99 (So sánh, vi)" in text          # hybrid missed it
