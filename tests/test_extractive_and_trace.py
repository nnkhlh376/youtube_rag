"""Tests for the extractive fallback, run traces, and how rag.answer() uses both.

Retrieval and generate() are mocked; traces go to a temp file (conftest.py).
"""
from __future__ import annotations

import json

import pytest

from src.youtube_rag.generation import extractive, rag, renderer, trace
from src.youtube_rag.generation.base import AnswerPart, Generation, GenerationError, Usage
from src.youtube_rag.ingestion.chunker import Chunk
from src.youtube_rag.retrieval import hybrid
from src.youtube_rag.retrieval.vectorstore import SearchHit


def _chunk(index: int, text: str = "Ridge thêm phạt L2 vào hàm mất mát") -> Chunk:
    return Chunk(text=text, timestamp_start=60.0 * index, timestamp_end=60.0 * index + 50,
                 chunk_index=index, video_id="-ya_CVVr59w", video_title="3.3. Hồi quy Ridge")


@pytest.fixture
def retrieval(mocker):
    return mocker.patch.object(
        hybrid, "hybrid_search",
        return_value=[SearchHit(_chunk(1), 0.03), SearchHit(_chunk(4), 0.02)],
    )


def _generation(parts=(("Ridge phạt L2.", [1, 7]),)) -> Generation:
    return Generation(
        answer_parts=[AnswerPart(t, c) for t, c in parts],
        insufficient_context=False, model="claude-sonnet-5", prompt_version="rag-v1",
        attempts=1, usage=Usage(3000, 500),
    )


# ── extractive ───────────────────────────────────────────────────────────────

def test_snippet_keeps_short_text_and_cuts_long_text_at_a_word() -> None:
    assert extractive.snippet("  ngắn   gọn ") == "ngắn gọn"
    cut = extractive.snippet("gradient descent " * 40, limit=30)
    assert cut.endswith("…")
    assert len(cut) <= 31
    assert not cut[:-1].endswith(" ")


def test_extractive_answer_cites_each_excerpt_under_a_notice() -> None:
    from src.youtube_rag.generation.base import make_excerpts

    answer = extractive.extractive_answer(make_excerpts([_chunk(1), _chunk(4)]))

    assert answer.notice == extractive.NOTICE
    assert [p.citations[0].label for p in answer.parts] == [
        "[3.3. Hồi quy Ridge @ 01:00]",
        "[3.3. Hồi quy Ridge @ 04:00]",
    ]
    assert renderer.to_text(answer).startswith(extractive.NOTICE)


# ── rag.answer: modes ────────────────────────────────────────────────────────

def test_llm_failure_falls_back_to_extractive_with_reason_and_cost(retrieval, mocker) -> None:
    mocker.patch.object(
        rag, "generate",
        side_effect=GenerationError("credit balance is too low", usage=Usage(1000, 50)),
    )

    result = rag.answer("Ridge là gì?")

    assert result.mode == rag.MODE_EXTRACTIVE
    assert result.error == "credit balance is too low"
    assert result.usage == Usage(1000, 50)
    assert result.answer.notice == extractive.NOTICE
    assert len(result.answer.parts) == 2
    assert result.generation is None


def test_insufficient_context_is_not_a_failure(retrieval, mocker) -> None:
    mocker.patch.object(rag, "generate", return_value=Generation(
        answer_parts=[], insufficient_context=True, model="m", prompt_version="v", attempts=1,
    ))

    result = rag.answer("Ai phát minh ra pizza?")

    assert result.mode == rag.MODE_LLM
    assert result.answer.notice == ""
    assert renderer.to_text(result.answer) == renderer.NOT_ENOUGH_INFO


def test_llm_answer_is_validated_and_rendered(retrieval, mocker) -> None:
    mocker.patch.object(rag, "generate", return_value=_generation())

    result = rag.answer("Ridge là gì?", retrieval_mode="dense")

    assert result.mode == rag.MODE_LLM
    assert result.validated.dropped_citations == [7]
    assert result.usage == Usage(3000, 500)
    assert retrieval.call_args.kwargs["mode"] == "dense"


# ── traces ───────────────────────────────────────────────────────────────────

def test_each_answer_appends_one_trace_line(retrieval, mocker, isolated_traces) -> None:
    mocker.patch.object(rag, "generate", return_value=_generation())

    rag.answer("Ridge là gì?")
    rag.answer("LASSO là gì?")

    lines = isolated_traces.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["question"] for line in lines] == ["Ridge là gì?", "LASSO là gì?"]


def test_trace_records_config_steps_usage_and_answer(retrieval, mocker, isolated_traces) -> None:
    mocker.patch.object(rag, "generate", return_value=_generation())

    rag.answer("Ridge là gì?")

    (record,) = trace.read(isolated_traces)
    assert record["pipeline"] == "rag"
    assert record["mode"] == "llm"
    assert record["error"] is None
    assert record["config"]["prompt_version"] == "rag-v1"
    assert record["config"]["retrieval_mode"] == rag.settings.retrieval_mode   # the default
    retrieve, generate_step = record["steps"]
    assert [h["chunk_index"] for h in retrieve["hits"]] == [1, 4]
    assert generate_step["attempts"] == 1
    assert record["usage"] == {"input_tokens": 3000, "output_tokens": 500, "cost_usd": 0.011}
    assert record["answer"] == [{"text": "Ridge phạt L2.", "citations": [1]}]
    assert record["dropped_citations"] == [7]
    assert "Ridge phạt L2." in json.dumps(record, ensure_ascii=False)   # stays readable


def test_trace_of_an_extractive_run_keeps_the_error(retrieval, mocker, isolated_traces) -> None:
    mocker.patch.object(rag, "generate", side_effect=GenerationError("timeout"))

    rag.answer("q")

    (record,) = trace.read(isolated_traces)
    assert record["mode"] == "extractive"
    assert record["error"] == "timeout"
    assert record["config"]["prompt_version"] is None


def test_trace_write_failure_only_warns(mocker, caplog, tmp_path) -> None:
    blocked = tmp_path / "file-not-dir"
    blocked.write_text("x")

    trace.write({"q": 1}, path=blocked / "traces.jsonl")   # parent is a file → OSError

    assert "Could not write trace" in caplog.text


def test_tracing_can_be_switched_off(mocker, isolated_traces) -> None:
    mocker.patch.object(trace.settings, "trace_enabled", False)
    trace.write({"q": 1})
    assert not isolated_traces.exists()


def test_read_skips_malformed_lines_and_summarize_totals(isolated_traces) -> None:
    isolated_traces.write_text(
        '{"mode": "llm", "usage": {"cost_usd": 0.012}}\n'
        "not json\n"
        '{"mode": "extractive", "usage": {"cost_usd": 0.0}}\n'
        '{"mode": "llm", "usage": {"cost_usd": 0.018}}\n',
        encoding="utf-8",
    )

    summary = trace.summarize(trace.read())

    assert summary == {
        "runs": 3,
        "total_cost_usd": 0.03,
        "mean_cost_usd": 0.01,
        "modes": {"llm": 2, "extractive": 1},
    }


def test_read_of_a_missing_file_is_empty(tmp_path) -> None:
    assert trace.read(tmp_path / "none.jsonl") == []
