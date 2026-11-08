"""Shape checks for eval/questions.jsonl (decision 18) — catches a broken edit early.

These check the format and the agreed distribution, not whether the answers are
right; that is what eval/review.md and a human are for.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from eval.make_review import load, render

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = load(ROOT / "eval" / "questions.jsonl")
CORPUS_MD = (ROOT / "docs" / "corpus.md").read_text("utf-8")
CORPUS_IDS = set(re.findall(r"\| `([\w-]{11})` \|", CORPUS_MD))

TYPES = {"in_video", "find_video", "compare", "synthesis", "cross_language", "out_of_corpus"}


def test_corpus_list_is_parsed() -> None:
    assert len(CORPUS_IDS) == 20


def test_every_question_has_the_agreed_fields() -> None:
    for q in QUESTIONS:
        fields = {"id", "question", "language", "type", "gold", "reference_answer"}
        assert fields <= q.keys(), q["id"]
        assert q["language"] in {"vi", "en"}, q["id"]
        assert q["type"] in TYPES, q["id"]
        assert q["question"].strip() and q["reference_answer"].strip(), q["id"]


def test_ids_are_unique() -> None:
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids))


def test_distribution_matches_the_plan() -> None:
    assert len(QUESTIONS) == 50
    assert Counter(q["type"] for q in QUESTIONS) == {
        "in_video": 20, "find_video": 7, "compare": 7,
        "synthesis": 6, "cross_language": 5, "out_of_corpus": 5,
    }


def test_each_corpus_video_has_exactly_one_in_video_question() -> None:
    in_video = [q for q in QUESTIONS if q["type"] == "in_video"]
    videos = [span["video_id"] for q in in_video for span in q["gold"]]
    assert sorted(videos) == sorted(CORPUS_IDS)


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_gold_spans_point_into_the_corpus(q: dict) -> None:
    if q["type"] == "out_of_corpus":
        assert q["gold"] == []
        return
    assert q["gold"], "answerable questions need at least one gold span"
    for span in q["gold"]:
        assert span["video_id"] in CORPUS_IDS
        assert 0 <= span["start"] < span["end"]


def test_cross_language_questions_are_vietnamese_about_english_videos() -> None:
    english_videos = {q["gold"][0]["video_id"] for q in QUESTIONS
                      if q["type"] == "in_video" and q["language"] == "en"}
    for q in QUESTIONS:
        if q["type"] == "cross_language":
            assert q["language"] == "vi"
            assert {s["video_id"] for s in q["gold"]} <= english_videos


def test_smoke_set_has_five_questions_of_different_kinds() -> None:
    smoke = [q for q in QUESTIONS if q.get("smoke")]
    assert len(smoke) == 5
    assert {"in_video", "compare", "cross_language", "out_of_corpus"} <= {q["type"] for q in smoke}
    assert {q["language"] for q in smoke} == {"vi", "en"}


def test_review_page_links_every_gold_span() -> None:
    page = render(QUESTIONS, titles={})
    spans = sum(len(q["gold"]) for q in QUESTIONS)
    assert page.count("https://www.youtube.com/watch?v=") == spans
