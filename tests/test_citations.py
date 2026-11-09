"""Tests for the citation guardrail (validator.py) and renderer.py — no API calls."""
from __future__ import annotations

import pytest

from src.youtube_rag.generation import renderer
from src.youtube_rag.generation.base import AnswerPart, Generation, make_excerpts
from src.youtube_rag.generation.validator import validate
from src.youtube_rag.ingestion.chunker import Chunk


def _chunk(index=0, video_id="-ya_CVVr59w", title="3.3. Hồi quy Ridge", start=252.4,
           source="youtube") -> Chunk:
    return Chunk(text=f"text {index}", timestamp_start=start, timestamp_end=start + 90,
                 chunk_index=index, video_id=video_id, video_title=title, source=source)


def _generation(*parts: tuple[str, list[int]], insufficient: bool = False) -> Generation:
    return Generation(
        answer_parts=[AnswerPart(text, cites) for text, cites in parts],
        insufficient_context=insufficient,
        model="claude-sonnet-5",
        prompt_version="rag-v1",
        attempts=1,
    )


EXCERPTS = make_excerpts([
    _chunk(0, start=252.4),
    _chunk(1, video_id="6WpU1hsCknk", title="3.4. Hồi quy LASSO", start=186.0),
])


# ── validator ────────────────────────────────────────────────────────────────

def test_valid_citations_pass_through_untouched() -> None:
    v = validate(_generation(("Ridge dùng L2.", [1]), ("LASSO dùng L1.", [2])), EXCERPTS)

    assert v.parts == [AnswerPart("Ridge dùng L2.", [1]), AnswerPart("LASSO dùng L1.", [2])]
    assert v.dropped_citations == []
    assert v.dropped_parts == 0
    assert v.insufficient_context is False


def test_unknown_id_is_dropped_but_the_part_keeps_its_valid_ones() -> None:
    v = validate(_generation(("Ridge và LASSO.", [1, 99, 2])), EXCERPTS)

    assert v.parts == [AnswerPart("Ridge và LASSO.", [1, 2])]
    assert v.dropped_citations == [99]


def test_part_with_only_unknown_ids_is_dropped() -> None:
    v = validate(_generation(("Có thật.", [1]), ("Bịa đặt.", [99, 0])), EXCERPTS)

    assert [p.text for p in v.parts] == ["Có thật."]
    assert v.dropped_citations == [99, 0]
    assert v.dropped_parts == 1


def test_part_without_any_citation_is_dropped() -> None:
    v = validate(_generation(("Không trích gì.", []), ("Có trích.", [2])), EXCERPTS)

    assert [p.text for p in v.parts] == ["Có trích."]
    assert v.dropped_parts == 1


def test_dropping_every_part_means_insufficient_context() -> None:
    v = validate(_generation(("Bịa.", [42])), EXCERPTS)

    assert v.parts == []
    assert v.insufficient_context is True


def test_duplicate_citations_collapse_in_order() -> None:
    v = validate(_generation(("x", [2, 1, 2, 1])), EXCERPTS)
    assert v.parts[0].citations == [2, 1]


def test_insufficient_context_from_the_model_is_kept() -> None:
    v = validate(_generation(insufficient=True), EXCERPTS)
    assert v.insufficient_context is True
    assert v.dropped_parts == 0


# ── renderer ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0, "00:00"), (59.9, "00:59"), (252.4, "04:12"), (3599, "59:59"), (3725, "1:02:05"),
     (-3, "00:00")],
)
def test_format_timestamp(seconds: float, text: str) -> None:
    assert renderer.format_timestamp(seconds) == text


def test_youtube_citation_links_to_the_second() -> None:
    c = renderer.citation_for(EXCERPTS[0])

    assert c.label == "[3.3. Hồi quy Ridge @ 04:12]"
    assert c.url == "https://www.youtube.com/watch?v=-ya_CVVr59w&t=252s"
    assert c.start_s == 252.4


def test_file_citation_has_no_url_but_keeps_the_seek_position() -> None:
    excerpt = make_excerpts([_chunk(source="file", video_id="file-abc", title="lecture")])[0]

    c = renderer.citation_for(excerpt)

    assert c.url is None
    assert c.start_s == 252.4
    assert c.label == "[lecture @ 04:12]"


def test_citation_without_a_title_shows_the_video_id() -> None:
    c = renderer.citation_for(make_excerpts([_chunk(title="")])[0])
    assert c.label.startswith("[-ya_CVVr59w @")


def test_render_attaches_citations_built_from_the_chunks() -> None:
    v = validate(_generation(("So sánh.", [2, 1])), EXCERPTS)

    answer = renderer.render(v, EXCERPTS)

    assert [c.label for c in answer.parts[0].citations] == [
        "[3.4. Hồi quy LASSO @ 03:06]",
        "[3.3. Hồi quy Ridge @ 04:12]",
    ]


def test_sources_lists_each_cited_excerpt_once() -> None:
    v = validate(_generation(("a", [1]), ("b", [2, 1])), EXCERPTS)

    answer = renderer.render(v, EXCERPTS)

    assert [c.excerpt_id for c in answer.sources] == [1, 2]


def test_to_text_shows_labels_then_links() -> None:
    v = validate(_generation(("Ridge dùng L2.", [1])), EXCERPTS)

    text = renderer.to_text(renderer.render(v, EXCERPTS))

    assert text.splitlines()[0] == "- Ridge dùng L2. [3.3. Hồi quy Ridge @ 04:12]"
    assert "[3.3. Hồi quy Ridge @ 04:12] https://www.youtube.com/watch?v=-ya_CVVr59w&t=252s" in text


def test_to_text_indents_a_multi_line_part_under_its_bullet() -> None:
    v = validate(_generation(("Hàm chi phí:\n$$J = \\frac{1}{2m}\\sum e^2$$\n", [1])), EXCERPTS)

    lines = renderer.to_text(renderer.render(v, EXCERPTS)).splitlines()

    assert lines[0] == "- Hàm chi phí:"
    assert lines[1] == "  $$J = \\frac{1}{2m}\\sum e^2$$ [3.3. Hồi quy Ridge @ 04:12]"


def test_to_text_of_an_empty_answer_says_not_enough_information() -> None:
    v = validate(_generation(insufficient=True), EXCERPTS)
    assert renderer.to_text(renderer.render(v, EXCERPTS)) == renderer.NOT_ENOUGH_INFO
