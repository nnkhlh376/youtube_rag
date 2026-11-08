"""Write eval/review.md: every eval question with links that open each gold span.

The question set (questions.jsonl) is hand-checked by watching the cited
moments; this page makes that a click per span. Questions marked ★ are the
ones to review first (the smoke set, compare and synthesis questions).

Usage (from the repo root):
    uv run python -m eval.make_review
"""
from __future__ import annotations

import json
from pathlib import Path

from src.youtube_rag.generation.renderer import format_timestamp
from src.youtube_rag.ingestion import catalog
from src.youtube_rag.ingestion.transcript import watch_url

HERE = Path(__file__).parent
QUESTIONS = HERE / "questions.jsonl"
REVIEW = HERE / "review.md"

TYPE_ORDER = ["in_video", "find_video", "compare", "synthesis", "cross_language", "out_of_corpus"]
TYPE_LABEL = {
    "in_video": "Trong một video",
    "find_video": "Tìm video",
    "compare": "So sánh",
    "synthesis": "Tổng hợp nhiều video",
    "cross_language": "Chéo ngôn ngữ",
    "out_of_corpus": "Ngoài kho",
}
PRIORITY_TYPES = {"compare", "synthesis"}


def load(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _titles() -> dict[str, str]:
    try:
        return {v.video_id: v.title for v in catalog.list_videos()}
    except Exception:  # no catalog yet: fall back to video IDs
        return {}


def _priority(q: dict) -> bool:
    return bool(q.get("smoke")) or q["type"] in PRIORITY_TYPES


def render(questions: list[dict], titles: dict[str, str]) -> str:
    lines = [
        "# Duyệt bộ eval",
        "",
        "Bấm từng link để mở video đúng đoạn đáp án (gold), kiểm tra câu hỏi, đoạn video và "
        "đáp án mẫu có khớp nhau không. Câu sai thì sửa trong `questions.jsonl` (hoặc ghi chú "
        "ở đây) rồi chạy lại `uv run python -m eval.make_review`.",
        "",
        f"★ = nên duyệt trước ({sum(map(_priority, questions))} câu: smoke set, so sánh, "
        "tổng hợp). "
        "Đoạn gold là cả chunk (~1–3 phút), nên câu trả lời nằm *đâu đó* trong đoạn.",
        "",
    ]
    for type_ in TYPE_ORDER:
        group = [q for q in questions if q["type"] == type_]
        if not group:
            continue
        lines += [f"## {TYPE_LABEL[type_]} ({len(group)})", ""]
        for q in group:
            star = "★ " if _priority(q) else ""
            smoke = " · smoke" if q.get("smoke") else ""
            lines.append(f"### {star}{q['id']} · {q['language']}{smoke}")
            lines.append(f"**{q['question']}**")
            lines.append("")
            for span in q["gold"] or []:
                title = titles.get(span["video_id"]) or span["video_id"]
                start, end = format_timestamp(span["start"]), format_timestamp(span["end"])
                url = f"{watch_url(span['video_id'])}&t={int(span['start'])}s"
                lines.append(f"- [{title} @ {start}–{end}]({url})")
            if not q["gold"]:
                lines.append("- _(không có đoạn nào — câu ngoài kho)_")
            lines += ["", f"> {q['reference_answer']}", "", "- [ ] Đã duyệt", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    questions = load()
    REVIEW.write_text(render(questions, _titles()), encoding="utf-8")
    print(f"Wrote {REVIEW} ({len(questions)} questions).")
