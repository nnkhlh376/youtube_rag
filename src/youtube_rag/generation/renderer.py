"""Turn excerpt IDs into citations a person can click: [Video title @ mm:ss].

Everything shown here — title, timestamp, URL — comes from the stored chunk,
never from the model's text, so a citation always points at a real moment in
a real video (FR-14, NFR-01).

  - YouTube: a deep link with &t=<seconds>s, built from the video ID alone.
  - Local file (FR-30): no URL; the app's player seeks to start_s.

The structured RenderedAnswer is what the CLI, API (FR-22) and UI (FR-23)
consume; to_text() is the plain-text form for the terminal.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.youtube_rag.generation.base import Excerpt
from src.youtube_rag.generation.validator import ValidatedAnswer
from src.youtube_rag.ingestion.transcript import watch_url


@dataclass(frozen=True)
class Citation:
    excerpt_id: int
    video_id: str
    video_title: str
    source: str            # "youtube" | "file"
    start_s: float         # where to start playing
    url: str | None        # YouTube deep link; None for local files

    @property
    def label(self) -> str:
        return f"[{self.video_title} @ {format_timestamp(self.start_s)}]"


@dataclass
class RenderedPart:
    text: str
    citations: list[Citation]


@dataclass
class RenderedAnswer:
    parts: list[RenderedPart]
    insufficient_context: bool
    notice: str = ""       # shown above the parts, e.g. the extractive fallback's

    @property
    def sources(self) -> list[Citation]:
        """Every distinct citation, in first-cited order."""
        return list(dict.fromkeys(c for p in self.parts for c in p.citations))


def format_timestamp(seconds: float) -> str:
    """mm:ss, or h:mm:ss from one hour on."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def citation_for(excerpt: Excerpt) -> Citation:
    chunk = excerpt.chunk
    start = max(0.0, chunk.timestamp_start)
    url = f"{watch_url(chunk.video_id)}&t={int(start)}s" if chunk.source == "youtube" else None
    return Citation(
        excerpt_id=excerpt.id,
        video_id=chunk.video_id,
        video_title=chunk.video_title or chunk.video_id,
        source=chunk.source,
        start_s=start,
        url=url,
    )


def render(answer: ValidatedAnswer, excerpts: list[Excerpt]) -> RenderedAnswer:
    """Attach a Citation to every cited ID (all IDs are known after validate())."""
    by_id = {e.id: citation_for(e) for e in excerpts}
    return RenderedAnswer(
        parts=[
            RenderedPart(text=p.text, citations=[by_id[c] for c in p.citations])
            for p in answer.parts
        ],
        insufficient_context=answer.insufficient_context,
    )


NOT_ENOUGH_INFO = "Không đủ thông tin trong các video để trả lời câu hỏi này."


def to_text(answer: RenderedAnswer) -> str:
    """Terminal form: each part with its citation labels, then the links."""
    if not answer.parts:
        return NOT_ENOUGH_INFO
    lines = [answer.notice, ""] if answer.notice else []
    for p in answer.parts:
        # A part can span lines (a $$...$$ equation, a list); indent them under its bullet.
        text = p.text.strip().replace("\n", "\n  ")
        lines.append(f"- {text} {' '.join(c.label for c in p.citations)}")
    lines.append("")
    for c in answer.sources:
        where = c.url or f"(local file {c.video_id}, seek to {int(c.start_s)}s)"
        lines.append(f"{c.label} {where}")
    return "\n".join(lines)
