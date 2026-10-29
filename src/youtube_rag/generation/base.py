"""generate(): the only entry point the rest of the pipeline calls (CLAUDE.md rule 8).

Contract (decision 9): the model gets numbered excerpts and returns answer
parts that cite excerpt IDs. "Not enough information" is a valid result
(insufficient_context=True), not an error.

Failure policy (decision 10):
  - Infrastructure errors (bad key, no credit, 429, 5xx, timeout, network) and
    a refusal raise GenerationError at once — the caller falls back to the
    extractive answer (NFR-09). The SDK has already retried what is retryable.
  - Output that isn't the agreed JSON (e.g. cut off at max_tokens) is retried
    once, then raises GenerationError too.
Checking that the cited IDs exist is validator.py's job, not this module's.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from src.youtube_rag.config import settings
from src.youtube_rag.ingestion.chunker import Chunk

MAX_ATTEMPTS = 2   # first try + one retry for malformed output


class GenerationError(RuntimeError):
    """No usable answer from the LLM; the caller should answer extractively.

    *usage* holds what the failed attempts still cost, so traces stay complete.
    """

    def __init__(self, message: str, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage or Usage()


@dataclass
class Excerpt:
    """A retrieved chunk as the model sees it: an ID it can cite, plus the text."""
    id: int
    chunk: Chunk


@dataclass
class AnswerPart:
    text: str
    citations: list[int]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )

    @property
    def cost_usd(self) -> float:
        return (
            self.input_tokens * settings.llm_price_input_per_mtok
            + self.output_tokens * settings.llm_price_output_per_mtok
        ) / 1_000_000


@dataclass
class Completion:
    """One raw reply from a provider, before parsing."""
    text: str
    stop_reason: str
    model: str
    usage: Usage


@dataclass
class Generation:
    """A parsed answer plus what it cost — the input to validator/renderer/trace."""
    answer_parts: list[AnswerPart]
    insufficient_context: bool
    model: str
    prompt_version: str
    attempts: int
    usage: Usage = field(default_factory=Usage)


def make_excerpts(chunks: list[Chunk]) -> list[Excerpt]:
    """Number retrieved chunks 1..n in retrieval order — the IDs the model cites."""
    return [Excerpt(id=i, chunk=c) for i, c in enumerate(chunks, start=1)]


def generate(question: str, excerpts: list[Excerpt]) -> Generation:
    """Answer *question* from *excerpts* with the configured LLM.

    Raises:
        GenerationError: the LLM failed or never produced the agreed JSON.
    """
    from src.youtube_rag.generation import prompt
    from src.youtube_rag.generation.providers import claude

    system = prompt.SYSTEM_PROMPT
    user = prompt.build_user_message(question, excerpts)

    usage = Usage()
    problem = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            completion = claude.complete(system, user, prompt.ANSWER_SCHEMA)
        except GenerationError as exc:
            exc.usage = usage + exc.usage   # earlier attempts were still billed
            raise
        usage += completion.usage
        if completion.stop_reason == "refusal":
            raise GenerationError(
                "the model declined to answer (stop_reason=refusal)", usage=usage
            )
        try:
            parts, insufficient = parse_answer(completion.text)
        except ValueError as exc:
            problem = f"{exc} (stop_reason={completion.stop_reason})"
            continue
        return Generation(
            answer_parts=parts,
            insufficient_context=insufficient,
            model=completion.model,
            prompt_version=prompt.PROMPT_VERSION,
            attempts=attempt,
            usage=usage,
        )
    raise GenerationError(
        f"no valid answer after {MAX_ATTEMPTS} attempts: {problem}", usage=usage
    )


def parse_answer(text: str) -> tuple[list[AnswerPart], bool]:
    """Parse the model's JSON into answer parts.

    Raises:
        ValueError: not JSON, or not the agreed shape.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"reply is not valid JSON: {exc}") from exc
    try:
        parts = [
            AnswerPart(text=str(p["text"]), citations=[int(c) for c in p["citations"]])
            for p in data["answer_parts"]
        ]
        insufficient = bool(data["insufficient_context"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"reply does not match the answer schema: {exc!r}") from exc
    return parts, insufficient
