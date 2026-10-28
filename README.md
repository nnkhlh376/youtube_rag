# YouTube RAG

[![CI](https://github.com/nnkhlh376/youtube_rag/actions/workflows/ci.yml/badge.svg)](https://github.com/nnkhlh376/youtube_rag/actions/workflows/ci.yml)

Ask questions about a YouTube video's content and get answers with clickable
timestamp citations — `[Video Title @ mm:ss]`, linking straight to the moment
in the video where the answer comes from.

## Status

🚧 Week 1 — transcript extraction working, cleaning/chunking in progress.
See [CLAUDE.md](./CLAUDE.md) for the full 6-week plan and current checkpoint.

## Architecture

_TODO: diagram (Week 6)_

Pipeline (once complete):

```
YouTube URL → transcript.py → cleaner.py → chunker.py → embedder.py
    → vectorstore.py (Qdrant) → hybrid.py (BM25 + dense + RRF)
    → answer.py (claude-sonnet-5) → cited answer with deep-links
```

## Design decisions (and why)

_Fill in as each piece is built — the "why", not just the "what"._

- **Why bge-m3 instead of OpenAI embeddings?** _TODO (Week 3)_
- **Why hybrid (BM25 + dense + RRF) instead of dense-only?** _TODO (Week 4)_
- **Why chunk_size=512 / overlap=12%?** Tested 256/512/1024 on a real
  ~3.5-minute Vietnamese transcript excerpt (`notebooks/chunk_size_comparison.ipynb`):
  256 tokens (~46s/chunk) tends to cut off mid-idea; 1024 tokens (~124s/chunk)
  merges multiple distinct points into one chunk, diluting the embedding;
  512 (~77s/chunk) held together 1-2 related ideas without fragmenting too
  often. Only a qualitative check on one short sample, not a statistical
  result — real confirmation needs the Week 6 Recall@k eval. Also found that
  real tiktoken counts run well above a naive word count for Vietnamese
  (diacritics split into multiple subword tokens), so token budgets can't be
  estimated by counting words.
- **Why reranker is opt-in, not default?** _TODO (Week 4)_

## What didn't work (debugging notes)

_The point of this section is to show the failure, not just the fix._

- **Vietnamese punctuation restoration** — `deepmultilingualpunctuation` is
  trained mostly on European languages and can silently produce bad sentence
  breaks for Vietnamese. `cleaner.py` checks restoration confidence and falls
  back to gap-based sentence splitting (>1.5s silence = sentence boundary)
  when it's too low. _TODO: add before/after example once Week 2 cleaning is done._
- **Code-switched (Vietnamese + English) speech breaks Whisper's word
  recognition, and `initial_prompt` only partially fixes it.** Tested on a
  real ~9-minute Vietnamese ML presentation recording with no YouTube
  captions (forced through the Whisper fallback, `small` model). English
  jargon consistently gets phonetically mangled:

  | Said | Without `initial_prompt` | With `initial_prompt` listing the terms |
  |---|---|---|
  | Gini | "genie" / "Chinese" | still wrong — "genie" / "China" / "Ginny" (inconsistent) |
  | cross validation | "cost validation" | still wrong — "cost validation" / "Rocks With Adhesion" |
  | One-Hot Encoding | "one heart encoding" | still wrong — unchanged |
  | pipeline | "next line" / "byline" | still wrong — unchanged |
  | cost complexity pruning | "cost complexity burning" | still wrong — unchanged |
  | Test set | "Hetset" | ✅ fixed |
  | Baseline | "Baylight" / "Biceline" (different every time) | ✅ fixed, consistent throughout |

  Priming Whisper with a comma-separated term list (via `initial_prompt`,
  see `scripts/manual_transcribe_local_file.py --prompt`) fixed short,
  frequent words but left rarer/harder-to-pronounce jargon (Gini, cross
  validation) wrong — and in one run introduced new garbled text that
  wasn't there without the prompt. This is a known, hard limitation of
  ASR on code-switched speech, not a bug in this codebase — not worth
  chasing further given the project's scope. It mainly affects videos
  with no existing captions (the Whisper fallback is rare in practice)
  and could hurt retrieval recall later if a query uses the correct term
  for a word Whisper mangled.
- _TODO: log other failures as they happen (bad chunks, retrieval misses,
  hallucinated citations, etc.) — this is more convincing to a reader than a
  clean success story._

## Quick start

_TODO: fill in once the full pipeline exists (Week 5)_

```powershell
# Setup
cp .env.example .env   # add ANTHROPIC_API_KEY
uv sync

# Test transcript extraction (Checkpoint W1)
uv run python -m src.youtube_rag.ingestion.transcript "https://youtube.com/watch?v=..."

# Run tests
uv run pytest tests/ -v

# Lint
uv run ruff check src/
```

## Retrieval comparison

_TODO (Week 4) — table comparing dense-only vs. hybrid (BM25+dense+RRF) vs.
hybrid+reranker on the eval set below. This is the evidence for the hybrid
design choice, not just an assertion._

| Method | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| Dense-only | _TODO_ | _TODO_ | _TODO_ | _TODO_ |
| Hybrid (BM25+dense+RRF) | _TODO_ | _TODO_ | _TODO_ | _TODO_ |
| Hybrid + reranker | _TODO_ | _TODO_ | _TODO_ | _TODO_ |

## Eval results

_TODO (Week 6) — 40-50 Q&A pairs across 3-4 videos. Metrics: Recall@1/3/5,
MRR, Faithfulness (LLM-as-judge). Link the eval script/dataset here._

## Cost & limits awareness

- Whisper fallback capped at `whisper_max_minutes=15` (CPU inference is slow;
  longer videos need existing captions).
- `openai_cost_cap_usd` stops runaway spend if switching embedding provider
  to OpenAI.
- _TODO: actual $ cost per video indexed + per query answered, once Week 3-4 are done._

## Future work

Ideas parked for after the 6-week plan — not in scope now, kept here so they
aren't forgotten or accidentally started mid-project:

- **Local file upload as a second input option** (alongside a YouTube URL).
  Useful for lecture recordings that were never put on YouTube. Main
  tradeoff: the citation deep-link (`[Title @ mm:ss]` jumping to the exact
  moment) only works because we have a YouTube `video_id` to build the link
  from — a locally-uploaded file has nowhere to link to unless we also store
  the file and build our own seekable player (real scope: storage + player
  UI, not a small add-on). Cheapest version if this gets picked up: citations
  for local videos render as plain `[Title @ mm:ss]` text, not clickable.

## Known limitations

_TODO (Week 6)_

## Live demo

_TODO (Week 6) — Hugging Face Spaces or Railway link._
