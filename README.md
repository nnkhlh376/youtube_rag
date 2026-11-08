# YouTube RAG — cross-lingual lecture Q&A with timestamped citations

[![CI](https://github.com/nnkhlh376/youtube_rag/actions/workflows/ci.yml/badge.svg)](https://github.com/nnkhlh376/youtube_rag/actions/workflows/ci.yml)

Ask a question about a collection of machine-learning lectures — in Vietnamese
or English — and get an answer in the language you asked, where every claim
cites the exact moment of the video it comes from: **`[Video title @ mm:ss]`**,
linking straight to that second on YouTube.

Built from scratch in Python (no LangChain): transcript ingestion, retrieval
with Qdrant and bge-m3, answering with the Claude API, and an evaluation set to
measure it all.

## Example

A Vietnamese question that only an **English** lecture answers. Retrieval
finds Andrew Ng's lecture on the learning rate, and the answer comes back in
Vietnamese with links to the right seconds:

![Terminal run: a Vietnamese question answered from an English lecture, with two cited timestamps](docs/demo.png)

> **Learning rate quá lớn thì gradient descent bị gì?** *(What happens to
> gradient descent if the learning rate is too large?)*
>
> - Nếu learning rate (Alpha) quá lớn, mỗi bước cập nhật W sẽ là một bước nhảy
>   rất lớn, khiến thuật toán vượt qua (overshoot) điểm cực tiểu thay vì tiến
>   gần đến nó.
>   [[#18 Machine Learning Specialization @ 00:01]](https://www.youtube.com/watch?v=k0h8emRAAHE&t=1s)
> - Hệ quả là giá trị cost J có thể tăng lên thay vì giảm, và các bước lặp tiếp
>   theo có thể tiếp tục overshoot ngày càng xa điểm cực tiểu, khiến gradient
>   descent không thể hội tụ (converge) mà thậm chí có thể phân kỳ (diverge).
>   [[#18 Machine Learning Specialization @ 03:03]](https://www.youtube.com/watch?v=k0h8emRAAHE&t=183s)
>
> *One API call, 3,970 input / 254 output tokens, $0.0105.*

## What it does

- **Bilingual corpus.** 20 lectures (~3.8 hours) from three sources teaching
  the same four topics — Andrew Ng's *Machine Learning Specialization* in
  English, and Thân Quang Khoát's and Gà AI's lectures in Vietnamese
  ([corpus](docs/corpus.md)). Questions in either language find answers in
  either language.
- **Citations that can't be invented.** The model only ever cites numbered
  excerpt IDs. A guardrail drops citations to IDs it was never shown, and any
  claim left without one; titles, timestamps and links are built by code from
  the stored chunk.
- **"Not enough information" is a valid answer.** Questions outside the
  corpus are answered as such instead of being guessed at.
- **Never a blank error.** If the API fails (no credit, rate limit, timeout,
  malformed output), the user gets the retrieved passages with their links
  instead of an error.
- **Measured, not assumed.** A 50-question evaluation set, a one-command
  benchmark, a JSON trace with tokens and cost for every answer, and 230+
  mocked unit tests in CI.

## Results

Retrieval on the 45 questions that have an answer in the corpus
([full report](eval/results/retrieval.md), [questions](eval/questions.jsonl)).
A retrieved passage counts when it lands on the span of the video that holds
the answer; the answering step sees the top 5.

| Retrieval | Recall@5 | Hit@5 | MRR | Cross-language Recall@5 |
|---|---|---|---|---|
| **Dense (bge-m3) — default** | **79%** | **91%** | **0.74** | **100%** |
| Hybrid (dense + BM25-style keywords, RRF) | 73% | 87% | 0.73 | 60% |
| Keywords only | 64% | 78% | 0.68 | 0% |

*Recall@5: share of a question's answer spans found in the top 5. Hit@5: share
of questions with at least one in the top 5.*

| Question type | Questions | Dense Recall@5 |
|---|---|---|
| Within one video | 20 | 85% |
| Find the video | 7 | 100% |
| Cross-language (Vietnamese question, English lecture) | 5 | 100% |
| Compare two lectures | 7 | 55% |
| Synthesise across lectures | 6 | 45% |

**What this showed:**

- **Hybrid search lost to plain dense search, so dense became the default.**
  A Vietnamese question can only keyword-match Vietnamese lectures, and rank
  fusion lets a wrong passage found by *both* searches outrank the right one
  found only by dense. Down-weighting the keyword side didn't fix it. Hybrid
  stays in the code and in every benchmark run; the full analysis is in the
  [design doc](docs/design.md#4-retrieval).
- **Questions spanning several lectures are the weak spot (45–55%).** One
  retrieval pass tends to fill all five slots from a single lecture — asked
  how Ridge and LASSO differ, it returned five passages from the LASSO lecture
  and none from the Ridge one. That is the motivation for the next step: an
  agent that can search again, per lecture, when evidence is missing.

The question set (50 questions: 20 within-video, 7 find-the-video, 7 compare,
6 synthesis, 5 cross-language, 5 outside the corpus) was drafted from the
transcripts and is being hand-checked through
[a review page](eval/review.md) that links every answer span at the right
second. Answer-level scores (citation accuracy, correct refusals, an LLM
judge) are next.

## How it works

```mermaid
flowchart LR
    subgraph Ingest["Ingestion (once per video)"]
        Y[YouTube captions<br/>or Whisper] --> C[Clean + chunk<br/>~512 tokens]
        C --> E[bge-m3 vector +<br/>keyword vector]
        E --> Q[(Qdrant)]
        Y --> K[(SQLite catalog:<br/>title, channel, length)]
    end
    subgraph Answer["Answering (per question)"]
        A[Question] --> R[Retrieve top 5<br/>dense by default]
        R --> P[Numbered excerpts<br/>+ question]
        P --> L[Claude → JSON:<br/>answer parts citing IDs]
        L --> G[Guardrail: drop<br/>unknown IDs]
        G --> F["Render [title @ mm:ss]<br/>+ deep links"]
        L -. API failure .-> X[Show retrieved<br/>passages instead]
    end
    Q --> R
```

| Stage | Choice | Why |
|---|---|---|
| Transcripts | YouTube captions, Whisper fallback (≤ 15 min) | Captions are free; CPU Whisper on long videos takes hours |
| Chunks | ~512 tokens, 12% overlap | 256 split ideas, 1024 merged unrelated ones ([notebook](notebooks/chunk_size_comparison.ipynb)) |
| Embeddings | bge-m3, local | Free, strong on Vietnamese, matches meaning across languages |
| Vector store | Qdrant (dense + sparse vectors per chunk) | One store for every retrieval mode; deploys as-is to Qdrant Cloud |
| LLM | Claude, structured JSON output, low effort | The schema forces citable parts; ~$0.01 per answer |

More in the [design doc](docs/design.md); scope and requirements in the
[SRS](docs/srs.md) (Vietnamese).

## What didn't work

- **Hybrid retrieval** — see Results above. Expected to help with names and
  jargon; on this bilingual, auto-captioned corpus it hurt.
- **Auto-captions have no usable pauses.** YouTube's auto captions overlap
  each line with the next (404 of 407 line pairs in one video), so splitting
  sentences at silences never fires. Without a 30-second cap, a 13-minute
  lecture became one "sentence", one chunk, and every citation pointed to
  00:00.
- **Speech recognition mangles jargon.** Two of the Vietnamese lectures came
  back with "OLS" as "aurelie Square" and "Ridge" as "hồi virus" — fatal for
  keyword search, survivable for dense search. Whisper on code-switched
  Vietnamese–English speech did the same ("Gini" → "genie", "pipeline" →
  "next line"); priming it with a term list fixed short frequent words only.
- **YouTube rate-limits caption downloads.** Checking captions for ~20 videos
  in a row got the IP blocked for two days. Batch ingestion now pauses between
  videos, stops at the first block, and skips videos already indexed, so
  re-running the same command only fetches what's missing.

## Status

| | |
|---|---|
| ✅ Done | Ingestion of the 20-lecture corpus, retrieval (dense / keyword / hybrid), answering with guarded citations, fallback when the LLM fails, per-answer tracing, 50-question eval set, retrieval benchmark, CI |
| 🚧 Next | Answer-level evaluation; an agent with four tools (search, list videos, read a segment, video summary) compared against this baseline on the same questions |
| 📋 Planned | FastAPI + Streamlit UI and a public demo on Hugging Face Spaces |

## Quick start

Requires Python 3.11, [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync
cp .env.example .env            # then paste your ANTHROPIC_API_KEY into .env

# Qdrant on localhost:6333
docker run -d --name qdrant -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant

# Ingest videos (pauses between videos; skips ones already indexed)
uv run python -m src.youtube_rag.retrieval.vectorstore ingest "https://youtu.be/k0h8emRAAHE"

# Ask a question (writes one trace line to data/traces.jsonl)
uv run python -m src.youtube_rag.generation.rag "What happens if the learning rate is too large?"

# Total spend so far, from the traces
uv run python -m src.youtube_rag.generation.trace

# Retrieval benchmark ($0, no LLM call) and tests
uv run python -m eval.run_eval
uv run pytest tests/
```

The full corpus is listed in [docs/corpus.md](docs/corpus.md). The first run
downloads bge-m3 (~2 GB).

## Corpus and credits

Lectures by **Andrew Ng** (DeepLearning.AI, *Machine Learning Specialization*),
**Thân Quang Khoát** (SoICT, Hanoi University of Science and Technology,
*Tự học Machine Learning*) and **Gà AI** (*Tự học Machine Learning cơ bản*).
This is a non-commercial study project: it stores transcripts, shows short
excerpts, and links every citation back to the original video. All rights to
the lectures belong to their authors.
