"""Central settings — every tuneable lives here, nowhere else.

Load order: defaults below → .env file → environment variables.
All names map 1-to-1 to env vars (uppercase).

Review notes addressed:
  - LLM pinned to claude-sonnet-5 (not left as "Anthropic API")
  - whisper_max_minutes=15 hard cap to keep CPU inference sane
  - openai_cost_cap_usd stops runaway spend if you switch to text-embedding-3-small
  - reranker is opt-in (use_reranker=False by default; add it in Week 4 Day 3)
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── LLM ───────────────────────────────────────────────────────────────────
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-5"   # pinned — change only intentionally
    llm_effort: str = "low"              # thinking is billed as output; low keeps it short
    # A cap, not a target: thinking counts against it too, and hitting it
    # truncates the JSON answer (→ retry → extractive). Billing is for tokens used.
    llm_max_tokens: int = 8000
    llm_timeout_s: float = 30.0          # per attempt
    llm_max_retries: int = 2             # SDK retries 429 / 5xx / connection errors
    # USD per million tokens for llm_model — used for cost_usd in traces (NFR-03).
    llm_price_input_per_mtok: float = 2.0
    llm_price_output_per_mtok: float = 10.0

    # ── Embeddings ────────────────────────────────────────────────────────────
    # Default: bge-m3 runs locally, free, multilingual (good for Vietnamese).
    # Switch: set EMBEDDING_PROVIDER=openai in .env to use text-embedding-3-small.
    embedding_provider: str = "local"
    embedding_model: str = "BAAI/bge-m3"
    embedding_batch_size: int = 64

    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    openai_cost_cap_usd: float = 1.0    # raise ValueError and stop if exceeded

    # ── Whisper ───────────────────────────────────────────────────────────────
    # CPU inference is ~10-20× real-time for "small".  15-min cap = ~5-10 min wait.
    # Anything longer: ask the user to upload captions manually.
    whisper_model_size: str = "small"   # "medium" for better accuracy, slower
    whisper_max_minutes: float = 15.0

    # ── YouTube ───────────────────────────────────────────────────────────────
    # Pause between videos in a batch ingest. Fetching captions back to back got
    # this machine's IP blocked for ~2 days (2026-10-26); each video costs ~3
    # requests (caption list, caption file, metadata).
    youtube_request_delay_s: float = 10.0

    # ── Qdrant ────────────────────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "youtube_rag"

    # ── Catalog ───────────────────────────────────────────────────────────────
    # One SQLite row per video (title, channel, duration, language). data/ is gitignored.
    catalog_path: str = "data/catalog.sqlite"

    # ── Traces ────────────────────────────────────────────────────────────────
    # One JSON line per answered question (FR-17): config, steps, tokens, cost,
    # answer. Feeds cost tracking (NFR-03) and reproducibility (NFR-04).
    trace_path: str = "data/traces.jsonl"
    trace_enabled: bool = True

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_size_tokens: int = 512
    chunk_overlap_pct: float = 0.12      # 12 % of chunk_size_tokens

    # ── Retrieval ─────────────────────────────────────────────────────────────
    # "dense" (bge-m3) | "sparse" (BM25-style keywords) | "hybrid" (both, fused by RRF).
    # Dense is the default because it won the retrieval eval (eval/results/retrieval.md,
    # 2026-11-08): Recall@5 79% vs hybrid 73% vs sparse 64%. Keyword matching can't
    # cross languages and trips on auto-caption errors, and RRF lets chunks found by
    # both arms outrank the right chunk found only by dense (decision 20).
    retrieval_mode: str = "dense"
    # Hybrid = dense (bge-m3) + sparse (BM25-style), merged by rank with RRF.
    dense_top_k: int = 50                # candidates from each arm before fusion
    sparse_top_k: int = 50
    rrf_k: int = 60                      # RRF constant: score = Σ 1 / (rrf_k + rank)
    bm25_k1: float = 1.2                 # term-frequency saturation in sparse vectors

    # Reranker is OFF by default.  Enable in Week 4 Day 3 once RRF works.
    use_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 5                # final chunks sent to LLM


settings = Settings()
