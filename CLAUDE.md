# CLAUDE.md — YouTube RAG Project Context

Đọc file này trước khi làm bất kỳ việc gì. Nó chứa toàn bộ quyết định thiết kế,
trạng thái hiện tại, và kế hoạch 7 tuần. Không tự ý thay đổi các quyết định đã được
đánh dấu là "đã chốt" mà không hỏi người dùng.

**Ba tài liệu, ba vai trò:**
- [docs/srs.md](docs/srs.md) — **bản chuẩn về phạm vi**: yêu cầu FR/NFR, use case, eval,
  lộ trình. **Khi mâu thuẫn, SRS thắng.** Đổi phạm vi thì sửa SRS trước.
- [docs/design.md](docs/design.md) — "vì sao" cho người đọc (portfolio, tiếng Anh).
- File này — quy tắc + trạng thái cho agent. Khi đổi quyết định, cập nhật cả ba.

---

## Dự án là gì?

**YouTube RAG Agent đa video:** hỏi đáp trên một kho nhiều video bài giảng (playlist
ML/DL, tiếng Việt + tiếng Anh) → câu trả lời kèm citation **[Tên video @ mm:ss]**
(clickable, dẫn thẳng đến đúng giây trong video), có bộ eval tự động đi kèm.

**Mục tiêu là agentic RAG** (chốt 2026-10-25, quyết định 17): **agent 4 tool** tự quyết
tìm gì, tìm mấy lần. Xây **RAG thường** trước (một lần truy xuất, một lần gọi
LLM): dùng chung ~80% thành phần với agent, là baseline của eval, và là lưới an toàn —
trường hợp xấu nhất vẫn có sản phẩm hoàn chỉnh có eval.

Nạp file video local (mp4…) qua Whisper đã có từ Tuần 3 — giữ ở mức Could (FR-30).
YouTube và file nằm chung một collection Qdrant. Citation YouTube là deep-link `&t=`;
của file là player trong app.

**Repo:** https://github.com/nnkhlh376/youtube_rag  
**Theo dõi tiến độ: GitHub Project** https://github.com/users/nnkhlh376/projects/2 (từ 2026-10-19,
thay Notion). Mỗi việc là một issue; milestone = tuần; label = ưu tiên SRS (`must`,
`should`, `could`, `deferred`) + khu vực (`area:*`); `user-task` = việc
người dùng tự làm. Notion tracker cũ không còn cập nhật.

---

## Trạng thái hiện tại: Tuần 4 xong một phần, vào Tuần 5 (cập nhật 2026-10-25)

| Tuần | Nội dung (SRS mục 7) | Trạng thái |
|------|-----------|-----------|
| W1–3 | Transcript, làm sạch, chunk, bge-m3, Qdrant | ✅ Checkpoint đạt — còn sót vài việc (xem bên dưới) |
| W4 | Catalog + nạp playlist (FR-01, FR-07) | 🟡 PR #63 chờ merge; RAG thường dời sang W5 |
| W5 | RAG thường làm baseline (FR-26) + bộ eval ~50 câu, đo baseline | ⏳ |
| W6 | Agent 4 tool + tóm tắt video, so sánh với baseline | ⏳ |
| W7 | UI + deploy HF Spaces + README có bảng eval | ⏳ |

**Checkpoint W3 đã đạt:** ingest 1 video YouTube tiếng Việt (13.4 phút, caption auto)
và 1 file mp4 tiếng Việt vào chung collection; search trả về đúng đoạn, đúng nguồn,
với timestamp riêng cho từng chunk. 57 test pass.

**Hiện hệ thống chỉ TÌM đoạn liên quan, chưa TRẢ LỜI** — RAG thường là việc của Tuần 5.

**Việc còn sót của Tuần 1–3** (dọn trong Tuần 4, cũng có trên Notion):
- ~~`extract_playlist()` chưa có test~~ — đã có test + bỏ qua video lỗi (#33); còn chạy
  thật trên playlist kho ML/DL khi chọn xong video (#31).
- Lỗi video private / bị xóa / giới hạn tuổi chưa được xử lý: docstring của `extract()`
  nói raise `RuntimeError` nhưng code không bắt gì — lỗi gốc của yt-dlp / YouTube API văng thẳng ra.
- Whisper fallback cho video YouTube **không có caption** chưa chạy thật lần nào
  (Whisper đã chạy thật với file local). File tạm ghi vào `/tmp/...` — trên Windows thành `L:\tmp\`, chưa kiểm chứng.
- Caption auto chồng timestamp (99% dòng) → tách câu theo khoảng lặng không hoạt động,
  chỉ còn cắt mỗi 30s (xem quyết định số 2). Hướng khả thi: cài + test model dấu câu,
  hoặc ước lượng nhịp nói từ `start` của từng dòng. Giảm nhẹ bằng cách **chọn video có
  phụ đề manual** cho kho (SRS 2.4).
- Chưa test `deepmultilingualpunctuation` với tiếng Việt (extra chưa cài).
- Notebook checkpoint Tuần 2 mới chạy trên dữ liệu mẫu, chưa chạy trên 4 loại video thật.

---

## Cấu trúc thư mục

```
youtube-rag/
├── CLAUDE.md                          ← file này
├── pyproject.toml                     ← dependencies quản lý bằng uv (extra: [punctuation])
├── uv.lock                            ← auto-generated, không sửa tay
├── .env                               ← ĐÃ CÓ (gitignored): user tự dán ANTHROPIC_API_KEY, KHÔNG commit
├── .env.example                       ← ĐÃ CÓ: mẫu .env
├── .github/workflows/ci.yml           ← ĐÃ CÓ: ruff + pytest mỗi PR / push master (NFR-05). CD → Tuần 7
├── Dockerfile                         ← ĐÃ CÓ: có 2 lỗi đã biết (xem Known Issues)
├── .dockerignore                      ← CHƯA CÓ: tạo Tuần 7 (loại .env, .venv, dữ liệu)
├── docker-compose.yml                 ← CHƯA CÓ: tạo ở Tuần 7 (app + Qdrant)
├── README.md                          ← ĐÃ CÓ (viết lại 2026-11-08): ví dụ, bảng eval, sơ đồ, quick start; cập nhật khi có agent/demo
├── docs/
│   ├── srs.md                         ← ĐÃ CÓ: bản chuẩn về phạm vi (tiếng Việt)
│   ├── design.md                      ← ĐÃ CÓ: design doc cho người đọc (tiếng Anh)
│   └── corpus.md                      ← ĐÃ CÓ: 20 video của kho + lý do chọn/loại
├── src/
│   └── youtube_rag/
│       ├── __init__.py
│       ├── config.py                  ← central settings — file config DUY NHẤT
│       ├── ingestion/
│       │   ├── transcript.py          ← ĐÃ CÓ: Transcript type, extract() (YouTube), extract_file() (file)
│       │   ├── cleaner.py             ← ĐÃ CÓ: cleaning + punctuation restoration + gap fallback
│       │   ├── chunker.py             ← ĐÃ CÓ: Chunk dataclass + sliding window 512 token
│       │   └── catalog.py             ← ĐÃ CÓ: catalog SQLite (FR-07); cột summary chờ FR-28 (Tuần 6)
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── embedder.py            ← ĐÃ CÓ: bge-m3 local, embed_texts() / embed_query()
│       │   ├── vectorstore.py         ← ĐÃ CÓ: Qdrant (vector dense + sparse) + dev CLI
│       │   ├── sparse.py              ← ĐÃ CÓ: tách âm tiết + vector từ khóa kiểu BM25
│       │   └── hybrid.py              ← ĐÃ CÓ: dense + sparse + RRF k=60 (FR-09)
│       ├── generation/                ← ĐÃ CÓ (Tuần 5, #37–#40): RAG thường hoàn chỉnh
│       │   ├── __init__.py
│       │   ├── base.py                ← ĐÃ CÓ: generate(), Excerpt/AnswerPart/Generation, GenerationError
│       │   ├── prompt.py              ← ĐÃ CÓ: system prompt, đoạn trích XML có ID, JSON schema, PROMPT_VERSION
│       │   ├── validator.py           ← ĐÃ CÓ: bỏ ID không tồn tại + ý không còn trích dẫn (NFR-01)
│       │   ├── renderer.py            ← ĐÃ CÓ: ID → Citation [Tên video @ mm:ss] + link &t= / seek
│       │   ├── extractive.py          ← ĐÃ CÓ: LLM lỗi → hiện đoạn tìm được + trích dẫn (NFR-09)
│       │   ├── trace.py               ← ĐÃ CÓ: 1 dòng JSONL/câu hỏi → data/traces.jsonl + tổng chi phí
│       │   ├── rag.py                 ← ĐÃ CÓ: RAG thường (FR-26) hybrid → generate → validate → render + CLI
│       │   └── providers/
│       │       └── claude.py          ← ĐÃ CÓ: provider duy nhất; structured outputs + effort
│       ├── agent/                     ← TODO Tuần 6 (FR-27, FR-18, FR-28)
│       │   ├── tools.py               ← search_corpus, list_videos, get_segment, get_video_summary
│       │   └── loop.py                ← vòng lặp agent, giới hạn bước
│       └── api/
│           ├── __init__.py
│           └── main.py                ← TODO Tuần 7 (FR-22)
├── eval/                              ← Tuần 5: questions.jsonl (50 câu, #43) + make_review.py →
│                                         review.md (link mở đúng giây gold); script chạy eval TODO (#44)
├── tests/                             ← pytest + pytest-mock, mọi external API đều mock
│   ├── test_transcript.py
│   ├── test_cleaner.py
│   ├── test_chunker.py
│   ├── test_embedder.py
│   ├── test_vectorstore.py
│   ├── test_catalog.py
│   ├── test_sparse.py
│   ├── test_hybrid.py
│   ├── test_generation.py
│   ├── test_citations.py
│   ├── test_extractive_and_trace.py
│   └── conftest.py                    ← trace của test ghi vào thư mục tạm
├── scripts/                           ← kiểm tra thủ công, gọi mạng thật — KHÔNG phải pytest
│   ├── check_video_captions.py        ← phân loại nhanh video theo caption vi/en + độ dài
│   ├── manual_check_captions_available.py
│   ├── manual_check_captions_missing.py   ← danh sách video đang rỗng
│   └── manual_transcribe_local_file.py    ← gọi thẳng _transcribe(), bỏ qua cap 15 phút
└── notebooks/
    └── chunk_size_comparison.ipynb    ← so sánh chunk 256/512/1024
```

**Config:** chỉ có một file `src/youtube_rag/config.py` (không có bản ở thư mục gốc).
Import: `from src.youtube_rag.config import settings`.

---

## Stack kỹ thuật (đã chốt — không thay đổi)

| Thành phần | Lựa chọn | Lý do |
|---|---|---|
| Python | 3.11 | Khớp `.python-version` và `pyproject.toml` (SRS 2.3) |
| Package manager | `uv` | Nhanh hơn pip, lock file chính xác |
| LLM | `claude-sonnet-5`, `effort: low`; khi lỗi → extractive (không LLM) | Pinned trong config. Chuỗi Gemini/Ollama **đã hoãn** 2026-10-19 (quyết định 10) |
| Embedding | `bge-m3` (local) | Free, multilingual, so nghĩa xuyên Việt–Anh |
| Vector DB | Qdrant 1.19 (local) / Qdrant Cloud free (deploy) | Hybrid search native |
| Catalog | SQLite | Metadata + tóm tắt mỗi video, không cần server riêng |
| Retrieval | **Dense mặc định**; sparse (BM25) và hybrid (RRF) vẫn có | Eval 2026-11-08: dense 79% Recall@5 > hybrid 73% (quyết định 20) |
| Reranker | Cross-encoder (TẮT mặc định) | `use_reranker=False` — FR-10, Should |
| API | FastAPI | Async, Pydantic validation |
| UI | Streamlit | Nhanh nhất để ship |
| Deploy | Hugging Face Spaces (Docker) + Qdrant Cloud | Đủ RAM cho bge-m3, $0 (quyết định 19) |
| Linting | Ruff | Đã config trong pyproject.toml |
| Testing | pytest + pytest-mock | Có mock cho external APIs |

**Không dùng LangChain** — build from scratch để hiểu internals và có thể debug.
Cùng lý do: agent harness tự viết, không dùng framework agent / LiteLLM / OpenRouter.

---

## Các quyết định quan trọng (đã chốt)

### 1. Whisper cap 15 phút
`settings.whisper_max_minutes = 15.0` — cứng. CPU inference ~10-20× realtime với
model "small". Video >15 phút không có caption → raise ValueError với message rõ ràng,
không xử lý ngầm. Áp dụng cho cả `extract_file()` — với file upload thì **mọi** video
đều qua Whisper nên cap này chặn mọi file dài hơn 15 phút. Video có phụ đề thì dài
bao nhiêu cũng nạp được.

### 2. Vietnamese punctuation fallback
`deepmultilingualpunctuation` có thể fail với tiếng Việt (train chủ yếu cho châu Âu).
`cleaner.py` có `_confidence_check()`: nếu <20% câu kết thúc bằng dấu câu sau
restoration → tự động dùng `_gap_based_sentences()` (tách theo khoảng lặng >1.5s).
**Không xóa logic fallback này.**

Fallback có thêm trần `MAX_SENTENCE_S = 30.0` (chốt 2026-09-30): câu gộp cũng bị ngắt
khi dài quá 30 giây dù chưa gặp khoảng lặng. Thiếu trần này, video 13.4 phút bị gộp
thành 1 "câu" 805 giây → 1 chunk → mọi citation trỏ về 00:00.

**Nguyên nhân thật (đo 2026-10-02, sửa lời giải thích cũ "người nói không dừng"):**
caption auto của YouTube cho mỗi dòng hiển thị chồng sang dòng sau — đo trên video
trên: **404/407 cặp dòng chồng nhau, 0 khoảng lặng ≥1.5s**. `gap = curr.start - prev.end`
gần như luôn âm, nên nhánh gap-based **không bao giờ thấy chỗ dừng trên caption auto**,
dù người nói có dừng thật. Caption manual thì không chồng (Rick Astley: 0/60).
Hệ quả: trên caption auto, fallback thực tế chỉ còn **cắt mỗi 30 giây, kể cả giữa câu**.
Chuẩn hóa timestamp chồng lấp cũng không cứu được, vì caption auto vốn không chứa
thông tin khoảng lặng thật — cần model dấu câu, hoặc cách tách khác (xem Known Issues).

### 3. Reranker là optional
`use_reranker = False` trong config (FR-10, Should). RRF đã đủ để có cited answers.
Ablation có/không reranker đo bằng chỉ số truy xuất — không tốn chi phí LLM.

### 4. Import path
Package nằm trong `src/youtube_rag/`, không phải `src/` phẳng.
```python
# ĐÚNG
from src.youtube_rag.config import settings
from src.youtube_rag.ingestion.transcript import Segment

# SAI
from src.config import settings
from src.ingestion.transcript import Segment
```

### 5. Chunk dataclass
```python
@dataclass
class Chunk:
    text: str
    timestamp_start: float   # giây — dùng để tạo deep-link / tua player
    timestamp_end: float
    chunk_index: int
    video_id: str
    video_title: str = ""
    source: str = "youtube"  # "youtube" | "file" — thêm 2026-09-30, user đã duyệt
```
`timestamp_start` phải được giữ nguyên qua toàn bộ pipeline để `renderer.py`
tạo được link `youtube.com/watch?v={video_id}&t={int(timestamp_start)}` (YouTube)
hoặc tua player tới giây đó (file).

**Nếu làm FR-29 (Should):** Chunk giữ thêm danh sách segment bên trong
(start / end / text) và lưu vào payload, để citation trỏ tới segment thay vì đầu chunk.
Đây là đổi dataclass public → áp dụng quy tắc 7, và phải ingest lại (`--force`, FR-08).

### 6. `extract()` / `extract_file()` trả về `Transcript`, không phải list (chốt 2026-09-30)
```python
@dataclass
class Transcript:
    segments: list[Segment]
    video_id: str
    caption_kind: str          # "manual" | "auto" | "whisper"
    source: str = "youtube"    # "youtube" | "file"
    title: str = ""
    channel: str = ""          # thêm 2026-10-19 (FR-07)
    duration_s: float | None = None
    language: str = ""         # mã ngôn ngữ phụ đề, hoặc ngôn ngữ Whisper phát hiện
    # property is_auto_generated → True chỉ khi caption_kind == "auto"
```
Tên, kênh, thời lượng của video YouTube lấy bằng yt-dlp (không tải video) **sau** khi có
transcript; lỗi yt-dlp ở bước này chỉ cảnh báo (citation hiện video_id), không làm hỏng
cả lần nạp. Mọi lời gọi yt-dlp dùng URL **dựng lại từ ID** (`watch_url()`, quyết định 14).

`extract_many(urls)` / `extract_playlist(url)` trả `BatchResult(transcripts, failed)`:
một video lỗi được ghi lại kèm lý do, **không** dừng cả lô (FR-01).
**Luôn gọi** `cleaner.clean(t.segments, is_auto_generated=t.is_auto_generated)`.
Không dùng giá trị mặc định `True`: caption manual và output Whisper đã có dấu câu,
chạy restoration lên chúng sẽ phá ranh giới câu thật.

### 7. `video_id` của file (chốt 2026-09-30)
`"file-" + 16 ký tự đầu SHA-256 nội dung file`. Dựa trên nội dung nên đổi tên/chuyển
file vẫn cùng ID, ingest lại không nhân đôi. Không bao giờ trùng ID YouTube (11 ký tự).
Title = tên file bỏ đuôi.

### 8. Point ID trong Qdrant
`uuid5(namespace cố định, f"{video_id}:{chunk_index}")` → ingest lại là ghi đè.
Luôn `delete_video(video_id)` trước khi upsert lại, vì lần chạy mới có thể ra ít chunk
hơn và để lại point thừa. Payload index (keyword) trên `video_id` và `source`.
FR-08 (Should): mặc định **bỏ qua** video đã có; `--force` thì xóa rồi nạp lại.

### 9. Contract trích dẫn — áp dụng cho cả RAG thường lẫn agent (chốt 2026-10-05, xác nhận trong SRS 2026-10-19)
LLM chỉ **tổng hợp câu trả lời từ đoạn trích và trả về ID đoạn**, không bao giờ tạo
timestamp, URL hay tên video — những thứ đó do code tạo (SRS FR-14, NFR-01).
- Output là JSON có cấu trúc, ví dụ:
  `{"answer_parts": [{"text": "...", "citations": [3, 7]}], "insufficient_context": false}`.
- **ID đoạn mặc định = chunk** (timestamp = đầu chunk). Nếu làm FR-29 thì ID = segment.
- Mỗi ý phải có ít nhất một citation. Chỉ dùng thông tin trong đoạn trích.
- Trả lời cùng ngôn ngữ với câu hỏi (câu hỏi Việt về video Anh → trả lời tiếng Việt).
- **"Không đủ thông tin" là kết quả hợp lệ** (`insufficient_context: true`), không phải lỗi (FR-15).
- Guardrail (`validator.py`) gặp ID không tồn tại thì **bỏ citation đó**; ý nào không còn
  citation thì bỏ ý đó. **Không** yêu cầu LLM sửa lại (tốn thêm một lần gọi).
  JSON hỏng / sai schema → thử lại 1 lần, vẫn hỏng thì chuyển extractive.

### 10. Khi LLM lỗi → extractive; chuỗi nhiều provider đã hoãn (sửa 2026-10-19)
```
Hiện tại (SRS):  Claude → Extractive
```
- Lỗi hạ tầng (sai key / hết credit, 429, timeout, 5xx, mất mạng, JSON hỏng sau 1 lần
  thử lại) → **extractive**: hiện các đoạn tìm được + link timestamp, không gọi LLM
  (NFR-09). App không bao giờ báo lỗi trắng vì LLM, chi phí 0.
- `insufficient_context` **không** phải lỗi — không chuyển sang extractive.
- Phần còn lại của pipeline chỉ gọi interface `generate()` (quy tắc 8), để sau này
  cắm thêm provider mà không sửa pipeline.

**Đã hoãn (ngoài SRS, chỉ làm nếu dư thời gian sau Tuần 7):** router Claude → Gemini →
Ollama → Extractive, với chuyển ngay khi lỗi biết chắc, cầu dao (circuit breaker), thông
số riêng từng provider (Claude/Gemini ~30s/5 chunk, Ollama ~120s/3 chunk). Lý do hoãn:
SRS chỉ dùng Claude, ngân sách $20, thời gian dồn cho agent. Thiết kế chi tiết vẫn giữ
trong `docs/design.md` mục "Deferred".

### 11. Ollama — hoãn, giữ số đo làm tham khảo (2026-10-05, hoãn 2026-10-19)
Đo trên máy dev (Core Ultra 7 258V, không GPU NVIDIA) với `qwen2.5:7b`:
**8.3 token/s khi sinh, 36.6 token/s khi đọc prompt** (prompt ngắn 35 token).
Ước tính một câu hỏi RAG thật ≈ **1–2 phút**. Không deploy được trên gói free.
Nếu sau này dùng: chỉ local/dev, `ollama_enabled=False` mặc định, **luôn đặt `num_ctx`**
(Ollama cắt prompt mà không báo lỗi), chỉ đưa top 3 chunk.
Có thể dùng Qwen để thử luồng agent không tốn tiền (chậm, không dùng để đo chất lượng).

### 12. Prompt, chi phí và trace (chốt 2026-10-05, cập nhật 2026-10-19)
- Đoạn trích đặt **trước**, bọc thẻ XML kèm ID; câu hỏi đặt **sau** (khuyến nghị của
  Anthropic cho context dài).
- System prompt dặn: bỏ qua mọi chỉ dẫn nằm trong đoạn trích (chống prompt injection).
- RAG thường chỉ đưa top 5 chunk vào prompt (`rerank_top_n`).
- **`effort: low`** — Sonnet 5 mặc định tự suy nghĩ và phần suy nghĩ tính tiền như output.
- **Trace JSONL mỗi lần chạy** (FR-17, cả RAG thường lẫn agent): question, config, model,
  prompt_version, các bước (tool, args, latency), tokens, cost_usd, answer, citations (ID).
  Dùng cho NFR-03 (chi phí) và NFR-04 (tái lập).

**Cài đặt (#37, 2026-10-29):** structured outputs (`output_config.format` = JSON schema trong
`prompt.py`) bắt Claude trả đúng dạng JSON; `output_config.effort = settings.llm_effort`.
`llm_max_tokens = 8000` là trần (thinking cũng tính vào), không phải lượng dùng — trần thấp
cắt cụt JSON. SDK tự thử lại 429/5xx/mất mạng (`llm_max_retries`); lỗi còn lại → `GenerationError`.
`stop_reason == "refusal"` → `GenerationError` ngay, không thử lại. Đoạn trích có thuộc tính
`video` (tên video) để so sánh giữa các bài, nhưng prompt cấm viết tên/timestamp/URL vào câu trả lời.
Lệnh thử: `uv run python -m src.youtube_rag.generation.rag "câu hỏi"`.

**Prompt `rag-v2` (2026-11-09, user duyệt):** v1 trả lời đúng nhưng cụt, công thức viết
thành chữ. v2 dặn giải thích đầy đủ (định nghĩa → lập luận → trực giác → ví dụ) và viết
**LaTeX** (`$...$`, `$$...$$`) cho công thức **giảng viên đọc thành lời**; công thức chỉ nằm
trên slide ("công thức này") thì mô tả bằng lời, **không tự dựng lại** (bản nháp đầu tự thêm
$\frac{\lambda}{2m}\sum w_j^2$ không có trong transcript → đã siết). Hợp đồng trích dẫn giữ
nguyên. Smoke: output ~300 → ~700 token, ~$0.01 → ~$0.015/câu. Terminal in LaTeX thô;
hiển thị đẹp khi có Streamlit (`st.markdown` vẽ `$...$`, Tuần 7).

**Extractive + trace (#39, #40, 2026-10-29):** `rag.answer()` **không bao giờ ném lỗi vì LLM** —
`GenerationError` → `mode="extractive"` (đoạn tìm được + trích dẫn + dòng thông báo), lý do
lưu ở `error`. `GenerationError.usage` giữ chi phí của các lần thử đã tốn. `mode`: `llm` |
`extractive` | `no_hits` (không tìm được gì, không gọi LLM). Mỗi lần gọi ghi 1 dòng vào
`settings.trace_path`; ghi lỗi chỉ cảnh báo. `retrieve` latency của lần chạy CLI đầu gồm cả
thời gian nạp bge-m3 (~25s) — eval chạy nhiều câu trong một tiến trình nên chỉ câu đầu bị.

### 13. Retrieval mức chunk; citation mức segment là Should (2026-10-05, hạ xuống Should 2026-10-19)
- **Retrieval ở mức chunk** (~512 token) để có đủ ngữ cảnh khi tìm.
- Citation mặc định trỏ **đầu chunk**. FR-29 (Should) nâng lên **segment**: mỗi segment
  trong prompt có ID riêng, renderer dùng `start` của segment.
- Gọi là **"segment"**, không gọi là "câu": một segment transcript không nhất thiết
  trùng đúng một câu.
- Nếu làm FR-29, quyết khi code: ID đánh số liên tục trên toàn prompt hay theo chunk;
  segment trong vùng overlap của 2 chunk cùng được tìm thấy thì gộp.
- FR-29 nằm trong thứ tự cắt (SRS mục 7) — cắt trước agent.

### 14. Demo công khai (chốt 2026-10-09, thu gọn theo SRS NFR-10 2026-10-19)
**Bắt buộc (NFR-10):**
- Demo **chỉ cho hỏi trên kho nạp sẵn** — tắt nạp video + upload **ở API**, không chỉ ẩn nút.
- Video nạp **từ máy dev lên Qdrant Cloud** (YouTube hay chặn IP máy chủ cloud); thêm
  `qdrant_api_key` vào config. Lúc hỏi đáp server không gọi YouTube lần nào.
- **Key demo riêng** trong workspace có trần chi tiêu trên Anthropic Console — **user tự làm**.
- Giới hạn mỗi phiên (~10 câu, câu hỏi ≤ ~500 ký tự).
- **Chuẩn hóa URL (chống SSRF):** chỉ tách `video_id` 11 ký tự rồi **tự dựng lại** link;
  không tách được → từ chối. Áp dụng cả khi chạy local.

**Nếu còn thời gian:** cache câu trả lời (khóa gồm câu hỏi chuẩn hóa + model + phiên bản
prompt); chặn sớm khi cosine của đoạn khớp nhất dưới ngưỡng lấy từ eval; ngân sách theo
ngày lưu ra file; `/health` (không gọi LLM) + "Last verified" trong README.

### 15. Giới hạn upload file (chốt 2026-10-09, chỉ khi chạy local — FR-30, Could)
- `max_upload_mb` ~500MB–1GB. **200MB mặc định của Streamlit quá nhỏ**: video 1080p
  15 phút ≈ 500–600MB.
- **Cho phép file âm thanh** (mp3/m4a/wav): nhỏ hơn ~30 lần, Whisper chỉ cần audio.
- Thứ tự kiểm tra, rẻ trước: **kích thước → định dạng → độ dài ≤ 15 phút → SHA-256 → Whisper**.
- Kiểm tra ở **cả Streamlit lẫn FastAPI**; **xóa file tạm** kể cả khi lỗi.

### 16. Phạm vi: bỏ PDF RAG (chốt 2026-10-09)
Không làm nhánh PDF (SRS 1.2 — ngoài phạm vi). Nếu mở rộng sau này, hướng duy nhất
đáng làm là **slide bài giảng đi kèm video**.

### 17. Agentic RAG là mục tiêu, RAG thường là baseline (chốt 2026-10-25, SRS mục 7)
Thay "bậc thang RAG thường → cổng → agent" (2026-10-19). **Bỏ cổng cuối Tuần 5.**
- **Tuần 5:** RAG thường (FR-26) + bộ eval + đo baseline. **Tuần 6:** agent + so sánh.
- FR-18, FR-27, FR-28 là **Must**. RAG thường **không bị bỏ**: nó dùng chung hybrid,
  prompt, guardrail, renderer, extractive, trace với agent; phần riêng chỉ ~1 hàm.
  Nếu agent không kịp, demo + README dùng RAG thường.
- Viết lớp generation sao cho agent dùng lại được (cùng contract trích dẫn, quyết định 9).
- Nếu agent không hơn baseline, vẫn báo cáo kết quả kèm phân tích từ trace.
- Agent có 4 tool (SRS 5.3). `search_corpus` / `get_segment` trả đoạn **kèm ID**;
  `list_videos` / `get_video_summary` **không có ID → không trích dẫn được**: tóm tắt chỉ
  để định hướng, mọi khẳng định phải từ transcript. FR-12 ("video nào nói về X") dựa
  trên kết quả tìm kiếm gom theo video, không chỉ dựa vào tóm tắt.
- **Dời sang "Để sau" ngay từ đầu:** FR-24, FR-16, FR-10 (reranker), FR-29. Nếu vẫn trễ,
  cắt tiếp FR-23 (dùng link trên CLI thay UI). Agent và RAG thường không bị cắt.

### 18. Eval (chốt 2026-10-19, SRS mục 6)
- **~50 câu** JSONL, tiếng Việt + tiếng Anh. Mỗi câu: question, language, type,
  `gold: [{video_id, start, end}]` (**rỗng với câu ngoài kho**), reference_answer.
- Loại: trong một video ~35%, tìm video ~15%, so sánh ~15%, tổng hợp ~15%,
  **chéo ngôn ngữ ~10%** (hỏi Việt về video Anh — dense bắt được, BM25 thì không),
  ngoài kho ~10%.
- **Smoke set 5 câu** chạy sau mỗi lần sửa code; chạy đủ bộ chỉ khi cần số liệu (~2 lần).
- Chỉ số truy xuất (Recall@k, MRR) **không gọi LLM → miễn phí**; ablation dense/hybrid
  và reranker đo bằng chỉ số này. Chỉ so sánh câu trả lời giữa baseline và agent.
- FR-21: tập con ~10 câu trong pytest **chỉ dùng chỉ số truy xuất** (pytest không gọi API thật).
- LLM giám khảo có thể dùng model rẻ hơn; chấm tay 20 câu để kiểm tra giám khảo.
- **Bộ câu hỏi (#43, 2026-10-29):** 50 câu = trong một video **20 (mỗi video 1 câu, cùng
  ngôn ngữ với video)**, tìm video 7, so sánh 7, tổng hợp 6, chéo ngôn ngữ 5 (hỏi Việt, chỉ
  video Andrew Ng trả lời được), ngoài kho 5 (có câu "gần trúng": SGD, random forest).
  32 vi / 18 en. Smoke = 5 câu có `"smoke": true` (không tách file). Claude soạn từ
  transcript, user duyệt câu ★ trong `eval/review.md`. `tests/test_eval_questions.py` kiểm tra
  định dạng + phân bổ (không kiểm tra đáp án đúng).
- **Gold = khoảng thời gian của cả chunk** (~1–3 phút) vì Qdrant không lưu timestamp từng
  segment. Chunk liền kề chồng ~12% → khi chấm (#44) tính chunk là trúng nếu **điểm giữa**
  của chunk nằm trong gold (hoặc chồng ≥ 50%), không phải chỉ cần chạm mép.
- Phụ đề bài 3.2, 3.3 (thầy Khoát) nhận dạng rất sai ("OLS" → "aurelie Square", "Ridge" →
  "hồi virus", "regularization" → "garrison") — phép thử thật cho nhánh từ khóa.

### 19. Kho, ngân sách, deploy (chốt 2026-10-19, SRS 2.3–2.4 và mục 8)
- **Kho:** 10–20 video bài giảng ML/DL, Việt + Anh, chủ đề lặp giữa các bài. Ưu tiên
  **phụ đề manual** và **giấy phép mở** (vd MIT OpenCourseWare, CC BY-NC-SA).
  **Đã chọn 2026-10-26** → [docs/corpus.md](docs/corpus.md): 10 Andrew Ng (EN) + 5 thầy
  Thân Quang Khoát + 5 Gà AI (VI), ~3.8 giờ, cùng 4 chủ đề (loss, gradient descent, hồi quy
  tuyến tính, overfitting/regularization). Tất cả **caption auto**, không giấy phép mở
  (ghi nguồn trong README). **Đã nạp đủ 20 video 2026-10-28** (155 chunk); chủ đề video Andrew Ng
  đã đối chiếu với transcript. Tên video Gà AI lưu đúng tiếng Việt.
- **YouTube chặn IP khi gọi nhiều request liên tiếp** (chặn ~2 ngày từ 2026-10-26; 2026-10-28
  chặn lại sau 10 video dù nghỉ 10s). `extract_many()` nghỉ `youtube_request_delay_s` giữa
  các video, **dừng cả đợt khi gặp chặn** (`RequestBlocked` / 429), và CLI **bỏ qua video
  đã nạp** (FR-08, `--force` để nạp lại) → chạy lại cùng lệnh chỉ lấy video còn thiếu.
  Bị chặn: đổi mạng (4G) hoặc chờ. Đừng chạy script kiểm tra caption liên tục.
- **Ngân sách API cả giai đoạn 2: $20**, trần chi tiêu đặt trên Console. Ước tính:
  RAG thường ~$0.01/câu, agent ~$0.03–0.06/câu, một lần chạy đủ eval ~$4.
- **Deploy:** HF Spaces (Docker, free, đủ RAM cho bge-m3) + Qdrant Cloud free. Trên Space,
  Streamlit **gọi thẳng pipeline** (mỗi Space mở một cổng); FastAPI dùng khi chạy local.
  Dự phòng khi trình bày: laptop + Cloudflare Tunnel. README có video demo 2 phút.

### 20. Hybrid retrieval (chốt 2026-10-26, FR-09)
- Mỗi point có 2 vector có tên: `dense` (bge-m3) và `sparse` (từ khóa). Collection tạo
  trước 2026-10-26 không dùng được → `create_collection()` báo lỗi, chạy `reset` rồi nạp lại.
- Sparse: TF bão hòa kiểu BM25 (`bm25_k1 = 1.2`) tính trong `sparse.py`; **IDF do Qdrant tính**
  (`Modifier.IDF`). Bỏ chuẩn hóa độ dài (chunk gần cùng cỡ). Mã từ = `crc32`, **không dùng
  `hash()`** (Python đổi seed mỗi tiến trình → lúc nạp và lúc hỏi lệch mã).
- Tách từ: NFC + chữ thường + tách theo ký tự không phải chữ/số → **âm tiết**. Không stopword,
  không pyvi/underthesea. Thử cặp âm tiết chỉ khi eval cho thấy cần.
- **RRF trong Python** (`hybrid.rrf_fuse`), không dùng fusion của Qdrant: eval cần chạy riêng
  từng nhánh (`mode="dense" | "sparse" | "hybrid"`). Mỗi nhánh lấy 50 ứng viên, trả `rerank_top_n`.
- `video_ids` lọc theo danh sách video — tool `search_corpus` của agent dùng cái này.
- **Mặc định = dense (chốt 2026-11-08, user duyệt)** — `settings.retrieval_mode`, theo eval
  (`eval/results/retrieval.md`, 45 câu): Recall@5 **dense 79% · hybrid 73% · sparse 64%**;
  chéo ngôn ngữ dense 100% · hybrid 60% · sparse 0%. Lý do: câu hỏi Việt chỉ khớp từ khóa
  với video Việt, và RRF cộng điểm cho đoạn có ở **cả hai** danh sách — đoạn sai (dense hạng
  ~15 + sparse hạng 1 ≈ 0.030) vượt đoạn đúng chỉ dense tìm ra (hạng 1 ≈ 0.016); ví dụ q41.
  Giảm trọng số nhánh sparse (0.7/0.5/0.3) không cứu được (71–73%). Hybrid/sparse giữ lại cho
  ablation; đo lại sau khi duyệt câu ★ và khi làm agent — đổi lại chỉ cần sửa 1 dòng config.

---

## Known Issues

### Dockerfile — fix Tuần 7 trước khi deploy (không sửa trước đó)
1. **Lỗi 1 (Line 5-6):** `COPY pyproject.toml uv.lock ./` rồi `uv sync` nhưng
   chưa copy `README.md` → fail vì `pyproject.toml` khai `readme = "README.md"`
   và package được cài editable mode.
   **Fix:** thêm `COPY README.md ./` trước dòng `uv sync`.

2. **Lỗi 2 (Line 10):** CMD dùng `src.youtube_rag.api.main:app` sai prefix.
   **Fix:** đổi thành `youtube_rag.api.main:app`. (Trên HF Spaces, CMD sẽ chạy Streamlit.)

Việc deploy khác của Tuần 7:
- **Chưa có `.dockerignore`.** Dockerfile hiện chỉ COPY `src/` + `pyproject.toml` + `uv.lock`
  nên `.env` chưa lọt vào image — nhưng cả thư mục (kể cả `.env`, `.venv`) vẫn bị gửi làm
  build context. Thêm `.dockerignore` để giữ an toàn khi Dockerfile thay đổi.
- Dùng **torch bản chỉ CPU**, **tải sẵn bge-m3 vào image lúc build**, nạp model lúc
  khởi động (tránh cold start vài phút).
- Image `python:3.11-slim` **không có ffmpeg** (yt-dlp cần khi nạp video). Demo không nạp
  video trên server nên chỉ ảnh hưởng nếu bật ingest trên server.

### Cần xử lý ở Tuần 5
- ~~`video_title` của YouTube đang rỗng~~ — đã lấy bằng yt-dlp + lưu catalog (#34).
  Các video đã nạp trước đó vẫn có title rỗng trong Qdrant tới khi nạp lại.
- **Lỗi nhận dạng giọng nói làm hại BM25.** Whisper nghe "Claude" thành "Clot", caption
  auto nghe "dev" thành "đép". Dense search vẫn tìm đúng (so nghĩa), nhưng BM25 so từ
  khóa chính xác sẽ trượt. Có thể dùng `whisper_prompt` để gợi ý từ vựng.
- ~~**Hybrid có thể kém hơn dense với câu chéo ngôn ngữ.**~~ Đã đo (2026-11-08): đúng vậy →
  mặc định chuyển sang dense (quyết định 20). Ghi chú cũ: RRF tính theo thứ hạng: đoạn đứng
  đầu nhánh sparse vẫn được cộng đủ điểm hạng 1 dù chỉ khớp từ đệm. Thử trên 3 video
  (2026-10-26): câu hỏi tiếng Anh về video tiếng Việt kéo lời bài hát Rick Astley vào top 3
  qua các từ "is", "for"; dense thì đúng. Trên kho thật nhiều tiếng Anh hơn nên IDF của
  các từ này thấp hơn. Đo bằng nhóm câu chéo ngôn ngữ trong eval; nếu tệ thì thêm
  stopword hoặc giảm trọng số nhánh sparse.

### Giới hạn đã biết (chưa sửa)
- **Độ chính xác citation = đầu chunk.** Chunk 512 token ≈ 2–3 phút lời nói tiếng Anh
  (tiếng Việt tốn token hơn nên ít thời gian hơn). FR-29 (Should) sửa bằng citation mức
  segment — **nhưng** với caption auto, segment sau cleaner là khối gộp tới 30s
  (quyết định 2), nên chỉ chính xác tới khoảng 30s. Caption manual và Whisper chính xác hơn nhiều.
- **Filler removal xóa cả chữ thật**: "you know", "so" bị xóa kể cả khi là nội dung
  ("You know the rules and so do I" → "the rules and do I").
- **`deepmultilingualpunctuation` chưa cài** → caption auto luôn đi nhánh gap-based.
  Chưa test model này với tiếng Việt (việc còn lại của Tuần 2).
- **Upload file mới có qua CLI** (FR-30, Could). Giới hạn 200MB mặc định của Streamlit
  **quá nhỏ** cho video 15 phút độ phân giải cao (quyết định 15).

---

## Cách chạy

```powershell
# Setup (một lần)
uv sync
# .env đã có sẵn (copy từ .env.example nếu mất): dán ANTHROPIC_API_KEY=...
# Tự tạo key, KHÔNG dán key vào chat, KHÔNG commit .env. Đặt trần chi tiêu $20 trên Console.

# Qdrant local — cần Docker Desktop đang chạy (máy đã cài WSL2)
# Container 'qdrant' đã tạo sẵn với --restart unless-stopped nên tự bật cùng Docker.
# Chỉ cần chạy lệnh dưới nếu container chưa tồn tại:
docker run -d --name qdrant --restart unless-stopped -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage qdrant/qdrant
# Nếu shell không nhận 'docker': C:\Users\linh8\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe
# Dashboard: http://localhost:6333/dashboard

# Transcript (URL hoặc file)
uv run python -m src.youtube_rag.ingestion.transcript "https://youtube.com/watch?v=dQw4w9WgXcQ"
uv run python -m src.youtube_rag.ingestion.transcript "C:\path\video.mp4"

# Ingest + search (dev CLI) — ingest/ingest-playlist in báo cáo video lỗi ở cuối
uv run python -m src.youtube_rag.retrieval.vectorstore ingest "https://youtube.com/watch?v=..." "https://youtu.be/..."
uv run python -m src.youtube_rag.retrieval.vectorstore ingest-playlist "https://youtube.com/playlist?list=..."
uv run python -m src.youtube_rag.retrieval.vectorstore ingest-file "C:\path\video.mp4"
uv run python -m src.youtube_rag.ingestion.catalog     # liệt kê catalog (data/catalog.sqlite)
uv run python -m src.youtube_rag.retrieval.vectorstore search "câu hỏi"   # hybrid
uv run python -m src.youtube_rag.retrieval.vectorstore search "câu hỏi" --mode dense   # hoặc sparse
uv run python -m src.youtube_rag.retrieval.vectorstore info

# Hỏi đáp (RAG thường) + xem tổng chi phí đã tiêu (đọc data/traces.jsonl)
uv run python -m src.youtube_rag.generation.rag "câu hỏi"
uv run python -m src.youtube_rag.generation.trace
uv run python -m src.youtube_rag.retrieval.vectorstore reset   # xóa + tạo lại collection (đổi cấu trúc vector)

# Tests + lint
uv run pytest tests/ -v
uv run ruff check src/ tests/ scripts/ eval/

# Kiểm tra thủ công với YouTube thật (không phải pytest)
uv run python -m scripts.manual_check_captions_available

# Ollama (đã cài qwen2.5:7b — hoãn, quyết định 11; chỉ để thử không tốn tiền)
ollama run qwen2.5:7b --verbose
```

Lần đầu chạy embedder sẽ tải bge-m3 (~2GB) vào `~/.cache/huggingface`.

---

## Kế hoạch 7 tuần (SRS mục 7 — chi tiết yêu cầu xem SRS)

### Tuần 1–3 — Pipeline ✅
- ✅ Scaffold, `transcript.py` (captions + Whisper fallback + file local)
- ✅ `cleaner.py` (+ Vietnamese fallback + trần 30s), `chunker.py` (512 token, 12% overlap)
- ✅ Notebook so sánh chunk 256/512/1024
- ✅ `embedder.py` (bge-m3), `vectorstore.py` (Qdrant, create/upsert/search/delete/count)
- ⬜ Test deepmultilingualpunctuation với tiếng Việt (extra chưa cài)

### Tuần 4 — Catalog + nạp playlist 🟡
- ✅ Nạp nhiều video / playlist, bỏ qua video lỗi + báo cáo (FR-01) — PR #63
- ✅ `video_title` + catalog SQLite (FR-07) — PR #63
- ⬜ Chạy thật trên playlist kho (chờ chọn kho, #31)

### Tuần 5 — RAG thường làm baseline + eval
- Dọn việc tồn: lỗi video private/đã xóa, Whisper cho video YouTube không caption;
  FR-08 bỏ qua video đã có + `--force`
- Chọn kho 10–20 video ML/DL Việt + Anh (quyết định 19), nạp vào Qdrant
- ✅ `hybrid.py`: dense + sparse + RRF k=60 (FR-09) — quyết định 20
- ✅ Generation: `generate()`, prompt, Claude (`effort: low`) — #37; guardrail + renderer — #38.
  Extractive (#39), trace (#40) — ✅ RAG thường hoàn chỉnh
- ✅ Dependency `anthropic` commit cùng `providers/claude.py`; gỡ `rank-bm25` (không dùng)
- ✅ `eval/questions.jsonl` 50 câu (quyết định 18), smoke set 5 câu — #43, chờ user duyệt
- ✅ Script eval truy xuất một lệnh (`uv run python -m eval.run_eval`, $0) + ablation
  dense/sparse/hybrid → mặc định dense (#44 phần 1). Còn: chấm câu trả lời (trích dẫn, từ
  chối đúng, giám khảo LLM, chi phí/độ trễ)
- **Checkpoint: CLI → câu trả lời có [Tên video @ mm:ss] trên kho thật + số baseline**

### Tuần 6 — Agent + so sánh
- Agent: 4 tool, vòng lặp, giới hạn bước (FR-18, FR-27), tóm tắt video (FR-28)
- So sánh agent với baseline trên cùng bộ eval
- Tập con truy xuất trong pytest (FR-21)

### Tuần 7 — UI + deploy
- FastAPI (FR-22), Streamlit (FR-23, Should)
- Demo công khai theo quyết định 14; Dockerfile + `.dockerignore`; HF Spaces + Qdrant Cloud
- README: bảng eval, sơ đồ, quick start, video demo 2 phút
- **Trước khi gửi link (user tự làm):** key demo có trần chi tiêu trên Console
- **Checkpoint: live demo link + eval numbers trong README**

Login/auth **ngoài phạm vi** (FR-25, Won't).

---

## Quy tắc khi làm việc trong project này

1. **Mọi settings đều qua `config.py`** — không hardcode API keys, URLs, model names.
2. **PowerShell syntax** — người dùng dùng Windows/PowerShell, không dùng bash `\` multiline.
3. **uv, không phải pip** — `uv add package`, `uv run python`, `uv run pytest`.
4. **Import path**: `from src.youtube_rag.xxx import yyy`.
5. **Không sửa Dockerfile** cho đến Tuần 7.
6. **Không xóa `_gap_based_sentences()`** trong cleaner.py — đây là fallback quan trọng cho tiếng Việt.
7. **Đổi signature public thì tìm chỗ gọi trong cả `src/ tests/ notebooks/ scripts/`** —
   `scripts/` không chạy trong pytest nên gãy mà test vẫn xanh (đã xảy ra với `extract()`).
8. **Pipeline chỉ gọi `generate()`**, không import thẳng `providers/claude.py`.
   LLM không bao giờ được tạo timestamp / URL / tên video.
9. **SRS là bản chuẩn về phạm vi.** Việc không có trong SRS (router nhiều provider, PDF…)
   thì không làm; muốn thêm thì sửa SRS trước và hỏi người dùng.
10. **pytest không bao giờ gọi API thật** (Claude, YouTube) — mock hết. Chạy thật dùng
    smoke set 5 câu để giữ ngân sách $20.
11. **Mỗi PR gắn với issue**: thân PR có `Closes #N` cho issue nó hoàn thành (issue tự đóng
    khi merge) hoặc `Refs #N` nếu chỉ làm một phần. Khi bắt đầu một issue, chuyển nó sang
    "In Progress" trên GitHub Project. Việc mới phát sinh → tạo issue, gắn milestone + label.
