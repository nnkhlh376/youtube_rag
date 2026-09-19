# CLAUDE.md — YouTube RAG Project Context

Đọc file này trước khi làm bất kỳ việc gì. Nó chứa toàn bộ quyết định thiết kế,
trạng thái hiện tại, và kế hoạch 6 tuần. Không tự ý thay đổi các quyết định đã được
đánh dấu là "đã chốt" mà không hỏi người dùng.

---

## Dự án là gì?

RAG assistant cho YouTube: user paste URL video → hệ thống index transcript →
user hỏi câu hỏi → nhận câu trả lời kèm citation **[Tên video @ mm:ss]**
(clickable, dẫn thẳng đến đúng giây trong video).

**Repo:** https://github.com/nnkhlh376/youtube_rag  
**Notion tracker:** https://app.notion.com/p/3e0dc1212648814f9fd0f656d9ce4fda

---

## Trạng thái hiện tại: Tuần 1, Day 4

| Tuần | Trạng thái |
|------|-----------|
| W1: Setup + Transcript | 🔄 Đang làm (Day 1–4 xong, Day 5 chưa) |
| W2: Cleaning + Chunking | ⏳ Chưa bắt đầu |
| W3: Embeddings + Qdrant | ⏳ Chưa bắt đầu |
| W4: Hybrid Retrieval + LLM | ⏳ Chưa bắt đầu |
| W5: FastAPI + Streamlit | ⏳ Chưa bắt đầu |
| W6: Eval + Deploy | ⏳ Chưa bắt đầu |

**Checkpoint W1 (chưa xong):** `uv run python -m src.youtube_rag.ingestion.transcript "URL"` phải in transcript có timestamp.

---

## Cấu trúc thư mục

```
youtube-rag/
├── CLAUDE.md                          ← file này
├── config.py                          ← ĐÃ CÓ: central settings (đọc kỹ trước khi sửa)
├── pyproject.toml                     ← ĐÃ CÓ: dependencies quản lý bằng uv
├── uv.lock                            ← auto-generated, không sửa tay
├── .env                               ← KHÔNG commit. Copy từ .env.example
├── .env.example                       ← ĐÃ CÓ: template với tất cả settings
├── Dockerfile                         ← ĐÃ CÓ: có 2 lỗi đã biết (xem Known Issues)
├── docker-compose.yml                 ← ĐÃ CÓ: app + Qdrant (dùng Tuần 6)
├── README.md                          ← ĐÃ CÓ: skeleton, điền dần
├── docs/
│   └── theory.md                      ← lý thuyết theo tuần cho người dùng đọc
├── src/
│   └── youtube_rag/
│       ├── __init__.py
│       ├── config.py                  ← COPY của config.py gốc (xem note bên dưới)
│       ├── ingestion/
│       │   ├── transcript.py          ← ĐÃ CÓ: YouTube captions + Whisper fallback
│       │   ├── cleaner.py             ← ĐÃ CÓ: cleaning + punctuation restoration
│       │   └── chunker.py             ← ĐÃ CÓ: Chunk dataclass + TODO sliding window
│       ├── retrieval/                 ← RỖNG: điền Tuần 3
│       │   ├── __init__.py
│       │   ├── embedder.py            ← TODO Tuần 3 Day 3
│       │   ├── vectorstore.py         ← TODO Tuần 3 Day 4
│       │   └── hybrid.py             ← TODO Tuần 4 Day 1-2
│       ├── generation/               ← RỖNG: điền Tuần 4
│       │   ├── __init__.py
│       │   └── answer.py             ← TODO Tuần 4 Day 4
│       └── api/                      ← RỖNG: điền Tuần 5
│           ├── __init__.py
│           └── main.py               ← TODO Tuần 5 Day 1
├── tests/
│   ├── __init__.py
│   └── test_transcript.py            ← ĐÃ CÓ: 4 test cases với mock
├── notebooks/                        ← dùng Tuần 2 Day 4
└── eval/                             ← dùng Tuần 6 Day 1
```

**Lưu ý về config:** `config.py` ở root và `src/youtube_rag/config.py` phải giống nhau.
Import path đúng là `from src.youtube_rag.config import settings`.

---

## Stack kỹ thuật (đã chốt — không thay đổi)

| Thành phần | Lựa chọn | Lý do |
|---|---|---|
| Package manager | `uv` | Nhanh hơn pip, lock file chính xác |
| LLM | `claude-sonnet-5` | Pinned trong config, không để "Anthropic API" chung chung |
| Embedding | `bge-m3` (local) | Free, multilingual, tiếng Việt tốt |
| Vector DB | Qdrant | Hybrid search native, free tier cloud |
| Retrieval | Dense + BM25 + RRF | Hybrid tốt hơn dense-only, đặc biệt với keyword search |
| Reranker | Cross-encoder (TẮT mặc định) | `use_reranker=False` — bật Tuần 4 Day 3 |
| API | FastAPI | Async, Pydantic validation |
| UI | Streamlit | Nhanh nhất để ship |
| Linting | Ruff | Đã config trong pyproject.toml |
| Testing | pytest + pytest-mock | Có mock cho external APIs |

**Không dùng LangChain** — build from scratch để hiểu internals và có thể debug.

---

## Các quyết định quan trọng (đã chốt)

### 1. Whisper cap 15 phút
`settings.whisper_max_minutes = 15.0` — cứng. CPU inference ~10-20× realtime với
model "small". Video >15 phút không có caption → raise ValueError với message rõ ràng,
không xử lý ngầm.

### 2. Vietnamese punctuation fallback
`deepmultilingualpunctuation` có thể fail với tiếng Việt (train chủ yếu cho châu Âu).
`cleaner.py` có `_confidence_check()`: nếu <20% câu kết thúc bằng dấu câu sau
restoration → tự động dùng `_gap_based_sentences()` (tách theo khoảng lặng >1.5s).
**Không xóa logic fallback này.**

### 3. Reranker là optional
`use_reranker = False` trong config. Nếu Tuần 4 bị trễ tiến độ → bỏ qua Day 3
(reranker), RRF đã đủ để có cited answers chạy được. Reranker chỉ cần cho điểm
eval cao hơn.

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
    timestamp_start: float   # giây — dùng để tạo YouTube deep-link
    timestamp_end: float
    chunk_index: int
    video_id: str
    video_title: str = ""
```
`timestamp_start` phải được giữ nguyên qua toàn bộ pipeline để `answer.py`
tạo được link `youtube.com/watch?v={video_id}&t={int(timestamp_start)}`.

---

## Known Issues (không fix vội — có deadline rõ ràng)

### Dockerfile — fix Tuần 6 trước khi deploy
1. **Lỗi 1 (Line 5-6):** `COPY pyproject.toml uv.lock ./` rồi `uv sync` nhưng
   chưa copy `README.md` → fail vì `pyproject.toml` khai `readme = "README.md"`
   và package được cài editable mode.
   **Fix:** thêm `COPY README.md ./` trước dòng `uv sync`.

2. **Lỗi 2 (Line 10):** CMD dùng `src.youtube_rag.api.main:app` sai prefix.
   **Fix:** đổi thành `youtube_rag.api.main:app`.

### `chunker.py` — fix Tuần 2 Day 3
`chunk()` hiện là `raise NotImplementedError`. Cần implement sliding window:
1. Tokenize từng segment với tiktoken
2. Slide window 512 token, advance theo (1 - 0.12) × 512
3. Mỗi window → một Chunk với timestamp của segment đầu và cuối
4. Drop chunks < 50 token

---

## Cách chạy

```powershell
# Setup (một lần)
cp .env.example .env
# Thêm ANTHROPIC_API_KEY vào .env

uv sync

# Test transcript (Checkpoint W1)
uv run python -m src.youtube_rag.ingestion.transcript "https://youtube.com/watch?v=dQw4w9WgXcQ"

# Chạy tests
uv run pytest tests/ -v

# Linting
uv run ruff check src/

# Qdrant local (cần Docker, dùng từ Tuần 3)
docker run -d -p 6333:6333 qdrant/qdrant
```

---

## Kế hoạch 6 tuần (tóm tắt)

### Tuần 1 — Transcript extraction
- ✅ Scaffold, pyproject.toml, git
- ✅ `transcript.py`: YouTube captions + Whisper fallback
- ✅ `cleaner.py`: cleaning framework + Vietnamese fallback
- ✅ `chunker.py`: Chunk dataclass (sliding window chưa implement)
- ⬜ Tests + push → **Checkpoint: in transcript có timestamp**

### Tuần 2 — Cleaning + Chunking
- Hoàn thiện `cleaner.py`: test deepmultilingualpunctuation với tiếng Việt
- Implement `chunker.py`: sliding window 512 token, 12% overlap
- Notebook: so sánh chunk sizes 256/512/1024
- **Checkpoint: notebook visualize chunks với timestamps**

### Tuần 3 — Embeddings + Qdrant
- Chạy Qdrant Docker, thiết kế collection schema
- `embedder.py`: bge-m3 local, batch 64, tqdm
- `vectorstore.py`: Qdrant wrapper (create, upsert, search)
- **Checkpoint: search command → top-5 chunks có timestamp**

### Tuần 4 — Hybrid Retrieval + LLM
- `hybrid.py`: BM25 + dense + RRF fusion (k=60)
- Optional: cross-encoder reranker (bật qua `use_reranker=True`)
- `answer.py`: claude-sonnet-5 + citation prompt + YouTube deep-links
- **Checkpoint: CLI → cited answers với [Title @ mm:ss]**

### Tuần 5 — FastAPI + Streamlit
- `api/main.py`: routes /ingest /videos /query /videos/{id}
- Background tasks cho ingestion, job status polling
- Streamlit UI: sidebar + chat + clickable citations
- **Checkpoint: web app demo end-to-end**

### Tuần 6 — Eval + Deploy
- Eval dataset: 40-50 Q&A pairs, 3-4 videos đa dạng
- Metrics: Recall@1/3/5, MRR, Faithfulness (LLM-as-judge)
- Fix Dockerfile (2 lỗi đã biết)
- Deploy: Hugging Face Spaces hoặc Railway + Qdrant Cloud
- **Checkpoint: live demo link + eval numbers trong README**

---

## Quy tắc khi làm việc trong project này

1. **Mọi settings đều qua `config.py`** — không hardcode API keys, URLs, model names.
2. **PowerShell syntax** — người dùng dùng Windows/PowerShell, không dùng bash `\` multiline.
3. **uv, không phải pip** — `uv add package`, `uv run python`, `uv run pytest`.
4. **Import path**: `from src.youtube_rag.xxx import yyy`.
5. **Không sửa Dockerfile** cho đến Tuần 6.
6. **Không implement chunker.py** cho đến Tuần 2 Day 3.
7. **Không xóa `_gap_based_sentences()`** trong cleaner.py — đây là fallback quan trọng cho tiếng Việt.
