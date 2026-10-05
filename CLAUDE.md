# CLAUDE.md — YouTube RAG Project Context

Đọc file này trước khi làm bất kỳ việc gì. Nó chứa toàn bộ quyết định thiết kế,
trạng thái hiện tại, và kế hoạch 6 tuần. Không tự ý thay đổi các quyết định đã được
đánh dấu là "đã chốt" mà không hỏi người dùng.

---

## Dự án là gì?

RAG assistant cho video: user paste URL YouTube **hoặc đưa file video (mp4…)** →
hệ thống index transcript → user hỏi câu hỏi → nhận câu trả lời kèm citation
**[Tên video @ mm:ss]** (clickable, dẫn thẳng đến đúng giây trong video).

Hai nguồn nằm chung một collection Qdrant, search tìm trên cả hai cùng lúc.
Citation của YouTube là deep-link `&t=`; của file là player trong app (Tuần 5).

**Repo:** https://github.com/nnkhlh376/youtube_rag  
**Notion tracker:** https://app.notion.com/p/3e0dc1212648814f9fd0f656d9ce4fda  
**Notion Tasks (database):** https://app.notion.com/p/e24ce64f9b294c1ca2fc919d467b2ea1 — cập nhật Status khi xong task

---

## Trạng thái hiện tại: Tuần 3 xong, chuẩn bị Tuần 4 (cập nhật 2026-10-01)

| Tuần | Trạng thái |
|------|-----------|
| W1: Setup + Transcript | ✅ Checkpoint đạt — còn sót vài việc (xem "Việc còn sót" bên dưới) |
| W2: Cleaning + Chunking | ✅ Chunker + cleaner xong — còn sót vài việc (xem bên dưới) |
| W3: Embeddings + Qdrant | ✅ Xong — đã merge vào `master` (PR #17) |
| W4: Hybrid Retrieval + LLM | ⏳ Chưa bắt đầu |
| W5: FastAPI + Streamlit | ⏳ Chưa bắt đầu |
| W6: Eval + Deploy | ⏳ Chưa bắt đầu |

**Checkpoint W3 đã đạt:** ingest 1 video YouTube tiếng Việt (13.4 phút, caption auto)
và 1 file mp4 tiếng Việt vào chung collection; search trả về đúng đoạn, đúng nguồn,
với timestamp riêng cho từng chunk. 53 test pass.

**Hiện hệ thống chỉ TÌM đoạn liên quan, chưa TRẢ LỜI** — sinh câu trả lời có
citation là việc của Tuần 4.

**Việc còn sót của Tuần 1–2** (đã kiểm tra 2026-10-01, cũng có trên Notion):
- `extract_playlist()` chưa có test, chưa từng chạy thật.
- Lỗi video private / bị xóa / giới hạn tuổi chưa được xử lý: docstring của `extract()`
  nói raise `RuntimeError` nhưng code không bắt gì — lỗi gốc của yt-dlp / YouTube API văng thẳng ra.
- Whisper fallback cho video YouTube **không có caption** chưa chạy thật lần nào
  (Whisper đã chạy thật với file local). File tạm ghi vào `/tmp/...` — trên Windows thành `L:\tmp\`, chưa kiểm chứng.
- Caption auto chồng timestamp (99% dòng) → tách câu theo khoảng lặng không hoạt động,
  chỉ còn cắt mỗi 30s (xem quyết định số 2). Chuẩn hóa timestamp thôi là chưa đủ —
  hướng khả thi: cài + test model dấu câu, hoặc ước lượng nhịp nói từ `start` của từng dòng.
- Chưa test `deepmultilingualpunctuation` với tiếng Việt (extra chưa cài).
- Notebook checkpoint Tuần 2 mới chạy trên dữ liệu mẫu, chưa chạy trên 4 loại video thật.

---

## Cấu trúc thư mục

```
youtube-rag/
├── CLAUDE.md                          ← file này
├── pyproject.toml                     ← dependencies quản lý bằng uv (extra: [punctuation])
├── uv.lock                            ← auto-generated, không sửa tay
├── .env                               ← CHƯA CÓ. Tự tạo, KHÔNG commit (cần ANTHROPIC_API_KEY từ Tuần 4)
├── .env.example                       ← CHƯA CÓ
├── Dockerfile                         ← ĐÃ CÓ: có 2 lỗi đã biết (xem Known Issues)
├── docker-compose.yml                 ← CHƯA CÓ: tạo ở Tuần 6 (app + Qdrant)
├── README.md                          ← ĐÃ CÓ: skeleton, điền dần
├── src/
│   └── youtube_rag/
│       ├── __init__.py
│       ├── config.py                  ← central settings — file config DUY NHẤT
│       ├── ingestion/
│       │   ├── transcript.py          ← ĐÃ CÓ: Transcript type, extract() (YouTube), extract_file() (file)
│       │   ├── cleaner.py             ← ĐÃ CÓ: cleaning + punctuation restoration + gap fallback
│       │   └── chunker.py             ← ĐÃ CÓ: Chunk dataclass + sliding window 512 token
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── embedder.py            ← ĐÃ CÓ: bge-m3 local, embed_texts() / embed_query()
│       │   ├── vectorstore.py         ← ĐÃ CÓ: Qdrant wrapper + dev CLI (ingest/ingest-file/search/info)
│       │   └── hybrid.py              ← TODO Tuần 4 Day 1-2 (chưa có file)
│       ├── generation/
│       │   ├── __init__.py
│       │   └── answer.py              ← TODO Tuần 4 Day 4 (chưa có file)
│       └── api/
│           ├── __init__.py
│           └── main.py                ← TODO Tuần 5 Day 1 (chưa có file)
├── tests/                             ← pytest + pytest-mock, mọi external API đều mock
│   ├── test_transcript.py
│   ├── test_cleaner.py
│   ├── test_chunker.py
│   ├── test_embedder.py
│   └── test_vectorstore.py
├── scripts/                           ← kiểm tra thủ công, gọi mạng thật — KHÔNG phải pytest
│   ├── check_video_captions.py        ← phân loại nhanh video theo caption vi/en + độ dài
│   ├── manual_check_captions_available.py
│   ├── manual_check_captions_missing.py   ← danh sách video đang rỗng
│   └── manual_transcribe_local_file.py    ← gọi thẳng _transcribe(), bỏ qua cap 15 phút
└── notebooks/
    └── chunk_size_comparison.ipynb    ← so sánh chunk 256/512/1024
```

`eval/` và `docs/` chưa có — `eval/` tạo ở Tuần 6.

**Config:** chỉ có một file `src/youtube_rag/config.py` (không có bản ở thư mục gốc).
Import: `from src.youtube_rag.config import settings`.

---

## Stack kỹ thuật (đã chốt — không thay đổi)

| Thành phần | Lựa chọn | Lý do |
|---|---|---|
| Package manager | `uv` | Nhanh hơn pip, lock file chính xác |
| LLM | `claude-sonnet-5` | Pinned trong config, không để "Anthropic API" chung chung |
| Embedding | `bge-m3` (local) | Free, multilingual, tiếng Việt tốt |
| Vector DB | Qdrant 1.19 | Hybrid search native, free tier cloud |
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
không xử lý ngầm. Áp dụng cho cả `extract_file()` — với file upload thì **mọi** video
đều qua Whisper nên cap này chặn mọi file dài hơn 15 phút.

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
    timestamp_start: float   # giây — dùng để tạo deep-link / tua player
    timestamp_end: float
    chunk_index: int
    video_id: str
    video_title: str = ""
    source: str = "youtube"  # "youtube" | "file" — thêm 2026-09-30, user đã duyệt
```
`timestamp_start` phải được giữ nguyên qua toàn bộ pipeline để `answer.py`
tạo được link `youtube.com/watch?v={video_id}&t={int(timestamp_start)}` (YouTube)
hoặc tua player tới giây đó (file).

### 6. `extract()` / `extract_file()` trả về `Transcript`, không phải list (chốt 2026-09-30)
```python
@dataclass
class Transcript:
    segments: list[Segment]
    video_id: str
    caption_kind: str          # "manual" | "auto" | "whisper"
    source: str = "youtube"    # "youtube" | "file"
    title: str = ""
    # property is_auto_generated → True chỉ khi caption_kind == "auto"
```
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

---

## Known Issues

### Dockerfile — fix Tuần 6 trước khi deploy (không sửa trước đó)
1. **Lỗi 1 (Line 5-6):** `COPY pyproject.toml uv.lock ./` rồi `uv sync` nhưng
   chưa copy `README.md` → fail vì `pyproject.toml` khai `readme = "README.md"`
   và package được cài editable mode.
   **Fix:** thêm `COPY README.md ./` trước dòng `uv sync`.

2. **Lỗi 2 (Line 10):** CMD dùng `src.youtube_rag.api.main:app` sai prefix.
   **Fix:** đổi thành `youtube_rag.api.main:app`.

### Cần xử lý ở Tuần 4
- **`video_title` của YouTube đang rỗng** — chưa có code lấy tên video, citation đang
  hiện `video_id`. Cần cho format `[Tên video @ mm:ss]`.
- **Lỗi nhận dạng giọng nói làm hại BM25.** Whisper nghe "Claude" thành "Clot", caption
  auto nghe "dev" thành "đép". Dense search vẫn tìm đúng (so nghĩa), nhưng BM25 so từ
  khóa chính xác sẽ trượt. Có thể dùng `whisper_prompt` để gợi ý từ vựng.

### Giới hạn đã biết (chưa sửa)
- **Độ chính xác citation = đầu chunk.** Chunk 512 token ≈ 2–3 phút lời nói tiếng Anh
  (tiếng Việt tốn token hơn nên ít thời gian hơn). Video ngắn chỉ có 1–2 chunk là đúng
  thiết kế.
- **Filler removal xóa cả chữ thật**: "you know", "so" bị xóa kể cả khi là nội dung
  ("You know the rules and so do I" → "the rules and do I").
- **`deepmultilingualpunctuation` chưa cài** → caption auto luôn đi nhánh gap-based.
  Chưa test model này với tiếng Việt (việc còn lại của Tuần 2).
- **Upload file mới có qua CLI.** Route upload, lưu file và player tua tới giây là Tuần 5.
  Streamlit mặc định giới hạn 200MB/file.

---

## Cách chạy

```powershell
# Setup (một lần)
uv sync
# Tạo .env (chưa có .env.example), thêm ANTHROPIC_API_KEY=... — cần từ Tuần 4

# Qdrant local — cần Docker Desktop đang chạy (máy đã cài WSL2)
# Container 'qdrant' đã tạo sẵn với --restart unless-stopped nên tự bật cùng Docker.
# Chỉ cần chạy lệnh dưới nếu container chưa tồn tại:
docker run -d --name qdrant --restart unless-stopped -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage qdrant/qdrant
# Nếu shell không nhận 'docker': C:\Users\linh8\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe
# Dashboard: http://localhost:6333/dashboard

# Transcript (URL hoặc file)
uv run python -m src.youtube_rag.ingestion.transcript "https://youtube.com/watch?v=dQw4w9WgXcQ"
uv run python -m src.youtube_rag.ingestion.transcript "C:\path\video.mp4"

# Ingest + search (dev CLI, Tuần 5 chuyển sang API)
uv run python -m src.youtube_rag.retrieval.vectorstore ingest "https://youtube.com/watch?v=..."
uv run python -m src.youtube_rag.retrieval.vectorstore ingest-file "C:\path\video.mp4"
uv run python -m src.youtube_rag.retrieval.vectorstore search "câu hỏi"
uv run python -m src.youtube_rag.retrieval.vectorstore info

# Tests + lint
uv run pytest tests/ -v
uv run ruff check src/ tests/ scripts/

# Kiểm tra thủ công với YouTube thật (không phải pytest)
uv run python -m scripts.manual_check_captions_available
```

Lần đầu chạy embedder sẽ tải bge-m3 (~2GB) vào `~/.cache/huggingface`.

---

## Kế hoạch 6 tuần

### Tuần 1 — Transcript extraction ✅
- ✅ Scaffold, pyproject.toml, git
- ✅ `transcript.py`: YouTube captions + Whisper fallback
- ✅ Tests + push → Checkpoint: in transcript có timestamp

### Tuần 2 — Cleaning + Chunking ✅
- ✅ `cleaner.py`: cleaning framework + Vietnamese fallback (+ trần 30s)
- ⬜ Test deepmultilingualpunctuation với tiếng Việt (extra chưa cài)
- ✅ `chunker.py`: sliding window 512 token, 12% overlap
- ✅ Notebook: so sánh chunk sizes 256/512/1024

### Tuần 3 — Embeddings + Qdrant ✅
- ✅ Qdrant Docker local, collection schema (1024 chiều, cosine, index video_id/source)
- ✅ `embedder.py`: bge-m3 local, batch 64, tqdm
- ✅ `vectorstore.py`: create / upsert / search / delete / count
- ✅ Thêm: ingest file video local (`extract_file`, `Chunk.source`)
- ✅ Checkpoint: search → top-k chunks có timestamp, trên cả YouTube lẫn file

### Tuần 4 — Hybrid Retrieval + LLM
- `hybrid.py`: BM25 + dense + RRF fusion (k=60)
- Optional: cross-encoder reranker (bật qua `use_reranker=True`)
- `answer.py`: claude-sonnet-5 + citation prompt + deep-link (YouTube) / seek (file)
- Lấy `video_title` cho video YouTube
- **Checkpoint: CLI → cited answers với [Title @ mm:ss]**

### Tuần 5 — FastAPI + Streamlit
- `api/main.py`: routes /ingest /videos /query /videos/{id}
- Route upload file video + lưu file để phát lại
- Background tasks cho ingestion, job status polling (Whisper mất vài phút)
- Streamlit UI: sidebar + chat + clickable citations + player tua tới giây (cho file)
- **Checkpoint: web app demo end-to-end**

### Tuần 6 — Eval + Deploy
- Eval dataset: 40-50 Q&A pairs, 3-4 videos đa dạng
- Metrics: Recall@1/3/5, MRR, Faithfulness (LLM-as-judge)
- Fix Dockerfile (2 lỗi đã biết), tạo docker-compose.yml
- Deploy: Hugging Face Spaces hoặc Railway + Qdrant Cloud
- **Checkpoint: live demo link + eval numbers trong README**

Login/auth **không nằm trong kế hoạch** — chỉ thêm nếu user quyết định mở rộng phạm vi.

---

## Quy tắc khi làm việc trong project này

1. **Mọi settings đều qua `config.py`** — không hardcode API keys, URLs, model names.
2. **PowerShell syntax** — người dùng dùng Windows/PowerShell, không dùng bash `\` multiline.
3. **uv, không phải pip** — `uv add package`, `uv run python`, `uv run pytest`.
4. **Import path**: `from src.youtube_rag.xxx import yyy`.
5. **Không sửa Dockerfile** cho đến Tuần 6.
6. **Không xóa `_gap_based_sentences()`** trong cleaner.py — đây là fallback quan trọng cho tiếng Việt.
7. **Đổi signature public thì tìm chỗ gọi trong cả `src/ tests/ notebooks/ scripts/`** —
   `scripts/` không chạy trong pytest nên gãy mà test vẫn xanh (đã xảy ra với `extract()`).
