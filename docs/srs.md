# SRS – YouTube RAG Agent đa video

Oct 17, 2026 · @Linh — cập nhật Oct 19, 2026 (sửa thiết kế trích dẫn, khuôn eval, lộ trình bậc thang, chốt các câu hỏi mở); Oct 25, 2026 (chốt agentic RAG là mục tiêu, bỏ cổng tuần 5); Nov 8, 2026 (FR-09: chế độ truy xuất mặc định chọn theo eval → dense)

## 1. Giới thiệu

YouTube RAG Agent là trợ lý hỏi đáp trên một kho nhiều video YouTube: trả lời kèm trích dẫn video và timestamp, có bộ đánh giá tự động đi kèm. Tài liệu mô tả toàn bộ sản phẩm, từ lấy transcript đến agent và eval, làm căn cứ cho cả 7 tuần phát triển.

### 1.1 Mục đích

- Hiểu rõ sản phẩm làm gì, cho ai, đến đâu là xong, trước khi viết code.
- Làm căn cứ viết kiểm thử theo mô hình chữ V: mỗi yêu cầu có một cách kiểm tra (mục 6).
- Làm tài liệu portfolio và tài liệu trình bày với giảng viên khi xin vào lab.

### 1.2 Phạm vi

Trong phạm vi: lấy và xử lý transcript, nạp kho video từ playlist, truy xuất dense/hybrid, hỏi đáp RAG thường trên kho, hỏi đáp xuyên nhiều video qua một agent (agentic RAG, mục tiêu chính của sản phẩm), trích dẫn timestamp, bộ eval tự động, API và giao diện tối giản, deploy bản demo. Nạp file video local (mp4…) qua Whisper đã có từ tuần 3 và được giữ ở mức Could.

Ngoài phạm vi: đăng nhập và tài khoản người dùng, hệ thống nhiều agent, trả lời bằng kiến thức ngoài kho video, hỏi đáp trên tài liệu PDF.

### 1.3 Thuật ngữ

| Thuật ngữ | Nghĩa trong tài liệu này |
| --- | --- |
| RAG | Truy xuất đoạn văn bản liên quan rồi đưa cho LLM để trả lời dựa trên đó |
| RAG thường | Pipeline cố định: một lần truy xuất, một lần gọi LLM. Là baseline của eval và lưới an toàn khi agent chưa xong |
| Agent | LLM tự quyết định gọi tool nào, mấy lần, trước khi trả lời |
| Tool | Một hàm agent được phép gọi, ví dụ tìm kiếm trong kho |
| Harness | Phần khung bao quanh LLM: vòng lặp, tool, giới hạn bước, guardrail, trace |
| Chunk | Một đoạn transcript khoảng 512 token, có thời điểm bắt đầu và kết thúc |
| Segment | Một dòng transcript bên trong chunk (dòng phụ đề hoặc đoạn Whisper), có thời điểm riêng |
| ID đoạn | Mã số hệ thống gán cho mỗi đoạn trích đưa vào LLM; LLM trích dẫn bằng ID, không bằng timestamp |
| Hybrid retrieval | Kết hợp tìm theo nghĩa (dense) và theo từ khóa (sparse) |
| Guardrail | Bước kiểm tra đầu ra trước khi trả cho người dùng |
| Extractive | Chế độ không gọi LLM: hiển thị nguyên các đoạn tìm được kèm link timestamp |
| Eval | Bộ câu hỏi có đáp án và script chấm điểm hệ thống tự động |
| Smoke set | Bộ 5 câu eval chạy sau mỗi lần sửa code, để phát hiện lỗi sớm với chi phí thấp |
| Recall@k | Tỉ lệ câu hỏi mà đoạn đúng nằm trong k kết quả truy xuất đầu tiên |
| Faithfulness | Mọi khẳng định trong câu trả lời đều có trong đoạn được trích dẫn |

## 2. Mô tả tổng quan

Sản phẩm giúp người học tìm và hỏi đáp trên cả một playlist video, rồi dẫn thẳng tới đúng đoạn trong video.

### 2.1 Vấn đề

Video bài giảng thường dài và nằm rải rác trong một playlist, nên khó tìm lại đoạn giảng về một khái niệm cụ thể. Hỏi đáp hay tóm tắt trong từng video riêng lẻ không giải quyết việc tìm xuyên playlist. Sản phẩm cho phép hỏi trên cả kho, mỗi ý trả lời đều kèm video và thời điểm để người học bấm vào xem lại.

### 2.2 Người dùng

| Nhóm | Nhu cầu | Cách dùng |
| --- | --- | --- |
| Sinh viên ôn bài | Tìm nhanh đoạn giảng về một khái niệm trong cả playlist | Hỏi, đọc câu trả lời, bấm timestamp để xem đúng đoạn |
| Người phát triển (Linh) | Biết thay đổi nào làm hệ thống tốt hơn hay tệ hơn | Chạy eval, đọc trace, so sánh cấu hình |
| Nhà tuyển dụng, giảng viên | Đánh giá năng lực qua demo và README | Thử demo, đọc bảng kết quả eval |

### 2.3 Ràng buộc

- Công nghệ: Python 3.11, uv, pyproject.toml, FastAPI, Streamlit, Docker, Ruff, pytest.
- Mô hình: embedding BAAI/bge-m3 chạy local; LLM sinh câu trả lời claude-sonnet-5.
- Whisper fallback tối đa 15 phút audio trên CPU (`WHISPER_MAX_MINUTES`).
- Ngân sách API cả giai đoạn 2: **20 USD**, đặt trần chi tiêu trên Anthropic Console.
- Tổng 7 tuần, một người làm, song song với học kỳ; tuần 1–3 đã xong, còn 4 tuần.
- Môi trường phát triển Windows và PowerShell.
- Deploy: Hugging Face Spaces (Docker, gói free) + Qdrant Cloud (gói free 1GB).

### 2.4 Giả định

- Kho là **10–20 video bài giảng Machine Learning / Deep Learning, cả tiếng Việt và tiếng Anh**, có chủ đề lặp lại giữa các bài (overfitting, gradient descent, attention…) để có câu hỏi xuyên nhiều video.
- Ưu tiên video có phụ đề sẵn (tốt nhất là phụ đề do người làm, không phải phụ đề tự động) và có giấy phép cho phép dùng lại, ví dụ MIT OpenCourseWare (CC BY-NC-SA). Video không có phụ đề dùng Whisper trong giới hạn 15 phút.
- Kho đã chọn (Oct 26, 2026), danh sách ở [corpus.md](corpus.md): 20 video, khoảng 3.8 giờ. Gồm 10 video Andrew Ng (tiếng Anh), 5 video thầy Thân Quang Khoát và 5 video Gà AI (tiếng Việt). Ba nguồn cùng giảng 4 chủ đề: hàm mất mát, gradient descent, hồi quy tuyến tính, overfitting và regularization. Cả 20 video chỉ có phụ đề tự động và không có giấy phép mở; demo phi thương mại, ghi nguồn và dẫn link về video gốc.
- Người dùng hỏi bằng tiếng Việt hoặc tiếng Anh, kể cả hỏi bằng ngôn ngữ này về video ngôn ngữ kia. Câu trả lời dùng ngôn ngữ của câu hỏi.
- Người dùng hỏi về nội dung có trong kho; câu ngoài kho được xử lý bằng từ chối (FR-15).

## 3. Yêu cầu chức năng

Sản phẩm có 5 use case cho 3 tác nhân. Sản phẩm đích là agentic RAG. 18 yêu cầu Must tạo thành RAG thường + eval, vừa là baseline vừa là bản demo dự phòng; 3 yêu cầu Must còn lại (FR-18, FR-27, FR-28) là agent, làm ở tuần 6 (mục 7); Should và Could chỉ làm khi còn thời gian.

### 3.1 Tác nhân và use case

| ID | Use case | Tác nhân | Yêu cầu liên quan |
| --- | --- | --- | --- |
| UC-01 | Nạp kho video | Quản trị kho | FR-01 đến FR-08, FR-28, FR-30 |
| UC-02 | Hỏi đáp trên kho | Người học | FR-09 đến FR-16, FR-26, FR-27 |
| UC-03 | Xem lại đoạn video được trích | Người học | FR-14, FR-23, FR-29 |
| UC-04 | Chạy eval và so sánh cấu hình | Người phát triển | FR-19 đến FR-21 |
| UC-05 | Xem trace một lần chạy | Người phát triển | FR-17 |

Quản trị kho và người phát triển hiện là cùng một người (Linh); tách vai trò để yêu cầu rõ ràng. UC-03 đạt yêu cầu kể cả khi chưa có UI (FR-23): link timestamp in trên CLI vẫn mở đúng đoạn trong YouTube.

### 3.2 Đặc tả UC-02: Hỏi đáp trên kho

Tiền điều kiện: kho đã nạp ít nhất một video (UC-01).

Luồng chính (mô tả theo agent; RAG thường đi cùng luồng nhưng bước 3 chỉ là một lần truy xuất cố định):

1. Người học nhập câu hỏi.
2. Hệ thống chuyển câu hỏi cho agent.
3. Agent gọi tool để tìm và đọc các đoạn liên quan; mỗi đoạn trả về kèm ID đoạn.
4. Agent soạn câu trả lời; mỗi ý kèm ID của đoạn trích làm bằng chứng. Agent không tự viết timestamp.
5. Guardrail kiểm tra mọi ID có thuộc các đoạn đã truy xuất; ID không hợp lệ thì bỏ, ý không còn trích dẫn thì bỏ. Hệ thống chuyển ID thành `[Tên video @ mm:ss]` kèm link.
6. Hệ thống hiển thị câu trả lời và link timestamp bấm được.

Luồng thay thế:

- 1a. Người học chọn giới hạn câu hỏi trong một số video (FR-16).
- 3a. Không tìm thấy đoạn liên quan: hệ thống trả lời "không có trong kho" (FR-15).
- 3b. Chạm giới hạn số bước: agent trả lời bằng những gì đã có hoặc từ chối (FR-18).
- 3c. Không gọi được LLM (hết credit, lỗi mạng, quá tải): hệ thống hiển thị các đoạn tìm được kèm link timestamp (extractive), không báo lỗi trắng (NFR-09).

Hậu điều kiện: một bản trace của lần chạy được ghi lại (FR-17).

### 3.3 Danh sách yêu cầu chức năng

| ID | Nhóm | Yêu cầu | Ưu tiên |
| --- | --- | --- | --- |
| FR-01 | Nạp kho | Nạp video từ URL playlist hoặc danh sách URL. Video lỗi (private, đã xóa, quá 15 phút mà không có phụ đề…) được bỏ qua và liệt kê trong báo cáo cuối; không dừng cả playlist | Must |
| FR-02 | Nạp kho | Lấy transcript có timestamp từ phụ đề YouTube | Must |
| FR-03 | Nạp kho | Khi không có phụ đề, chuyển giọng nói thành chữ bằng Whisper, tối đa 15 phút audio | Must |
| FR-04 | Nạp kho | Làm sạch transcript: bỏ filler, \[Music\], từ lặp; khôi phục dấu câu, nếu kém thì tách câu theo khoảng lặng | Must |
| FR-05 | Nạp kho | Chia chunk khoảng 512 token, overlap khoảng 12%, không cắt giữa câu, giữ cả video rất ngắn | Must |
| FR-06 | Nạp kho | Tạo embedding và lưu vào Qdrant kèm video\_id, tiêu đề, start, end | Must |
| FR-07 | Nạp kho | Lưu catalog metadata cho mỗi video: tiêu đề, kênh, thời lượng, URL, ngôn ngữ | Must |
| FR-08 | Nạp kho | Nạp lại không trùng lặp: bỏ qua video đã có trong kho; có tùy chọn nạp lại bắt buộc (`--force`) khi đổi cấu trúc dữ liệu | Should |
| FR-09 | Truy xuất | Truy xuất dense, sparse và hybrid (dense + sparse, gộp bằng RRF); chế độ mặc định chọn theo kết quả eval (hiện là dense, xem 6.4); lọc được theo video; tìm được cả khi câu hỏi và video khác ngôn ngữ | Must |
| FR-10 | Truy xuất | Xếp hạng lại bằng cross-encoder, bật tắt qua cấu hình | Should |
| FR-11 | Hỏi đáp | Trả lời câu hỏi về nội dung trong một video | Must |
| FR-12 | Hỏi đáp | Chỉ ra video nào nói về một chủ đề, dựa trên kết quả tìm kiếm gom theo video (không chỉ dựa vào tóm tắt) | Must |
| FR-13 | Hỏi đáp | So sánh hoặc tổng hợp nội dung từ nhiều video | Must |
| FR-14 | Hỏi đáp | Mỗi khẳng định kèm trích dẫn dạng `[Tên video @ mm:ss]` mở đúng đoạn. Trích dẫn do hệ thống dựng từ ID đoạn; LLM không tự viết timestamp | Must |
| FR-15 | Hỏi đáp | Nói rõ "không có trong kho" khi không tìm thấy bằng chứng | Must |
| FR-16 | Hỏi đáp | Giới hạn câu hỏi trong các video người dùng chọn | Should |
| FR-17 | Harness | Ghi trace mỗi lần chạy (RAG thường và agent: các bước, kết quả, thời gian, token, chi phí, phiên bản model và prompt) ra JSONL | Must |
| FR-18 | Harness | Giới hạn số bước gọi tool và cắt bớt kết quả tool dài | Must |
| FR-19 | Eval | Chạy toàn bộ eval bằng một lệnh, xuất bảng kết quả | Must |
| FR-20 | Eval | Chạy và so sánh nhiều cấu hình đã có: RAG thường, agent, dense so với hybrid, có hoặc không reranker | Must |
| FR-21 | Eval | Chạy tập con eval nhỏ trong pytest để phát hiện hồi quy (chỉ số truy xuất, không gọi LLM) | Should |
| FR-22 | Giao diện | API FastAPI cho nạp kho và hỏi đáp | Must |
| FR-23 | Giao diện | UI Streamlit hiển thị câu trả lời và link timestamp bấm được | Should |
| FR-24 | Giao diện | Hội thoại nhiều lượt, nhớ câu hỏi trước | Could |
| FR-25 | Giao diện | Đăng nhập và tài khoản người dùng | Won't |
| FR-26 | Hỏi đáp | Hỏi đáp RAG thường: một lần truy xuất, một lần gọi LLM, trích dẫn qua ID đoạn. Là sản phẩm tối thiểu và baseline của eval | Must |
| FR-27 | Hỏi đáp | Agent trả lời câu hỏi bằng 4 tool (mục 5.3) | Must |
| FR-28 | Nạp kho | Tạo sẵn bản tóm tắt cho mỗi video lúc nạp. Tóm tắt chỉ dùng để định hướng tìm kiếm, không được dùng làm bằng chứng trích dẫn | Must |
| FR-29 | Hỏi đáp | Trích dẫn tới segment bên trong chunk (thay vì đầu chunk) để link nhảy sát chỗ nói | Should |
| FR-30 | Nạp kho | Nạp file video local (mp4…) qua Whisper | Could (đã có) |

## 4. Yêu cầu phi chức năng

Yêu cầu quan trọng nhất là trích dẫn không được sai; các mục tiêu về tốc độ chỉ chốt sau khi đo baseline ở tuần 5, để không đặt con số đoán mò. Chi phí có trần cứng 20 USD cho cả giai đoạn 2.

| ID | Thuộc tính | Yêu cầu | Cách kiểm tra |
| --- | --- | --- | --- |
| NFR-01 | Độ tin cậy trích dẫn | LLM không tự viết timestamp; mọi trích dẫn được hệ thống dựng từ ID của đoạn đã truy xuất | Test guardrail với ID không tồn tại; đo độ chính xác trích dẫn trong eval |
| NFR-02 | Hiệu năng | Thời gian trả lời một câu hỏi: mục tiêu đặt sau baseline | Đo p50, p95 trong eval |
| NFR-03 | Chi phí | Chi phí LLM mỗi câu hỏi được đo và báo cáo; tổng chi ≤ 20 USD; mỗi lần sửa code chỉ chạy smoke set 5 câu; bật mức suy nghĩ thấp (`effort: low`) cho LLM | Cộng chi phí trong trace; theo dõi trên Console |
| NFR-04 | Tái lập | Máy mới chạy được bằng `uv sync` hoặc Docker; mỗi lần chạy eval ghi lại phiên bản model và phiên bản prompt | Chạy thử trên môi trường sạch; đọc metadata trong file kết quả eval |
| NFR-05 | Bảo trì | Ruff không lỗi, pytest pass, cấu trúc src/, tests/, notebooks/; pytest không gọi API thật | CI hoặc chạy trước mỗi commit |
| NFR-06 | Cấu hình | Kho video, model, top-k, bật tắt reranker đổi qua config hoặc biến môi trường | Đổi config, chạy lại eval |
| NFR-07 | Quan sát | Mỗi lần chạy có trace đủ để biết hệ thống sai ở bước nào | Đọc trace của câu trả lời sai |
| NFR-08 | Bảo mật | API key nằm trong .env (local) hoặc Secrets của nền tảng (deploy), không commit lên GitHub | .gitignore, .dockerignore và kiểm tra repo |
| NFR-09 | Sẵn sàng | Khi LLM lỗi, hệ thống vẫn trả về các đoạn tìm được kèm timestamp (extractive) | Test giả lập lỗi API |
| NFR-10 | Demo công khai | Bản demo chỉ cho hỏi trên kho nạp sẵn (không nạp video, không upload); key demo có trần chi tiêu riêng; giới hạn số câu mỗi phiên | Kiểm tra cấu hình trước khi gửi link |

## 5. Thiết kế hệ thống

Hệ thống có ba lớp: nạp dữ liệu, kho gồm Qdrant và catalog SQLite, và lớp hỏi đáp gồm RAG thường (baseline, luôn có) và agent harness tự viết (tuần 6), không dùng framework để hiểu rõ từng phần.

```mermaid
flowchart LR
    subgraph Ingest["Nạp dữ liệu"]
        A[Playlist / URL] --> B[Transcript<br/>phụ đề hoặc Whisper]
        B --> C[Làm sạch]
        C --> D[Chunk ~512 token]
        D --> E[bge-m3]
    end
    subgraph Store["Kho"]
        Q[(Qdrant<br/>vector + payload)]
        S[(SQLite<br/>catalog + tóm tắt)]
    end
    E --> Q
    B --> S
    subgraph QA["Hỏi đáp"]
        U[Câu hỏi] --> R{Cấu hình}
        R -->|RAG thường| H[Truy xuất hybrid] --> L[LLM]
        R -->|Agent| T[Vòng lặp agent<br/>4 tool] --> L
        L --> G[Guardrail<br/>kiểm tra ID]
        G --> O[Dựng trích dẫn<br/>Tên video @ mm:ss + link]
    end
    Q --> H
    Q --> T
    S --> T
```

Agent không truy cập kho trực tiếp mà chỉ qua 4 tool. LLM chỉ trả về ID đoạn; hệ thống dựng timestamp và link, nên câu trả lời không thể chứa một timestamp không có trong đoạn đã truy xuất.

### 5.1 Xử lý transcript và truy xuất

| Bước | Quyết định thiết kế | Lý do |
| --- | --- | --- |
| Lấy transcript | youtube-transcript-api trước; không có phụ đề thì dùng faster-whisper, tối đa 15 phút audio trên CPU (`WHISPER_MAX_MINUTES`) | Phụ đề có sẵn nhanh và miễn phí; Whisper trên CPU chậm nên cần giới hạn |
| Làm sạch | Bỏ filler word, \[Music\], từ lặp; khôi phục dấu câu bằng deepmultilingualpunctuation, gán dấu theo thứ tự từ chứ không theo ký tự | Gán theo ký tự bị lệch khi model thêm dấu câu |
| Tách câu dự phòng | Nếu khôi phục dấu câu kém với tiếng Việt, tách câu theo khoảng lặng giữa các segment trên 1.5 giây, và ngắt khi câu dài quá 30 giây | Model dấu câu có rủi ro với tiếng Việt; phụ đề tự động chồng timestamp nên gần như không có khoảng lặng |
| Chia chunk | Khoảng 512 token, overlap khoảng 12%, trượt theo segment, không cắt giữa câu; video dưới 50 token vẫn thành một chunk | Đã so sánh 256, 512, 1024 trong notebook và chọn 512 |
| Embedding | BAAI/bge-m3 chạy local làm mặc định; OpenAI text-embedding-3-small là tuỳ chọn, giới hạn chi phí 1 USD | Miễn phí, đa ngôn ngữ, so nghĩa được xuyên tiếng Việt – tiếng Anh |
| Truy xuất | Hybrid dense + sparse trên Qdrant, lọc theo video\_id; reranker cross-encoder tắt mặc định (`USE_RERANKER=False`) | Sparse bắt tên riêng, thuật ngữ; dense bắt câu diễn đạt khác và câu hỏi khác ngôn ngữ. Bật reranker khi eval cho thấy có lợi |

### 5.2 Vòng lặp agent

1. Nhận câu hỏi và mô tả 4 tool, gửi cho LLM.
2. LLM chọn gọi tool hoặc trả lời luôn.
3. Nếu gọi tool: chạy tool, cắt bớt kết quả nếu quá dài, ghi trace, quay lại bước 2.
4. Dừng khi LLM trả lời hoặc chạm giới hạn bước (FR-18).
5. Guardrail kiểm tra mọi ID đoạn trong câu trả lời có thuộc các đoạn đã truy xuất; ID không hợp lệ thì bỏ, ý không còn trích dẫn thì bỏ. Hệ thống dựng `[Tên video @ mm:ss]` và link từ các ID còn lại.

RAG thường dùng chung bước 5 và chung phần dựng trích dẫn; chỉ thay bước 1–4 bằng một lần truy xuất và một lần gọi LLM. Khi LLM lỗi ở bất kỳ cấu hình nào, hệ thống chuyển sang extractive (NFR-09).

### 5.3 Tool của agent

| Tool | Đầu vào | Trả về | Dùng khi |
| --- | --- | --- | --- |
| `search_corpus` | query, video\_ids (tuỳ chọn), top\_k | Các chunk kèm ID đoạn, video\_id, start, end | Hầu hết câu hỏi nội dung |
| `list_videos` | topic (tuỳ chọn) | Danh sách video: id, tiêu đề, tóm tắt ngắn | "Video nào nói về X" (kết hợp với `search_corpus`) |
| `get_segment` | video\_id, start, end | Transcript đúng khoảng thời gian, kèm ID đoạn | Cần đọc kỹ hoặc kiểm chứng một đoạn |
| `get_video_summary` | video\_id | Bản tóm tắt tạo lúc nạp | Nắm nhanh nội dung cả video |

Kết quả của `list_videos` và `get_video_summary` không có ID đoạn, nên không thể được trích dẫn: tóm tắt chỉ giúp agent chọn chỗ để tìm, mọi khẳng định phải dựa trên transcript.

### 5.4 Dữ liệu

| Nơi lưu | Trường chính |
| --- | --- |
| Catalog SQLite, bảng videos | video\_id, title, channel, duration, url, language, summary, ingested\_at |
| Qdrant, payload mỗi chunk | video\_id, video\_title, source, chunk\_index, start, end, text; segments \[{start, end, text}\] (FR-29) |
| Trace, mỗi dòng JSONL | question, config, model, prompt\_version, các bước (tool, args, latency), tokens, cost\_usd, answer, citations (ID đoạn) |
| Eval, mỗi dòng JSONL | id, question, language, type, gold: danh sách {video\_id, start, end} (rỗng với câu ngoài kho), reference\_answer |

## 6. Kế hoạch đánh giá

Kiểm thử theo mô hình chữ V có bốn mức, mỗi mức đối chiếu với một tầng của tài liệu. Bộ eval là mức hệ thống, được dựng ở tuần 5 để đo baseline RAG thường; tuần 6 dùng chính bộ này để chứng minh agent tốt hơn (hoặc không) bằng số liệu.

### 6.1 Các mức kiểm thử

| Mức | Kiểm tra gì | Cách làm | Đối chiếu với |
| --- | --- | --- | --- |
| Đơn vị | cleaner, chunker, guardrail, dựng trích dẫn, từng tool | pytest với dữ liệu nhỏ, gồm trường hợp biên như video rất ngắn, ID không tồn tại | Thiết kế chi tiết (5.1–5.3) |
| Tích hợp | Nạp một playlist nhỏ end-to-end; RAG thường và agent loop với LLM giả | pytest với fixture, không gọi API thật | Kiến trúc (mục 5) |
| Hệ thống | Chất lượng truy xuất và câu trả lời trên cả kho | Bộ eval (6.2–6.4) | Yêu cầu chức năng và phi chức năng (mục 3, 4) |
| Chấp nhận | Luồng UC-02 và UC-03 trên kho thật | Chạy tay theo kịch bản demo | Use case (3.1, 3.2) |

### 6.2 Bộ câu hỏi eval

Khoảng 50 câu, lưu dạng JSONL trong repo, gồm cả tiếng Việt và tiếng Anh. Mỗi câu có: câu hỏi, ngôn ngữ, loại, danh sách các khoảng đúng (video và timestamp; rỗng với câu ngoài kho), đáp án tham chiếu. Có thể dùng LLM sinh nháp, nhưng mọi câu đều được tự kiểm tra trước khi đưa vào bộ. 5 câu đại diện các loại tạo thành smoke set.

| Loại | Tỉ lệ gợi ý | Ví dụ | Hành vi đúng | Yêu cầu kiểm |
| --- | --- | --- | --- | --- |
| Trong một video | ~35% | "Bài 3 định nghĩa attention thế nào?" | Trả lời đúng, trích đúng đoạn | FR-11, FR-14 |
| Tìm video | ~15% | "Video nào giảng về beam search?" | Chỉ đúng video và thời điểm | FR-12 |
| So sánh | ~15% | "Bài 2 và bài 5 giải thích tokenization khác nhau ra sao?" | Trích ít nhất một đoạn từ mỗi video | FR-13 |
| Tổng hợp | ~15% | "Các bài nói gì về overfitting?" | Gom ý từ nhiều video, mỗi ý có trích dẫn | FR-13, FR-14 |
| Chéo ngôn ngữ | ~10% | Hỏi tiếng Việt "quá khớp là gì?" về một video tiếng Anh giảng overfitting | Tìm đúng đoạn, trả lời bằng tiếng Việt | FR-09 |
| Ngoài kho | ~10% | Câu hỏi về chủ đề không có trong kho | Từ chối, không bịa | FR-15 |

### 6.3 Chỉ số

| Nhóm | Chỉ số | Cách đo |
| --- | --- | --- |
| Truy xuất | Recall@k mức video và mức đoạn, MRR | Đoạn trả về có trùng một khoảng đúng không. Không gọi LLM nên chạy miễn phí |
| Câu trả lời | Độ chính xác trích dẫn | Timestamp được trích có nằm trong một khoảng đúng không |
| Câu trả lời | Faithfulness, độ đúng so với đáp án | LLM làm giám khảo (có thể dùng model rẻ hơn); tự chấm tay 20 câu để kiểm tra giám khảo |
| Câu trả lời | Tỉ lệ từ chối đúng | Trên nhóm câu ngoài kho |
| Chi phí, tốc độ | Số lần gọi tool, độ trễ, chi phí mỗi câu | Đọc từ trace |

### 6.4 Cấu hình so sánh

1. Baseline: RAG thường, một lần truy xuất (chế độ mặc định), không agent.
2. Agent với 4 tool.
3. Ablation: chỉ dense so với hybrid; có và không reranker. Đo bằng chỉ số truy xuất nên không tốn chi phí LLM.

Kết quả ablation truy xuất (Nov 8, 2026, 45 câu có đáp án, `eval/results/retrieval.md`): Recall@5 dense 79%, hybrid 73%, sparse 64%; câu chéo ngôn ngữ dense 100%, hybrid 60%, sparse 0%. Vì vậy chế độ mặc định của FR-09 là dense; hybrid và sparse vẫn giữ để đo lại khi bộ câu hỏi hoặc kho thay đổi.

Chỉ so sánh câu trả lời (tốn chi phí) giữa baseline và agent. Ước tính mỗi lần chạy đủ bộ eval khoảng 4 USD; dự kiến chạy đủ 2 lần, các lần sửa code dùng smoke set. Kết quả là một bảng so sánh các cấu hình theo chỉ số ở 6.3, đặt trong README. Một tập con khoảng 10 câu chạy trong pytest chỉ với chỉ số truy xuất, không gọi LLM (FR-21).

## 7. Kế hoạch triển khai

Sản phẩm làm trong 7 tuần, chia hai giai đoạn: tuần 1–3 dựng pipeline (đã qua checkpoint), tuần 4–7 làm agentic RAG có eval. Thứ tự xây: RAG thường trước (baseline, dùng chung hybrid, trích dẫn, extractive, trace với agent), agent sau. Không còn cổng kiểm tra: agent là mục tiêu đã chốt (Oct 25, 2026). RAG thường là lưới an toàn: trường hợp xấu nhất (hết thời gian hoặc ngân sách) vẫn có một sản phẩm hoàn chỉnh có eval và demo.

```mermaid
flowchart TD
    W13["Tuần 1–3 ✅<br/>Transcript, làm sạch, chunk, bge-m3, Qdrant"] --> W4
    W4["Tuần 4<br/>Catalog + nạp playlist (FR-01, FR-07)"] --> W5
    W5["Tuần 5<br/>RAG thường làm baseline (FR-26): hybrid,<br/>trích dẫn qua ID, extractive, trace<br/>+ bộ eval 50 câu, đo baseline"] --> W6
    W6["Tuần 6<br/>Agent 4 tool + tóm tắt video<br/>+ so sánh với baseline"] --> W7
    W7["Tuần 7<br/>UI + deploy HF Spaces + README có bảng eval"]
```

Nếu agent không hơn baseline, kết quả đó vẫn được báo cáo trong README kèm phân tích từ trace. Việc tồn của tuần 1–4 được dọn trong tuần 5.

Dời sang "để sau" ngay từ đầu (chỉ làm nếu dư thời gian): FR-24, FR-16, FR-10 (reranker), FR-29. Nếu vẫn trễ, cắt tiếp FR-23 (dùng link trên CLI thay UI). Agent (FR-18, FR-27, FR-28) và RAG thường (FR-26) không nằm trong thứ tự cắt; nếu agent không kịp, demo và README dùng RAG thường.

Deploy: Hugging Face Spaces (Docker) + Qdrant Cloud. Video được nạp từ máy phát triển lên Qdrant Cloud, vì YouTube hay chặn IP của máy chủ cloud. Trên Space, Streamlit gọi thẳng pipeline (mỗi Space chỉ mở một cổng); FastAPI dùng khi chạy local. Dự phòng khi trình bày trực tiếp: chạy trên laptop qua Cloudflare Tunnel. README luôn có video demo 2 phút, phòng khi Space đang ngủ.

## 8. Rủi ro và câu hỏi mở

Rủi ro lớn nhất là thời gian: dự án chạy song song với học kỳ, việc làm thêm và xin vào lab, nên phạm vi Must phải giữ nhỏ và đi theo thứ tự xây ở mục 7.

| Rủi ro | Ảnh hưởng | Phương án |
| --- | --- | --- |
| Thiếu thời gian | Agent làm dở, không có gì để demo | RAG thường xây trước làm lưới an toàn; dời FR-24, FR-16, FR-10, FR-29 sang "để sau"; cắt theo thứ tự ở mục 7 |
| Trích dẫn sai mà không bị phát hiện | Mất điểm khác biệt chính của sản phẩm | LLM chỉ trả ID đoạn, hệ thống dựng timestamp (NFR-01) |
| Câu trả lời dựa trên tóm tắt thay vì transcript | Khẳng định không có timestamp, có thể bịa | Tóm tắt không có ID nên không trích được; mọi khẳng định phải từ transcript (FR-28) |
| Transcript tiếng Việt nhiều lỗi nhận dạng | Truy xuất kém, trích sai | Ưu tiên video có phụ đề; đo riêng trên câu hỏi tiếng Việt; fallback tách câu theo khoảng lặng (FR-04) |
| Agent lặp vòng hoặc gọi sai tool | Chậm, tốn tiền, trả lời sai | Giới hạn bước (FR-18); đọc trace để sửa mô tả tool |
| Agent không hơn baseline | Mất câu chuyện "agent tốt hơn" | Chọn kho có chủ đề lặp giữa các bài; nếu vẫn không hơn, báo cáo kết quả kèm phân tích |
| LLM giám khảo chấm lệch | Kết luận eval sai | Chấm tay 20 câu để đối chiếu |
| Chi phí API vượt 20 USD | Phải dừng chạy eval | Trần chi tiêu trên Console; smoke set 5 câu; ablation truy xuất miễn phí; `effort: low`; đo chi phí mỗi câu từ baseline |
| API LLM lỗi lúc demo | App báo lỗi trắng | Extractive (NFR-09) |
| Demo công khai bị lạm dụng; YouTube chặn IP máy chủ | Tốn tiền; không nạp được video | Demo chỉ hỏi trên kho nạp sẵn, key có trần chi tiêu, giới hạn câu mỗi phiên (NFR-10) |

Câu hỏi đã chốt trước khi bắt đầu tuần 4:

- [x] Chọn kho video: 10–20 video bài giảng ML/DL, tiếng Việt và tiếng Anh, có phụ đề và giấy phép cho phép dùng lại (danh sách video cụ thể chọn trong tuần 4)
- [x] Ngân sách API cho cả giai đoạn 2: 20 USD, đặt trần chi tiêu trên Console
- [x] Câu hỏi bằng tiếng Việt và tiếng Anh, có câu hỏi chéo ngôn ngữ
- [x] Deploy: Hugging Face Spaces (Docker) + Qdrant Cloud; dự phòng laptop + Cloudflare Tunnel
