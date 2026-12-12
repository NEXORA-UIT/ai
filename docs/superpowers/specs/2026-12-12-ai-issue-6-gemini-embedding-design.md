# AI #6 — Gemini embedding và lập chỉ mục lại theo board

Trạng thái: **APPROVED trong chat ngày 2026-12-12; Task1–3 đã test/review, gồm5ca DB thật trên PostgreSQL17.12/pgvector0.8.7 native. Task4–5 chưa bắt đầu**.

Issue: https://github.com/NEXORA-UIT/ai/issues/6

## 1. Mục tiêu và quyết định đã xác nhận

Thay embedding local bằng Gemini để giảm tài nguyên máy, giữ luồng upload → lập chỉ mục → tìm đoạn tài liệu liên quan. Giữ file gốc và lập chỉ mục lại tài liệu cũ bằng lệnh bảo trì chủ động, chạy từng board. Cho phép tạm ngưng hỏi đáp tài liệu của board đang xử lý; tạo/sửa/kéo card tiếp tục bình thường. Không tự lập chỉ mục lại khi khởi động server.

Đây là thay nền truy xuất, chưa phải đợt hoàn thiện toàn bộ AI Assistant. Làm từng phần, kiểm thử có bằng chứng, review trước mỗi commit; push/PR cần chỉ thị riêng.

## 2. Phạm vi

- Gemini embedding cho cả ingestion và câu hỏi; tiktoken cho chunking.
- Gỡ model local, cross-encoder và dependency nặng sau khi chuyển hết caller runtime, CLI và evaluation.
- Dense cosine + BM25 + RRF, lấy top-k trực tiếp từ kết quả fusion.
- Fingerprint, SQL adapter dùng DB Prisma, lọc board và tài liệu chưa xóa.
- Lệnh bảo trì một board, giữ danh tính tài liệu và nguồn file gốc.
- API trả trạng thái rõ khi KB đang bảo trì; ghi contract bàn giao Backend.

Ngoài phạm vi: đổi chat/agent sang Gemini và LLM fallback (#7), lifecycle API/citation mới (#8), KB UI, GitHub tools, SSE/HITL, Langfuse/golden dataset 25 câu, dịch vụ job nền, tái lập chỉ mục không downtime. Lệnh bảo trì ở đây không phải sản phẩm Nexora CLI thuộc phase bonus.

## 3. Hướng đã chọn và phương án khác

Đã chọn: giữ file gốc, chủ động chạy từng board, tạm dừng hỏi đáp trong lúc xử lý. Upload lại thủ công không đáp ứng quyết định giữ dữ liệu; tự chạy khi startup có thể gọi API lặp; duy trì hai thế hệ chỉ mục song song làm tăng phạm vi quá mức nhu cầu demo.

Các chi tiết kỹ thuật dưới đây là **đề xuất của người triển khai**, chưa coi là quyết định người dùng đã duyệt.

## 4. Embedding và chunking

| Thuộc tính | Giá trị đề xuất |
| --- | --- |
| Model cố định | `gemini-embedding-001` |
| SDK | `google-genai`, khóa phiên bản thực tế trong `uv.lock` |
| Dimension | `output_dimensionality=1024` |
| Normalization | L2 cho mọi vector document/query; hữu hạn, khác zero, đúng 1024; sai số norm `1e-4` |
| Task | document `RETRIEVAL_DOCUMENT`; câu hỏi `RETRIEVAL_QUERY` |
| Tokenizer | `tiktoken`, encoding `cl100k_base` |
| Chunk | tối đa 512 token; overlap mục tiêu 64 token, có thể ít hơn tại biên tài liệu/đoạn |
| Retry | tối đa 3 lần gọi tổng cộng; chỉ HTTP 429 hoặc 500–599; chờ 1s rồi 2s |
| Timeout | tối đa 15s/lần; ngân sách 50s cho một batch embedding gồm retry; không giới hạn cả lệnh bảo trì ở 50s |
| Batch | mặc định 8 chunk/lần; tài liệu xử lý tuần tự |

Không fallback model embedding. Timeout/lỗi mạng hoặc 4xx khác trả lỗi có kiểm soát, không đổi model. Tắt retry ngầm của SDK để không nhân số lần gọi; deadline còn lại phải giới hạn cả thời gian chờ lẫn request.

Giữ protocol `Embedder`: `embed_chunks` tạo document embeddings; bổ sung `embed_query(text: str) -> list[float]` để task type của query không bị dùng nhầm. `embed_texts` vẫn mang nghĩa document để các caller cũ chuyển dần có kiểm soát.

Giữ cách chunk theo offset ký tự trong cleaned text hiện có: `content == cleaned_text[start_offset:end_offset]`; không decode các lát token tùy ý có thể làm hỏng ký tự tiếng Việt/emoji. Tokenizer không thêm special tokens, không cắt ngầm đầu vào; chuỗi trông giống special token được coi là văn bản thường. PDF/DOCX giữ Tika; MD/TXT đọc UTF-8 trực tiếp. Giữ page metadata nếu extractor thực sự có, không bịa page cho TXT/MD.

## 5. Fingerprint và kết quả tìm kiếm

Giữ các khóa metadata cũ mà reader đang dùng (`model_id`, `model_revision`, `dimension`, `normalized`) và bổ sung `embedding_provider`, `task_profile`, `tokenizer_name`, `tokenizer_revision`, `chunk_size`, `chunk_overlap`, `chunking_version`.

- `model_revision = "gemini-embedding-001:retrieval-v1"` là version contract ứng dụng, **không phải** cam kết về revision weights của cloud.
- `task_profile = "document:RETRIEVAL_DOCUMENT/query:RETRIEVAL_QUERY"`.
- `tokenizer_name = "cl100k_base"`; revision ghi phiên bản tiktoken đã khóa; chunking version tăng `2.0.0`.
- Document/query dùng cùng embedding contract; task document/query là cặp có chủ đích. Dense và BM25 chỉ đọc tài liệu READY, `deleted_at IS NULL`, đúng board và toàn bộ fingerprint liên quan.
- Giữ vector(1024), cosine `<=>`, HNSW `vector_cosine_ops`; không dùng BGE dù cũng 1024 chiều.

Gỡ cross-encoder, xếp hạng bằng RRF hiện có với `k=60`, candidate pool tối đa 20, top-k tối đa 5; tie-break bằng document_id/chunk_index ổn định. Giữ field `rerank_score` trong response hiện tại dưới dạng compatibility alias của `rrf_score`, ghi rõ không còn là điểm cross-encoder. Không đổi public response schema hoặc thêm API lifecycle mới trong #6.

## 6. Lệnh bảo trì và file gốc

Giao diện dự kiến:

```text
uv run python -m scripts.db.reindex_board --board-id <uuid> --sources <manifest.json> --check
uv run python -m scripts.db.reindex_board --board-id <uuid> --sources <manifest.json>
```

Manifest do người vận hành chuẩn bị từ file gốc của Backend; không commit nội dung/đường dẫn thật:

```json
{"documents": [{"document_id": "<uuid>", "path": "D:/kb-export/original.pdf"}]}
```

Đề xuất bản đầu đọc file local đã export/mount từ storage Backend. R2 cần Người 1 cung cấp bản export; không tự thiết kế endpoint internal mới hoặc cho AI tải URL tùy ý. Bản export là bản sao vận hành, không thay thế `storage_key` gốc trong DB.

Luồng chính:

1. `--check` không ghi DB, không gọi Gemini; liệt kê tài liệu chưa xóa của đúng board, kiểm tra manifest đủ/không thừa ID, file đọc được, tên/size/checksum khớp DB và schema cần thiết đã có. Board rỗng trả thành công, không làm gì.
2. Lệnh thực thi lấy exclusive PostgreSQL advisory lock theo board, chạy lại preflight và kiểm tra credential/model bằng một request nhỏ trước khi thay dữ liệu. Lock dùng connection riêng, không giữ transaction DB dài trong lúc gọi Tika/Gemini.
3. Trong transaction ngắn, gắn `documents.metadata.index_migration` cho danh sách tài liệu đích: `{run_id, state:"pending", target_fingerprint}`. Đây là marker bền vững để không mở lại KB khi lệnh bị dừng giữa chừng; không tạo bảng mới.
4. Đọc file gốc, chạy lại extraction/chunking/embedding tuần tự. Giữ `document_id`, `board_id`, `uploaded_by`, `file_name`, `storage_key` và checksum file gốc. Dùng processing token hiện có; không đổi source key thành đường dẫn export. Thay chunks + fingerprint + READY nguyên tử cho từng tài liệu; chunk ID có thể thay đổi.
5. Sau khi toàn bộ tài liệu đích READY và fingerprint đúng, đánh dấu các migration marker `complete` trong một transaction ngắn. In tổng số thành công và mở lại hỏi đáp.

Lệnh không tự retry toàn bộ thao tác hoặc xóa file. Nếu một tài liệu lỗi, dừng với exit code khác 0, báo document ID và giữ marker chưa complete; chạy lại cùng lệnh sẽ xử lý lại danh sách từ file gốc, không tạo document mới. Có thể dùng reclaim token khi đã giữ exclusive board lock. Chưa xây resume theo từng checkpoint, scheduler hoặc rollback toàn board. Preflight thiếu file không sửa DB. Cần backup DB trước lần chạy trên dữ liệu nhóm.

## 7. Tạm ngưng KB theo board

Đề xuất dùng cùng key advisory lock ổn định từ SHA-256 của chuỗi UTF-8 `nexora:kb-index:<board_uuid_canonical>` (UUID chữ thường có dấu gạch ngang; 8 byte đầu đọc big-endian signed int64), không dùng `hash()` của Python.

Các đường truy xuất document và ingest thường lấy shared lock trong thời gian làm việc, kiểm tra marker bền vững; lệnh reindex lấy exclusive lock. Dùng try-lock: có request đang chạy thì lệnh báo board đang bận để chạy lại; không đợi vô hạn. Không lồng nhiều guard/connection trong cùng call chain. Lệnh reindex gọi pipeline nội bộ với lock đã sở hữu.

Trong khi exclusive lock đang giữ hoặc còn marker chưa complete:

- `/v1/search`, `/v1/answer`, tool tìm tài liệu của agent phải báo `503` với `detail.code = "KB_REINDEXING"`, `detail.message = "Knowledge base is being reindexed. Please try again later."`; không biến thành kết quả rỗng hay câu trả lời không tìm thấy.
- Endpoint agent chặn trước khi gọi LLM nếu board đang bảo trì để lỗi không bị runner nuốt. Tạm chặn toàn bộ request agent trên board đó trong #6 là lựa chọn đơn giản; không xây bộ định tuyến chỉ-chat-card riêng.
- Đề xuất tạm chặn upload/retry/delete KB của cùng board để danh sách nguồn không đổi trong bảo trì. Backend kiểm tra trước khi thay record/file; card APIs không bị chặn. Endpoint lifecycle chưa có thuộc phần bàn giao, không xây chúng trong #6.
- Board khác không bị khóa. Khởi động lại service không xóa marker và không tự reindex.

Board còn tài liệu READY fingerprint cũ nhưng chưa từng bảo trì trả `503` mã `KB_REINDEX_REQUIRED` khi hỏi tài liệu; không báo tài liệu không tồn tại. Sau lần chuyển thành công, upload mới dùng Gemini bình thường.

## 8. DB, cấu hình và phối hợp Người 1

- Dùng PostgreSQL 17/pgvector chung port 5432; Prisma sở hữu schema/migration. Python không chạy bootstrap tạo lại bảng trên DB nhóm.
- Cast tham số status `::"DocumentStatus"` trong INSERT/UPDATE/comparison; áp dụng board/deleted/fingerprint filters cho cả dense và BM25. Giữ metadata lạ khi cập nhật, đặc biệt marker migration.
- `GEMINI_API_KEY` chỉ ở AI service. Mẫu env giữ `DATABASE_URL`, `EXPRESS_BASE_URL=http://127.0.0.1:3000`, `BACKEND_INTERNAL_URL` và `INTERNAL_SERVICE_KEY` theo PR #5; không đổi precedence provider trong #6.
- Giữ schema Prisma được bàn giao làm nguồn chuẩn; audit tài liệu đang có trong DB dùng chung và DB AI cũ trước execution. Lệnh này reindex record đã có trong DB chung; chuyển record từ DB cũ sang DB chung là bước bàn giao Người 1, không âm thầm bỏ qua.
- Người 1 cần bàn giao schema đã migrate, dữ liệu gốc/export, backup, và tích hợp advisory lock/marker/error code ở KB proxy. Nếu chưa có thì unit/mock có thể chuẩn bị sau duyệt; chưa nghiệm thu DB/E2E hay đóng issue.

## 9. Tiêu chí hoàn thành và bằng chứng

1. Vector document/query thật đúng model, task type, 1024 chiều, L2 norm; test retry/timeout có giới hạn.
2. Unicode chunk ≤512 token, overlap mục tiêu64, source/page/offset đúng; PDF/DOCX qua Tika, TXT/MD UTF-8.
3. Không trộn fingerprint BGE/Gemini hoặc tài liệu đã xóa; query luôn đúng board, dense/BM25 cùng bộ tài liệu hợp lệ.
4. Một board có ≥2 tài liệu cũ được reindex giữ ID/file/key; board khác không đổi. Trong lúc chạy trả trạng thái bảo trì; hoàn tất tìm lại được bằng nội dung đã biết. Chạy lại không nhân document/chunk_index.
5. Test chạy với Prisma migration trên DB test riêng, không dùng bootstrap AI thay cho schema Backend; có smoke Gemini thật riêng biệt với mock. Nếu thiếu key/DB/Tika/file export, ghi blocked/skip, không ghi PASS giả.
6. Startup và caller ingestion/retrieval/answer/agent/evaluation không tải torch/BGE/cross-encoder. `uv run ruff check .`, format changed Python và `uv run pytest` đạt; dependency audit trước commit, reviewer xác nhận đúng SHA và bằng chứng.

Không dùng ngưỡng Golden Dataset 25 câu của WS-5 làm điều kiện cho #6; smoke retrieval phải tìm đúng đoạn của bộ mẫu nhỏ đã xác định.

## 10. Xác minh tài liệu cloud

Tra cứu ngày 2026-12-12: tài liệu Google vẫn liệt kê `gemini-embedding-001`, SDK `google-genai` có `embed_content` và `output_dimensionality`. Đây là xác minh tài liệu, chưa chứng minh quota/key của nhóm gọi được 1024 chiều; phải smoke thật khi triển khai. Không tự đổi model khi unavailable.

- https://ai.google.dev/gemini-api/docs/embeddings (task types, dimensionality, normalization)
- https://googleapis.github.io/python-genai/ (Embed Content, client lifecycle)

## 11. Duyệt

Người dùng đã duyệt spec và plan riêng ngày 2026-12-12, gồm tạm khóa các thao tác KB/agent khi bảo trì; yêu cầu bắt đầu Task1, test có bằng chứng và review trước commit. Chưa cho phép push/PR.

Ruling Task1: cache adapter facade, tạo/đóng SDK sync+async client theo request trong cùng event loop để enforce cancellation và tránh tái sử dụng transport qua loop đã đóng. Quyết định sản phẩm giữ nguyên.
