# Task3 — Retrieval/SQL và bảo trì board

Base `fd069c5`, nhánh `feat/ws2-gemini-embedding`.

**Cập nhật: gate DB đã được giải tỏa bằng PostgreSQL17/pgvector native.** Xem `native-pg17-results.md`:5testDB thật PASS và fullsuite690passed/37skipped. Nội dung phía dưới giữ lịch sử lần commit53dd9e3 khi còn BLOCKED; không phải trạng thái DB hiện tại. Chưa đóng issue#6, chưa push/PR. Lệnh reindex thuộc Task4 chưa viết.

## Phần code

- Fingerprint Gemini/provider/task pair/tokenizer revision/chunk512-overlap64/version2.0.0. Writer lưu metadata đầy đủ; dense/BM25 cùng lọc board, READY, deleted_at và toàn fingerprint. Cast status sang Prisma `::"DocumentStatus"`.
- Top-k từ RRF, tie-break document_id/chunk_index/chunk_id. Không gọi CrossEncoder ở retrieval, answer/agent/evaluation hoặc warmup; `rerank_score` giữ làm compatibility alias. Legacy evaluation variantC không còn chứng minh lợi ích cross-encoder, chỉ là alias chọn RRF top-k.
- Shared read/exclusive reindex PostgreSQL advisory lock, key SHA256 theo spec, try-lock; control connection autocommit, reentrant theo context, không giữ transaction trong cloud/LLM work. Cleanup luôn thử đóng connection; không che lỗi gốc.
- Pending marker trong documents.metadata chặn sau restart; legacy READY fingerprint không tương thích trả KB_REINDEX_REQUIRED, không giả thành corpus rỗng.
- API search/answer/agent/upload chặn trước cloud/runner/stage file, trả503 với code/message. Core retrieval/answer/agent/ingestion cũng có guard, không chỉ API wrapper.

## Test và review

| Lượt | Kết quả thực tế |
| --- | --- |
| New tests trước implementation | exit1,13 failed: thiếu guard, SQL chưa đầy đủ và vẫn gọi cross-encoder |
| Core guard/API/SQL/RRF sau implementation | exit0,13 passed |
| Full suite lần đầu | exit1,664 passed/8 failed/37 skipped: assertions cũ còn đòi rerank model |
| Sau cập nhật contract tests | exit0,679 passed/42 skipped trong53.32s |
| Review cleanup regression trước fix | exit1,6 failed: unlock/close che mất lỗi gốc hoặc ra raw OperationalError |
| Full suite sau review fix | exit0,685 passed/42 skipped trong63.83s |
| Ruff toàn repo sau format | exit0,All checks passed |
| Format changed Python | exit0; kiểm tra30file Python thay đổi/mới |
| `uv lock --check` và `git diff --check` | exit0 |
| Dependency audit | exit1,30 advisories baseline ở filelock4.2.4; không đổi dependency/lockfile trong Task3 |

Reviewer độc lập `review_ai6_task3` tìm một lỗi P2: cleanup DB ở finally làm mất abstraction DatabaseConnectionError và có thể che maintenance/body errors. Đã quan sát6testRED rồi sửa: giữ exception đang có, best-effort unlock/close, chỉ phát503DB-unavailable nếu chưa có lỗi gốc. Toàn suite685pass sau fix. Không có finding normal-path khác theo reviewer; reviewer chưa xác minh DB thật.

Unit tests callers thay control-DB I/O bằng connection double trong tests/conftest.py, vẫn chạy guard thật. Persistence guard tests tự inject state; các test đánh dấu database không dùng substitute này. Đây không phải chứng cứ PostgreSQL concurrency/schema hoạt động thật.

Raw logs: `raw/task3-red.log`, `task3-core-green.log`, `task3-review-red.log`, `task3-final-suite.log`, `task3-prisma-blocked.log`, `task3-final-ruff.log`, `task3-format.log`. Audit: `task3-audit.json`.

## DB integration từng bị chặn — đã được giải tỏa, giữ lịch sử

Đã viết5test thật trong `tests/persistence/test_board_index_prisma.py`:

1. Hai connection/context độc lập: shared/exclusive cùng board loại trừ nhau, board khác hoạt động, release cho lần tiếp theo.
2. Pending marker bền vững trên DB sau connection trước đã đóng.
3. Legacy READY yêu cầu rebuild.
4. Dense và corpus cùng loại BGE cùng1024 chiều, soft-deleted, board khác, FAILED, tokenizer revision cũ.
5. Document writer chạy trên enum Prisma và metadata được reader chấp nhận.

`uv run pytest tests/persistence/test_board_index_prisma.py -q -rs` → **5 SKIPPED**, thiếu PRISMA_TEST_DATABASE_URL đã migrate. Đây là BLOCKED, không phải5PASS.42skip trong suite =37baseline +5ca này.

Đã thử khởi động Docker Desktop bằng Start-Process Hidden; Engine vẫn trả500 qua cả API v1.56 và v1.45. Máy có postgresql-x64-18 đang chạy/port5432; vector.control không có ở thư mục cài PG18 đã kiểm tra. Không thay cấu hình dịch vụ/native DB và không chạy test ghi vào DB nhóm. Chưa chuẩn bị được PostgreSQL17/pgvector test riêng.

Backend PR14 vẫn OPEN, SHA ứng viên quan sát `e3ed6c5324e632c6306e0b298202e3a38ebbaf08`; chưa coi là schema/contract đã merge. Không dùng bootstrap_dev_db.sql thay schema Prisma để biến gate này thành xanh.

Để hoàn tất: khôi phục Docker Engine; bàn giao Backend migrations; tạo DB disposable riêng bằng Prisma migrations, đặt PRISMA_TEST_DATABASE_URL rồi chạy5test trên. Ghi SHA schema/server version/commands và sửa lỗi nếu có. Không được đánh dấu Task3 complete trước bước này.

## Rulings

- Giữ tên hàm/schema/field legacy ở boundary để tránh đổi public contract trong #6; thực thi runtime dùng RRF, không model fallback/rerank ngầm.
- Guard core dùng decorator synchronous; HTTP handler dùng explicit context để giữ annotations/Pydantic interface và mapper503.
- Chỉ chuẩn bị seam exclusive lock/marker cho Task4, không thêm scheduler/maintenance API hoặc tự bật bảo trì.
- Bản commit local này lưu tiến độ code đã test/review, không xác nhận nghiệm thu SQL/lock trên PostgreSQL thật.
