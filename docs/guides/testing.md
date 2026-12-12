# Kiểm thử AI Cloud-First

Chạy từ checkout AI với Python3.12 và dependency đã khóa:

```powershell
uv sync --locked --group dev
uv run ruff check .
uv run pytest -q -m "not integration and not cloud and not real_model and not database"
```

Không cần torch, Hugging Face hay model cache. `uv run pytest` có thể skip các ca
opt-in; phải đọc số skip và kết quả từng bộ riêng trước khi tuyên bố nghiệm thu.
Key được cấu hình không tự bật cloud test; `RUN_CLOUD_TESTS=1` là opt-in riêng.

## PostgreSQL/Prisma thật

Backend sở hữu schema. Tạo DB dùng một lần, áp dụng toàn bộ Prisma migrations từ
Backend rồi cấu hình `PRISMA_TEST_DATABASE_URL` trỏ đúng DB test. Không dùng DB nhóm,
không chạy `scripts.db.bootstrap` thay thế Prisma cho nghiệm thu migration Gemini.

```powershell
uv run pytest tests/persistence/test_board_index_prisma.py tests/persistence/test_reindex_board_database.py -vv
```

Fixture tạo FKs User/Workspace/Board bằng UUID riêng rồi dọn dữ liệu của chính nó.
Các test legacy dùng `TEST_DATABASE_URL` còn dành cho schema bootstrap cũ; chúng
không thay thế các ca Prisma trên. Không đặt URL runtime của nhóm vào biến test.

## Tika native thật

```powershell
uv run python -m scripts.ingestion.run_tika
# Trong terminal khác:
uv run pytest tests/ingestion/extraction/test_integration_tika.py -vv
```

Launcher tìm Java và Tika JAR trong `~/Tools/Java`, `~/Tools/Tika`; có thể truyền
`--java`, `--jar`, `--port`. Endpoint mặc định `http://127.0.0.1:9998` hoặc
`TIKA_SERVER_ENDPOINT`. PDF/DOCX thực sự qua Tika; TXT/MD đọc UTF-8 trực tiếp.

## Gemini thật và reindex PDF/DOCX

Đặt `GEMINI_API_KEY` trong `.env` local bị ignore, không gửi hoặc commit key.
Nạp `PRISMA_TEST_DATABASE_URL` riêng; khởi động Tika trước. Các test chỉ gửi tài
liệu mẫu tổng hợp được tạo bằng Python, không gửi dữ liệu thật của nhóm.

```powershell
$env:RUN_CLOUD_TESTS = "1"
uv run pytest tests/embedding/test_gemini_cloud.py tests/ingestion/workflow/test_pipeline_smoke_db.py -vv -rs
Remove-Item Env:RUN_CLOUD_TESTS
```

Bộ smoke kiểm tra model/1024/L2 và document/query retrieval, rồi reindex hai tài
liệu PDF/DOCX từ fingerprint cũ bằng Tika+Gemini+Prisma thật và hỏi nội dung biết
trước. Thiếu key/DB sẽ báo skip, không phải đạt nghiệm thu. Lỗi quota/provider là
FAIL; adapter chỉ retry hữu hạn429/5xx, không đổi model. Không dump SDK exception
hoặc cấu hình private vào log chia sẻ. Muốn nghiệm thu phải ghi SHA, phiên bản,
lệnh/exit code và phân biệt mock/cloud/DB/Tika thật trong evidence.
