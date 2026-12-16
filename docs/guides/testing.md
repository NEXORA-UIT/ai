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

## Gemini embedding thật và reindex PDF/DOCX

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
FAIL; adapter chỉ retry hữu hạn 429/5xx, không đổi model. Không dump SDK exception
hoặc cấu hình private vào log chia sẻ. Muốn nghiệm thu phải ghi SHA, phiên bản,
lệnh/exit code và phân biệt mock/cloud/DB/Tika thật trong evidence.

## Gemini LLM smoke

Default RAG/Agent use Gemini only. Configure `GEMINI_API_KEY` in the private `.env`
and keep `GEMINI_CHAT_MODEL=gemini-4-hydrogen`. A key alone never enables these
live tests. In a dedicated terminal, explicitly opt in:

```powershell
$env:RUN_CLOUD_TESTS = "1"
uv run --locked --env-file .env pytest tests/providers/llm/test_cloud_smoke.py -q --tb=short
$env:RUN_CLOUD_TESTS = "0"
```

The two tests call Google with synthetic document/card data and the real
source/reference validators. Backend/DB/Tika are fixtures, not live integrations.
They retain medium thinking, the 30-second active LLM budget and the default
Agent limits. They do not retry or switch models/providers on failure.

Optional `NEXORA_LLM_SMOKE_REPORT_DIR` stores sanitized status, SDK/model metadata,
attempt counts and latency; use an ignored local folder such as
`docs/evidence/2026-12-13-ai-issue-7/raw/cloud-smoke`. It does not store model
answers, native signatures, headers or keys. Timeout, quota, 503 and missing model
access must be reported as actual FAIL/BLOCKED; do not substitute mocks for PASS.

Run offline with `RUN_CLOUD_TESTS=0`. Cold-process import/health tests also check
that provider imports create no clients. The unchanged legacy DeepSeek/Groq
smoke tests have their own flags and are not default-service acceptance tests.

## Gemini diagnostic timing logs

Set `GEMINI_DIAGNOSTICS=1` server-side to enable one INFO JSON summary per model
attempt on `uvicorn.error.nexora.llm.gemini`. Default is 0; Compose forwards the flag.
The current developer worktree can opt in through its ignored private `.env`.
Restart the service after changing its environment; loading the file is still
owned by the existing entrypoint, not the adapter.

Each summary has a random per-attempt ID, request kind, fixed model/thinking,
remaining attempt timeout, elapsed milliseconds, outcome, optional HTTP status,
failure stage, last observed network phase and bounded phase timings. It never
stores/logs prompts, answers, tools/results, headers, URLs, credentials, exception
text or native signatures. Logger failure does not replace completion/errors.

Phases cover serialization, client setup, TCP connect, TLS, request headers/body,
response-header wait/body read, SDK generation, parse and cleanup. Generation
contains network/SDK time: do not sum all overlapping phase durations. Missing
network phases mean unavailable observations (e.g. injected transport/trace),
not zero latency. Mock transports do not naturally emit TCP/TLS trace events.
Cancellation is logged as cancelled; use the existing public model_timeout or
caller context to distinguish deadline expiry from other cancellation.

The hooks do not change model, MEDIUM profile, 30s shared active budget, tool
policy, SDK attempts 1, or no-fallback behavior. A custom client factory that
replaces the supplied event hooks cannot provide complete network timings.

Example local startup with the flag in `.env` (the key stays server-side):

```powershell
uv run --locked --env-file .env uvicorn src.main:app --host 127.0.0.1 --port 8000
```
