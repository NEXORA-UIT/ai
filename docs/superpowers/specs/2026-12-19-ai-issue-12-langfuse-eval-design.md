# Thiết kế kỹ thuật `NEXORA-UIT/ai#12` — Langfuse Runtime Tracing và Đánh giá RAG (Golden Dataset 25 câu)

- **Ngày:** 2026-12-19
- **Nhánh:** `feat/ws5-langfuse-eval` (tách từ `staging` tại `18b9a02`)
- **Issue liên quan:** `NEXORA-UIT/ai#12` (đối chứng A/B `thinking_level=LOW` vs `MEDIUM` trên `gemini-3.5-flash-lite`)
- **Trạng thái:** Bản nháp chờ người dùng duyệt trước khi viết implementation plan

---

## 1. Mục tiêu và ranh giới

- Gắn **Langfuse v4 OTLP/HTTP JSON tracing** (không cài thêm SDK nặng) vào luồng runtime `/v1/answer`, `/v1/agent/chat`, và `/v1/agent/chat/stream` để đo `embedding_ms`, `retrieval_ms`, `llm_ttft_ms`, `e2e_ms` mà không làm sập request khi thiếu key/lỗi mạng và không lộ credential.
- Xây **Golden Dataset 25 câu** tái lập được tại `evaluation/golden/nexora_srs/` (`20` answerable + `5` negative/unanswerable) có manifest SHA-256, ground truth và expected sources; giữ nguyên `evaluation/golden/synthetic/` cũ.
- Bổ sung bộ metric tất định (`Context Precision@3`, `Negative Refusal Rate`, `Answer Relevance`) kết hợp metric sẵn có (`Recall@3`, `Hit Rate@3`, `Faithfulness`, `Latency p50/p95`).
- Chạy benchmark đối chứng A/B thật (`thinking_level=LOW` vs `MEDIUM`) qua `gemini-embedding-001` + hybrid BM25/dense cosine/RRF in-memory + `gemini-3.5-flash-lite` và lưu kết quả (`scorecard.json`, `report.md`, `cases_low.csv`, `cases_medium.csv` chuẩn UTF-8 BOM cho Excel).

---

## 2. Langfuse Runtime Tracing (`src/observability/langfuse_trace.py`)

### 2.1. Cấu hình & quyền riêng tư
- Tái sử dụng chuẩn OTLP/HTTP JSON (`/api/public/otel/v1/traces`, header `x-langfuse-ingestion-version: 4`, auth Basic `(LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY)`, `LANGFUSE_BASE_URL` default `https://cloud.langfuse.com`).
- Biến mới trong `.env.example`: `LANGFUSE_CAPTURE_TEXT=0` (mặc định **tắt** gửi raw prompt/answer).
- Không có key hoặc cấu hình sai → `enabled = False` (no-op êm).
- Mọi lỗi mạng/timeout (`timeout_seconds=3.0`) bị nuốt an toàn (`fail-open`), tuyệt đối không ghi log `LANGFUSE_SECRET_KEY`, `GEMINI_API_KEY` hay header auth.

### 2.2. Các trường telemetry chuẩn (`TraceRecord`)
- `request_id: str`
- `board_id: str`
- `route_kind: Literal["rag", "agent", "agent_stream"]`
- `model: str`
- `thinking_level: str`
- `status: str` (`answered`, `refused`, `model_error`, ...)
- `citation_count: int`
- `embedding_ms: float | None`
- `retrieval_ms: float | None`
- `llm_ttft_ms: float | None` (thời gian tới `delta` đầu tiên trên streaming, hoặc `None` nếu non-stream)
- `e2e_ms: float`
- Chỉ gắn `question_preview` / `answer_preview` (đã qua `redact_secrets` và cắt `500` ký tự) khi `LANGFUSE_CAPTURE_TEXT=1`.

### 2.3. Điểm gắn runtime
- **`src/answering/service.py`**: bọc `answer_question(...)` để đo `retrieval_ms` (và `embedding_ms` nếu retrieval trả telemetry), `e2e_ms`, `status` (`"refused"` / `"answered"` / error), `citation_count`, rồi gửi best-effort qua `get_runtime_tracer().record_trace(...)`.
- **`src/agent/service.py`**: bọc `chat_with_agent(...)` / `stream_chat_with_agent(...)` để đo `e2e_ms`, `llm_ttft_ms` (bắt tại `delta` đầu tiên khi có `on_event`), `status`, `citation_count` (`citations + referenced_cards + github_references`), `model`, `thinking_level`, rồi gửi best-effort.

---

## 3. Golden Dataset 25 câu (`evaluation/golden/nexora_srs/`)

- `corpus.jsonl`: tập tài liệu SRS/kiến trúc Nexora công khai (không PII, không secret, tách chunk rõ `document_id`, `chunk_id`, `file_name`, `page_number`, `start_offset`, `end_offset`, `content`). Bao phủ cả nghiệp vụ quản lý dự án **đa lĩnh vực** (Board, List, Card, Task, Dependency, Quick Notes, Specialty/Workload, RBAC, Knowledge Base RAG, GitHub Connector, HITL Proposals, AI Kill-Switch, WebSocket Realtime).
- `queries.jsonl`: đúng **25 câu** tiếng Việt có dấu, tái lập qua `GoldenCase` schema hiện có:
  - **20 câu `answerable=true`** (có `expected_chunk_ids`, `expected_citation_ids`, `expected_facts`).
  - **5 câu `answerable=false`** (negative/unanswerable: câu hỏi ngoài phạm vi tài liệu Nexora như bảng lương, mật khẩu DB production, chính sách hoàn tiền thương mại điện tử, số điện thoại khách hàng, dự báo cổ phiếu — bắt buộc AI từ chối/refusal `100%`).
- `manifest.json`: `kind: "real_document_quality"`, `version: "nexora-srs-v1"`, `chunk_snapshot: "corpus.jsonl"`, `chunk_snapshot_sha256`, `queries: "queries.jsonl"`, `queries_sha256`, `embedding: { "model_id": "gemini-embedding-001", "dimensions": 1024 }`, `chunking: { "version": "curated-srs-v1" }`.

---

## 4. Metric & Scorecard (`evaluation/metrics.py`, `evaluation/scorecard.py`)

### 4.1. Metric bổ sung (tất định, tái lập 100%)
1. **`context_precision_at_k(cases, results, k)` (`AP@3`):** Trung bình macro Average Precision tại top-k cho các câu `answerable`: với mỗi rank `i ∈ 1..k` có hit đúng lần đầu, cộng `hits_so_far / i`, chia cho `min(len(relevant), k)`.
2. **`negative_refusal_rate(cases, outcomes)`:** Tỷ lệ câu `answerable=false` được AI từ chối đúng (`refused=True` và không có citation giả).
3. **`answer_relevance(expected, answer_text, refused)`:** Cho câu `answerable`: tỷ lệ `expected_facts` (chuẩn hóa lowercase, bỏ dấu câu, hỗ trợ match token đa ngôn ngữ ≥ `0.7` token overlap cho từng fact) xuất hiện trong câu trả lời khi không refusal; trả `0.0` nếu refusal nhầm. Cho câu `negative`: trả `1.0` nếu refusal đúng, `0.0` nếu trả lời bịa.
4. **`faithfulness` (tất định ground-truth check):** Tỷ lệ câu trả lời không refusal có trích dẫn hợp lệ nằm trong `expected_chunk_ids` và không chứa số/mã khẳng định ngoài context đã retrieve; kết hợp kiểm tra citation bằng `citation_accuracy`. *(Không gọi thêm LLM-judge mặc định để tránh chạm RPM 429 và giữ kết quả tất định.)*

### 4.2. Ngưỡng nghiệm thu vs kết quả đo thực tế
Scorecard luôn tách rõ 2 cột: `Target` và `Measured` (`PASS` / `BELOW_TARGET` — tuyệt đối ghi kết quả thật kể cả khi chưa đạt):
- `Context Precision@3` ≥ `0.85`
- `Recall@3` ≥ `0.80`
- `Hit Rate@3` ≥ `0.90`
- `Faithfulness` ≥ `0.92`
- `Negative Refusal Rate` = `1.00` (`100%`)
- `Answer Relevance` ≥ `0.85`
- `p95 retrieval_ms` ≤ `350ms` *(ghi chú rõ nếu đo trên hybrid in-memory thay vì pgvector)*
- `p95 llm_ttft_ms` ≤ `1800ms`
- `p95 e2e_ms` ≤ `5000ms`

---

## 5. Benchmark Runner A/B (`evaluation/run_benchmark.py`)

- Tải `evaluation/golden/nexora_srs/` và xác minh SHA-256 checksum qua `evaluation/manifest.py`.
- Embed corpus và 25 query một lần bằng **`gemini-embedding-001`** (1024-dim, cache vector trong bộ nhớ phiên chạy để tiết kiệm quota & đảm bảo 2 nhánh A/B `LOW` vs `MEDIUM` dùng cùng **chính xác** tập retrieval!).
- Chạy **Hybrid Retrieval in-memory** (BM25 + dense cosine + RRF top-3) đo `embedding_ms` và `retrieval_ms`.
- Chạy live **`gemini-3.5-flash-lite`** với `generate_content_stream` (`--thinking low` rồi `--thinking medium`, tham số `--delay-seconds` để giữ an toàn dưới free-tier RPM 429) đo `llm_ttft_ms`, `e2e_ms`, `refused`, `citations`, `answer`.
- Hỗ trợ `--output-dir docs/evidence/2026-12-19-ai-issue-12` xuất đồng thời 4 file:
  1. `scorecard.json` (fingerprint model/corpus/SHA/env/timestamp, summary `LOW` & `MEDIUM`, failure list)
  2. `report.md` (bảng so sánh A/B `LOW` vs `MEDIUM`, mục tiêu vs thực tế, phân tích chi tiết các ca thất bại, ghi chú giới hạn môi trường in-memory vs pgvector, lệnh tái lập)
  3. `cases_low.csv` (25 dòng, mã hóa **`utf-8-sig` / UTF-8 BOM** để Excel mở tiếng Việt không lỗi font)
  4. `cases_medium.csv` (25 dòng, **`utf-8-sig`**)

---

## 6. Chiến lược kiểm thử

1. **Unit tests (`tests/observability/test_langfuse_trace.py`):**
   - `enabled=False` khi thiếu key, `fail-open` khi `httpx` lỗi/timeout.
   - Đúng endpoint `/api/public/otel/v1/traces`, header `x-langfuse-ingestion-version: 4`, auth Basic, các attribute timing (`embedding_ms`, `retrieval_ms`, `llm_ttft_ms`, `e2e_ms`).
   - Mặc định `LANGFUSE_CAPTURE_TEXT=0` không gửi raw question/answer; bật `=1` có redact secret.
2. **Evaluation metric & dataset tests (`tests/evaluation/test_nexora_srs_scorecard.py`):**
   - Xác minh `evaluation/golden/nexora_srs/manifest.json` SHA-256 hợp lệ, đúng **25 câu** (`20` answerable + `5` negative), ID duy nhất, không trùng/rỗng.
   - Test `context_precision_at_k` (`AP@3`), `negative_refusal_rate`, `answer_relevance`, scorecard target comparison, và xuất CSV UTF-8 BOM / JSON / Markdown.
3. **Runtime wiring tests:**
   - Verify `answer_question` và `stream_chat_with_agent` gọi tracer best-effort mà không làm thay đổi response/exception khi tracer lỗi.
4. **Live A/B benchmark run (với `GEMINI_API_KEY` thật):**
   - Chạy `evaluation/run_benchmark.py` thật trên cả 25 câu (`LOW` vs `MEDIUM`), lưu bộ 4 file kết quả thật vào `docs/evidence/2026-12-19-ai-issue-12/` và ghi nhận trung thực cả các ca chưa đạt ngưỡng (nếu có).
