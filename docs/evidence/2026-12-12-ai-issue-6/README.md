# AI #6 — Bằng chứng phần 1: Gemini embedding

Ngày: 2026-12-12. Worktree `C:/Users/ADMIN/.codex/worktrees/nexora-ai6/ai`, nhánh `feat/ws2-gemini-embedding`, base `4fe136d` (remote staging có merge PR #5). Spec/plan đã được người dùng duyệt trong chat, gồm pause KB mutations/agent khi bảo trì. Phần bảo trì chưa triển khai trong phần 1.

## Phạm vi đã làm

- Adapter Gemini cố định model/dimension/task pair; normalize1024/L2; không fallback.
- Tối đa3 attempts cho429/5xx, backoff1s/2s; SDK retry attempts1. Cancellation async với15s/request và50s/batch sau khi reviewer phát hiện sync HTTPX chỉ là inactivity timeout.
- Runtime cache adapter facade; mỗi request tạo/đóng SDK sync+async client trong cùng event loop. Không tái sử dụng async transport qua các lần asyncio.run. Shutdown vô hiệu hóa facade và clear cache; import/health không cần key hoặc khởi tạo client.
- Entrypoint dense query dùng embed_query của adapter; giữ fallback embed_texts cho legacy injected adapters. Fingerprint/tokenizer/RRF/SQL/cloud reindex hoàn chỉnh để Task2–5.

## RED → GREEN và checks

| Bước | Kết quả quan sát |
| --- | --- |
| Baseline `uv sync --frozen --group dev` | exit0, môi trường riêng; không copy .env nhóm |
| Baseline `uv run ruff check .` | exit0 |
| Baseline `uv run pytest` | exit0,620 passed/37 skipped |
| Test adapter trước implementation | exit1,20 failed vì chưa có module Gemini |
| Sau adapter đầu tiên | exit0,20 passed |
| Test lifecycle mới trước nối runtime | exit1,1 failed/22 passed: thiếu close_default_embedder |
| Query entrypoint trước sửa | exit1: task thực tế DOCUMENT, mong đợi QUERY |
| Targeted embedding/caller run | exit0,96 passed/3 skipped trước bổ sung review tests |
| Full suite lần đầu | exit1,3 failed/642 passed/37 skipped: MagicMock không có spec tự tạo embed_query, bypass cấu hình legacy embed_texts |
| Sửa test fixture | Mock legacy được giới hạn đúng interface cũ, không special-case mock trong production |
| Timeout review regression trước fix | exit1: HTTP local nhỏ giọt không bị hủy như mong đợi |
| Sau fix cancellation + hybrid fixture | exit0,38 passed/1 skipped |
| Full suite sau review fix | exit0,646 passed/37 skipped |
| SDK success serialization/parse thêm cuối | exit0,1 passed; task/dimension gửi đúng, response normalize đúng |

Gate cuối: `uv run ruff check .` exit0; `uv run ruff format --check` trên12 file Python thay đổi exit0; `uv lock --check` exit0; `uv run pytest` exit0, **647 passed,37 skipped trong38.17s**. `git diff --check` exit0. Các lượt RED và bộ test cuối được giữ raw logs ở `raw/` local; không đưa toàn bộ trace lặp vào commit. Không xóa raw logs.

## Review độc lập trước commit

Reviewer `review_ai6_task1`, đọc diff chưa commit so với base4fe136d và approved Task1 spec. Một finding P2: timeout SDK sync không bảo đảm elapsed time; đã tái hiện bằng SDK thật + HTTP server local rồi sửa bằng cancellable async request bên trong sync facade. Regression đã quan sát RED rồi GREEN. Không có finding code khác trong review. Không coi lượt review này là nghiệm thu Task2–5 hoặc live cloud.

## Dependency audit

Đã chạy `uvx pip-audit --path .venv/Lib/site-packages --format json --output ...` trên environment dự án (không phải environment của công cụ). Exit1:30 advisories ở `filelock 4.2.4`. Đã đối chiếu `git show origin/staging:uv.lock`: cùng phiên bản có sẵn trước phần 1. Không tự nâng dependency cũ trong task adapter. Google SDK2.34.0 và các dependency khác không có finding trong lần audit này. Báo cáo JSON được giữ để đối chiếu; đây không phải audit sạch.

## Giới hạn nghiệm thu

- SDK2.34.0 được chạy thật, network substitute bằng HTTPX MockTransport và HTTP server localhost. **Chưa gọi Gemini cloud thật**, chưa xác nhận key/quota/model1024 thực tế của nhóm.
- 37 skips liên quan service/model opt-in theo baseline. Không gọi DB nhóm hoặc Tika thật trong phần này.
- Còn tokenizer BGE, legacy model/cross-encoder và dependency nặng cho tới các task chuyển caller tương ứng; chưa hoàn thành hoặc đóng issue#6.
- Không push, không tạo PR, không sửa repo Backend/Frontend.

## Execution rulings

- Theo yêu cầu mới nhất chỉ hoàn thành Task1 trong turn này; không tự chuyển sang Task2 dù executing-plans mặc định tiếp tục liên tục. Review trước commit theo yêu cầu người dùng.
- Dùng ledger Markdown/PowerShell thay các helper bash của skill trên Windows; ledger trong `.superpowers/sdd/2026-12-12-ai-issue-6-gemini-embedding/progress.md`.
- Thêm dispatch QUERY ở dense.py ngay Task1 (vốn nằm nhóm retrieval Task3) vì chuyển runtime sang Gemini mà không nối task query sẽ tạo embedding sai ngay từ phần1; SQL/RRF/fingerprint đầy đủ vẫn ở Task3.
- Để enforce timeout thật và tránh client thuộc loop đã đóng: cache facade/factory thay vì cache SDK transport. Mỗi request đóng client trong context sở hữu; đổi injection từ `client` sang `client_factory`. Chi phí: không reuse connection pool qua các request, phù hợp đợt happy path; không thêm loop thread/worker pool tồn tại lâu dài.

## Files bằng chứng đi kèm

- `task5-results.md`: trạng thái cuối Cloud-First, gỡ dependency local, smoke Gemini/Tika/Prisma thật, review toàn nhánh và các giới hạn bàn giao.
- `task5-live-environment.json`, `task5-cloud.txt`, `task5-tika.txt`: version/hash của nguồn mẫu và output các test thật; không chứa key hoặc URL DB private.
- `task4-results.md`: lệnh reindex từng board, nguồn gốc/marker/CLI và DB thật; phân biệt vector giả lập với smoke cloud Task5.
- `native-pg17-results.md`: cập nhật mới nhất,5testDB thật PASS, fullsuite690/37, gateDB Task3 đã được giải tỏa.
- `task3-results.md`: lịch sử code/review Task3 tại53dd9e3 và lý do DB từng bị chặn.
- `task2-results.md`: kết quả phần2 tiktoken/UTF-8; các kết quả Task1 ở trên giữ lịch sử tại commit gốc.
- `task1-audit.json`: báo cáo audit thực tế.
- `task1-final-results.txt`: tóm tắt gate cuối từ output thực tế, gồm lệnh và kết quả.
- Các kết quả cuối có bản tóm tắt trong bảng; raw logs giữ local ở `raw/`.
