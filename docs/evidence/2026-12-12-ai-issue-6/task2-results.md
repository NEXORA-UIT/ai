# Task2 — Tiktoken và giữ nguồn trích dẫn

Base `3cba6aa`, nhánh `feat/ws2-gemini-embedding`. Người dùng yêu cầu tiếp tục từng phần, review trước commit; chưa cho phép push/PR.

## Thay đổi

- Tiktoken0.14.0 khóa trong uv.lock; cl100k_base, không truncation/BOS/EOS, special-token literals được coi là text thường.
- Default chunk512/overlap64, giữ recursive character slices, chunking_version2.0.0.
- Tokenizer name/revision và chunk size/overlap được giữ qua chunk → EmbeddedDocument.chunking_config → metadata DB, không mất metadata khác.
- TXT/MD đọc strict UTF-8 trực tiếp, không HTTP Tika; PDF/DOCX vẫn qua Tika và fallback /tika+/meta. TXT/MD không sinh trang giả từ form feed.
- Fixture Markdown tiếng Việt/emoji minh họa, không chứa dữ liệu người dùng.

## RED → GREEN và gate

| Giai đoạn/lệnh | Kết quả |
| --- | --- |
| Tests mới trước implementation | exit1,11 failed: thiếu tokenizer, TXT gọi Tika, MD bị từ chối |
| Implementation đầu tiên | exit1,10 passed/1 failed: chunking_config đặt nhầm dataclass; đã chuyển về EmbeddedDocument |
| Ingestion suite sau sửa field | exit1,96 passed/1 failed/5 skipped: test cũ yêu cầu TXT qua Tika |
| Sửa test fallback | Dùng PDF/DOCX để kiểm chứng Tika; TXT/MD local có test riêng |
| `uv run pytest` | exit0,659 passed/37 skipped trong31.87s |
| `uv run ruff check .` | exit0,All checks passed |
| `uv run ruff format --check <12 changed Python files>` | exit0,12 files already formatted |
| `uv lock --check` | exit0,81 packages resolved |
| `git diff --check` | exit0 |
| `uvx pip-audit --path .venv/Lib/site-packages --format json --output .../task2-audit.json` | exit1,30 baseline advisories ở filelock4.2.4, giống Task1; không có finding tiktoken trong lần audit |

Test với tiếng Việt, emoji, dấu tổ hợp, chuỗi dài không khoảng trắng và literal `<|endoftext|>`: ≤512token/chunk, source slices chính xác, offset tiến tới trước, không mất chữ hoặc sinh U+FFFD. Với word boundaries đủ ngữ cảnh, overlap đạt64token. Page/source metadata thực có được giữ, TXT/MD không bịa trang.

Raw logs giữ local/ignored tại `raw/task2-*.log`. Report audit được track. Test embedding/storage dùng fake vectors và DB cursor substitute; **không gọi Gemini/PostgreSQL/Tika thật** trong phần này.37skip như baseline, không coi là nghiệm thu toàn issue.

## Review trước commit

Reviewer độc lập `review_ai6_task2`: **không có actionable findings** trong diff so với3cba6aa. Đã rà Unicode slices, overlap/budget, extraction routing, page handling và metadata embedding/storage. Reviewer tự chạy22test mới/liên quan:22passed; lần đầu bị sandbox chặn temp directory, rerun bằng basetemp writable và tắt cache đã đạt. Reviewer không chạy lại toàn suite hoặc live DB/Tika.

## Rulings

- Giữ facade TikaClient hiện có, đọc UTF-8 sau boundary validate size/checksum; không thêm extractor hierarchy hoặc bỏ snapshot safeguards.
- Ghi tokenizer metadata vào document_storage ngay Task2 (file cũng thuộc Task3): cần giữ fingerprint document trước khi Task3 thêm SQL filters. Không đổi enum/filter/retrieval trong Task2.
- BGE classes/dependencies và CLI legacy để Task5 gỡ; tests mới dùng tiktoken thật và không download BGE.
- Chỉ chốt Task2 theo yêu cầu làm từng phần; Task3–5 chưa triển khai. Không push/PR.
