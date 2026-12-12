# AI #6 Gemini Embedding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. User selected sequential work in this session, independent review before each commit.

**Status:** APPROVED trong chat2026-12-12. Task1 commit3cba6aa, Task2 commitfd069c5, Task3 code53dd9e3 và gate DB native đã đạt5PASS. Fullsuite690passed/37skipped, review độc lập sạch. Task1–3 complete; Task4–5 chưa bắt đầu; chưa được push/PR.

**Goal:** Chuyển ingestion/retrieval sang Gemini và lập chỉ mục lại tài liệu cũ từng board, giữ file gốc.

**Architecture:** Giữ pipeline, PostgreSQL/pgvector và hybrid search hiện có; thay adapter embedding/tokenizer và lấy top-k từ RRF. CLI bảo trì dùng original-file manifest, khóa advisory theo board và marker metadata bền vững; không xây job nền hoặc API lifecycle mới.

**Tech Stack:** Python 3.12, FastAPI, google-genai, tiktoken cl100k_base, psycopg, PostgreSQL 17/pgvector, Apache Tika, uv/pytest/Ruff.

**Spec:** [2026-12-12-ai-issue-6-gemini-embedding-design.md](../specs/2026-12-12-ai-issue-6-gemini-embedding-design.md)

## Global Constraints

- Model `gemini-embedding-001`, dimension1024, L2 tolerance1e-4; không embedding fallback.
- Document `RETRIEVAL_DOCUMENT`, query `RETRIEVAL_QUERY`; 3 attempts tối đa, chỉ 429/5xx, 15s/request và 50s/batch, backoff1s/2s.
- Chunk512/overlap64, tiktoken cl100k_base; Unicode/source/page/offset được bảo toàn.
- DB Prisma dùng chung; board + READY + deleted_at + fingerprint filters cho dense/BM25.
- Lệnh chủ động từng board; bảo trì chỉ KB/agent của board đó, card APIs hoạt động.
- API/code/messages tiếng Anh, tài liệu trao đổi tiếng Việt. Không commit secret hoặc file gốc thật.
- Bằng chứng phân biệt mock/cloud thật/DB thật/blocked. Review trước mỗi commit; không push/PR khi chưa có chỉ thị riêng.
- Không triển khai trước khi người dùng duyệt cả hai bản; phê duyệt tài liệu không đồng nghĩa cho phép push.

## Review Focus

- Query/document task types khác nhau có chủ đích nhưng cùng fingerprint — Task1/3.
- Tiếng Việt/emoji và chuỗi giống special token giữ nguyên nội dung, offset — Task2.
- BGE và Gemini cùng1024 chiều, BM25 không được vượt fingerprint hoặc soft-delete filter — Task3.
- CLI và API khác process phải cùng thấy maintenance, lỗi không mở board với chỉ mục dở — Task3/4.
- Reindex giữ ID và storage_key gốc, không trỏ sang file export; no-op/check không ghi hay gọi cloud — Task4.

## Chuẩn bị khi bắt đầu execution

- [ ] Đọc instructions áp dụng và hai master plan v2.2; xác nhận người dùng đã duyệt draft này.
- [ ] Inventory `git worktree list`, status, local commits và fetch `origin/staging` của AI. Local hiện báo `staging` ahead27; PR #5 đã merge, không reset/cherry-pick mù theo số ahead cũ.
- [ ] Dùng using-git-worktrees tạo nhánh `feat/ws2-gemini-embedding` từ remote staging đã kiểm tra, dưới `C:/Users/ADMIN/.codex/worktrees/<name>/ai`; attach checkout vào chat. Giữ nguyên local checkout/commit đang có.
- [ ] Copy hai draft đã duyệt vào worktree; kiểm tra baseline `uv run ruff check .` và `uv run pytest`, ghi lỗi/skip sẵn có. Không chạy test ghi DB vào DB nhóm.
- [ ] Kiểm tra dependency BE #8/PR #14 và contract schema/file export. Chưa bàn giao thì vẫn làm phần unit sau duyệt nhưng đánh dấu gate DB/E2E blocked.

## File map

| Nhóm | File chính |
| --- | --- |
| Cloud adapter | `src/embedding/gemini.py` mới; `embedder.py`, `config.py`, `runtime.py`, `__init__.py`, `exceptions.py` sửa |
| Chunking | `src/ingestion/chunking/tokenizer.py`, `chunker.py`, `src/documents/versions.py`, `models.py`, `src/ingestion/pipeline.py` |
| Retrieval/DB | `src/retrieval/{metadata,dense,ranking,workflow,search_documents,schemas}.py`, `src/persistence/{document_storage,chunk_reader}.py` |
| Maintenance | `src/persistence/board_index.py`, `src/ingestion/reindex.py`, `scripts/db/reindex_board.py` mới |
| API/callers | `src/api/{search,answers,agent,documents}.py`, `src/agent/{retriever,service}.py`, `src/answering/service.py`, `src/main.py` |
| Cleanup | `src/reranking/`, ingestion/search scripts, `evaluation/` callers, container/config docs, `pyproject.toml`, `uv.lock`, `.env.example`, `README.md` |
| Evidence | `docs/evidence/2026-12-12-ai-issue-6/README.md`; handover riêng trong `docs/handovers/2026-12-12-ai-issue-6-backend.md` |

Không sửa repo Backend/Frontend trong PR AI #6.

## Task 1: Adapter Gemini có giới hạn rõ ràng

**Files:** embedding files ở file map; `pyproject.toml`, `uv.lock`, `.env.example`; tạo `tests/embedding/test_gemini_embedder.py`.

**Interfaces:** `GeminiEmbedder` thực thi Embedder, nhận SDK client và clock/sleeper inject được để test. `embed_texts(texts, batch_size=None)` / `embed_chunks(chunks, batch_size=None)` cho document; `embed_query(text: str) -> list[float]`. Runtime dùng singleton được đóng qua FastAPI lifespan; không cloud call khi import/health.

- [x] Viết test fail: SDK được gọi đúng model, dimension và task type; vector trả đúng thứ tự/count, finite, norm1. Query dùng `RETRIEVAL_QUERY` còn chunk dùng `RETRIEVAL_DOCUMENT`.
- [x] Thêm test fail: 429/503 rồi thành công → ≤3 calls; 400/401/timeout không retry; zero/wrong-length/nonfinite bị từ chối; SDK retry ngầm không nhân attempts; fake clock xác nhận deadline50s.
- [x] Chạy `uv run pytest tests/embedding/test_gemini_embedder.py -q`, ghi failure thực tế trước khi viết adapter.
- [x] Cài google-genai theo Python3.12 và khóa uv.lock; thêm GEMINI_API_KEY mẫu rỗng, triển khai adapter/config/runtime và vòng đời client. Không đổi chat model của #7.
- [x] Chạy lại test adapter và các test embedding/config bị ảnh hưởng; kiểm tra import/health không cần key hay tải model. Giữ dependency local tạm thời đến Task5 nếu caller chưa được chuyển hết.
- [x] Chạy Ruff/format file thay đổi, dependency audit, review độc lập và sửa findings trước commit `feat(embedding): add bounded Gemini embedding adapter`.

## Task 2: Tiktoken và metadata chunking

**Files:** chunking/documents/pipeline từ file map; update `tests/ingestion/chunking/`, `tests/ingestion/workflow/`, tạo fixture UTF-8 nhỏ không chứa dữ liệu người dùng.

**Interfaces:** `TiktokenTokenCounter` giữ `name`, `revision`, `count_tokens(text, add_special_tokens=False)` và `encode_ids(...)` của TokenCounter. `chunk_document(...)` giữ signature, default512/64; fingerprint chunking version2.0.0.

- [x] Viết test fail với tiếng Việt, emoji, text giống special token, đoạn dài không khoảng trắng: mỗi chunk ≤512 token, `content == cleaned_text[start:end]`, offset hợp lệ, không ký tự thay thế phát sinh.
- [x] Thêm assertions overlap mục tiêu64 ở đoạn có đủ ngữ cảnh; page chỉ giữ nếu extractor có. TXT/MD không gọi Tika, PDF/DOCX vẫn dùng Tika.
- [x] Chạy `uv run pytest tests/ingestion/chunking tests/ingestion/extraction -q`, ghi failure mới.
- [x] Thêm tiktoken, thay tokenizer mặc định, cập nhật metadata/version và caller pipeline; giữ recursive character slices hiện có, điều chỉnh splitter nếu test token budget không đạt.
- [x] Chạy lại suite chunking + workflow; ghi bộ sample và kết quả. Không download BGE tokenizer trong các test mới.
- [x] Ruff/format, audit dependency nếu lockfile đổi, review rồi commit `feat(ingestion): use tiktoken with source-preserving chunks`.

## Task 3: Retrieval/SQL và trạng thái bảo trì thống nhất

**Files:** retrieval/DB/API/callers ở file map; tạo `src/persistence/board_index.py`, `tests/persistence/test_board_index.py`; cập nhật test metadata/read-boundary/API và SQL unit tests.

**Interfaces:**

- `BoardIndexBusyError` và `BoardIndexRebuildRequiredError` là lỗi miền; mapper API dùng mã lỗi spec, không chuyển thành no-results.
- `board_kb_session(board_id: UUID, *, mode: Literal["read", "reindex"], storage: ConnectionProvider)` là context manager: read lấy shared advisory lock và kiểm tra marker/fingerprint; reindex lấy exclusive và cho phép marker pending. Reentrant cùng board trong một call chain dùng context-local state để không tự khóa lẫn nhau. Connection lock sống tới khi context kết thúc, được đóng trong finally.
- `EmbeddingFingerprint` mang đầy đủ các giá trị trong spec; query lấy contract từ adapter + tokenizer config hiện tại.
- `retrieve_hybrid`/`search_documents` giữ giới hạn top-k và projection; bỏ cross-encoder, score compatibility alias theo spec.

- [x] Viết test unit fail cho full fingerprint/filter/enum và chọn RRF;5test SQL/lock thật cũng đã viết nhưng đang SKIPPED, chưa xác nhận RED/GREEN trên DB.
- [x] Chạy test PostgreSQL hai connection và Prisma schema thật:5PASS trên PG17.12/pgvector0.8.7 native port55433,17Prisma migrations. Snapshot schema trùng merged Backend stagingc534c91; evidence native-pg17-results.md.
- [x] Viết test API: `/search`, `/answer`, `/agent/chat` trả503 KB_REINDEXING trước cloud/LLM khi guard báo bảo trì; `/documents` upload bị chặn trước stage/record mutation. Domain error không bị generic catch hoặc runner nuốt.
- [x] Tests unit mới đã quan sát RED13; regression cleanup từ review đã quan sát RED6 rồi GREEN. DB ghi BLOCKED riêng.
- [x] Triển khai SQL/fingerprint, guard và API mapper; wrapper public retrieval/ingestion dùng guard, reindex sau này dùng context đã sở hữu. Bọc toàn bộ retrieval cần thiết trong shared scope, không chỉ bước HTTP đầu tiên.
- [x] Thay rerank bằng RRF stable top-k; cập nhật answering, agent retriever và evaluation adapter để không gọi CrossEncoder. Giữ response field cũ, mô tả alias trong docs/API schema.
- [x] Chạy toàn suite bao gồm các nhóm trên với PRISMA_TEST_DATABASE_URL riêng:690passed/37skipped;5DB mới thật sự PASS (không còn skip). Xác minh hai board, soft delete, enum/fingerprint/guard; reviewer tự rerun5PASS. Không dùng bootstrap thay Prisma.
- [x] Ruff/format, review và lưu tiến độ bằng commit local `feat(retrieval): enforce Gemini index compatibility and board maintenance`; không đồng nghĩa Task3 đã nghiệm thu DB. Evidence task3-results.md ghi685pass42skip, gồm5DB-blocked.

## Task 4: Lệnh lập chỉ mục lại từ file gốc

**Files:** tạo `src/ingestion/reindex.py`, `scripts/db/reindex_board.py`, `tests/ingestion/test_reindex_board.py`, `tests/persistence/test_reindex_board_database.py`; sửa `pipeline.py`, `document_storage.py` để giữ source identity và metadata marker.

**Interfaces:** `reindex_board(board_id: UUID, sources_manifest: Path, *, check_only: bool = False) -> ReindexSummary`; summary chứa board_id, document_count, succeeded và failed_document_id nếu có. CLI exit0 thành công/no-op/check; khác0 cho preflight/lock/provider/processing failure. Không in credential/source content.

- [ ] Viết test fail `--check`: không ghi và không gọi Gemini; manifest thiếu/thừa/chéo board hoặc checksum sai bị từ chối trước claim/replace. Empty board no-op.
- [ ] Viết test fail hai tài liệu: giữ IDs/uploader/file_name/storage_key/checksum, thay chunks nguyên tử và fingerprint; không xóa file; rerun không nhân documents hoặc trùng chunk_index.
- [ ] Viết test fail khi tài liệu thứ2 lỗi: marker pending còn bền vững, read bị chặn sau release lock/restart; chạy lại thành công mới complete toàn run. In failure và exit khác0.
- [ ] Chạy tests để xác nhận fail rồi triển khai preflight → exclusive scope → model smoke → marker pending → tuần tự ingest → verify tất cả → complete theo spec.
- [ ] Bổ sung `source_metadata` override vào pipeline cho reindex (hoặc hàm nội bộ tương đương): nguồn bytes vẫn được validate/checksum, storage_key lấy record gốc, không ghi đường dẫn export. Merge metadata không làm mất index_migration.
- [ ] Đưa module CLI qua `scripts.local_env` theo pattern repo; không tạo service background hoặc tự gọi lệnh ở startup.
- [ ] Chạy unit và DB integration trên schema Prisma test. Lấy bằng chứng before/during/after, so sánh board khác không đổi, không chạy vào dữ liệu nhóm ở bước test.
- [ ] Ruff/format, review rồi commit `feat(maintenance): reindex a board from preserved source files`.

## Task 5: Gỡ model local, smoke thật và hồ sơ bàn giao

**Files:** cleanup + evidence ở file map; cập nhật `.env.example`, README, test markers/fixtures và test legacy không còn phản ánh runtime. Không chỉ skip toàn bộ test cũ để có màu xanh.

- [ ] Rà `rg -n 'BgeM3|BAAI/|sentence_transformers|import torch|from tokenizers|CrossEncoder|AI_RERANK|HF_HUB' src scripts evaluation tests` và container/config files; phân biệt dữ liệu lịch sử để test loại BGE với code còn thực thi local model.
- [ ] Chuyển hết caller ingestion preview/search/evaluation/startup; gỡ local embedder/reranker cùng torch/sentence-transformers/tokenizers và nguồn index CPU trong pyproject/uv.lock. Nếu numpy còn được import, khai báo trực tiếp hoặc bỏ import; không dựa vào dependency bắc cầu bị gỡ.
- [ ] Thay test BGE bằng test contract Gemini tương ứng; giữ test chống trộn fingerprint cũ. Test lazy imports/entrypoints bảo đảm không cần thư viện local model hoặc cloud call lúc import.
- [ ] Viết smoke cloud opt-in có marker `cloud`, dùng key thật từ môi trường, không commit key. Xác nhận 1024/norm/task thực tế và bộ mẫu retrieval nhỏ có nội dung biết trước.
- [ ] Với Backend đã bàn giao: chạy migrate trên DB test sạch, Tika thật, reindex board mẫu ≥2 tài liệu rồi query; ghi manifest đã che thông tin, SHA, phiên bản SDK/DB, lệnh/exit code, expected vs actual, pass/fail/skip. Nếu thiếu dependency ghi chưa nghiệm thu, không đóng #6.
- [ ] Chạy `uv run ruff check .`; `uv run ruff format --check <changed-python-files>`; `uv run pytest`. Chạy cloud/DB/Tika opt-in riêng, không cho tests mặc định âm thầm phát sinh chi phí cloud.
- [ ] Dependency audit trước commit (`uvx pip-audit` quét environment/lock export của dự án, không môi trường của chính pip-audit); phân loại phát hiện và ghi evidence. Không tự nâng toàn bộ dependency ngoài scope để che cảnh báo.
- [ ] Cập nhật handover Backend theo schema/lock/marker/code thực tế; không thay repo khác hoặc đăng GitHub khi chưa được yêu cầu.
- [ ] Review độc lập trước commit `refactor(ai): remove local models and document Gemini migration evidence`. Sửa mọi lỗi quan trọng rồi chạy lại checks bị ảnh hưởng.

## Trình tự commit và nghiệm thu

Tổng cộng 5 phần code theo thứ tự trên; mỗi phần có kiểm thử phù hợp và reviewer trước commit. Spec/plan/handover đã duyệt được đưa vào commit liên quan đầu tiên. Nếu giữa task còn caller cũ thì chỉ gỡ dependency ở Task5; không tuyên bố hoàn thành toàn issue dựa trên targeted tests.

Trước bước bàn giao cuối: review toàn diff `origin/staging...HEAD`, xác nhận worktree sạch và gate/evidence ở cùng SHA cuối. Chỉ ghi sẵn đề xuất PR base staging, dependency và `Closes #6` khi đầy đủ nghiệm thu; **chưa push hay mở PR** nếu chưa có chỉ thị mới.

## Self-review của plan

- Spec sections4/5 → Task1/2/3; sections6/7 → Task3/4; section8 → chuẩn bị + handover + Task5; section9 → tests/gates/evidence.
- Các trường hợp Review Focus đều được đưa vào task sở hữu; không mở rộng sang zero-downtime, checkpoint resume, LLM fallback hoặc UI.
- Các tên file mới là đề xuất; kiểm tra lại ở remote staging trước execution. Nếu upstream đã giải quyết một phần, dùng implementation hiện có và cập nhật plan, không viết song song.
