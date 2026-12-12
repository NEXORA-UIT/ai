# Task4 — lập chỉ mục lại từng board từ file gốc

Ngày 2026-12-12. Nhánh `feat/ws2-gemini-embedding`, base Task4 `c08167c51d70a616a6e67a492363dbedb397cc67`. Người dùng duyệt triển khai phần4, test có bằng chứng và review trước commit; chưa cho phép push/PR.

## Kết quả

- CLI `scripts.db.reindex_board`: một board/một manifest; `--check` chỉ đọc, không gọi Gemini hoặc ghi DB. File tương đối được tính từ thư mục manifest.
- Preflight đối chiếu đủ IDs chưa xóa của board và file gốc: tên, MIME, size, SHA-256; xác nhận board/schema Prisma/vector1024. Thiếu/thừa/trùng/chéo board hoặc checksum sai bị từ chối trước mutation.
- Chạy thật dùng exclusive advisory lock trên connection riêng, smoke model trước marker, rồi đánh dấu tất cả target pending trong transaction ngắn. Không giữ transaction trong lúc extraction/cloud.
- Xử lý tuần tự, giữ document ID, uploader, filename, storage_key/checksum và metadata khác; không đổi source key thành đường dẫn export. Thay chunks + fingerprint + READY + chunk_count nguyên tử cho từng tài liệu.
- Lỗi dừng ở tài liệu đầu tiên thất bại, trả summary có ID và CLI exit1. Pending còn trong DB sau khi release lock. Chạy lại toàn board thành công mới mở lại.
- Completion xác minh đúng tập tài liệu, run_id, READY, full fingerprint và chunk_count thực tế; chuyển tất cả marker complete trong một transaction, rollback cả transaction nếu chỉ một tài liệu chưa đạt.

## RED → GREEN và kiểm thử

Test được viết trước implementation. Lượt RED exit1 với hai lỗi collection vì chưa có các module `reindex`; log giữ tại `raw/task4-red.log`. Sau implementation, suite mới chạy 11 PASS rồi bổ sung smoke failure, CLI process riêng, cross-board và kiểm tra completion transaction thành 15 PASS.

| Kiểm tra | Kết quả thực thi |
| --- | --- |
| Unit preflight/check/empty/smoke/CLI error safety | 10 PASS |
| DB Task4 với schema Prisma thật | 5 PASS, không skip |
| Reviewer tự chạy lại 15 test Task4 | exit0, 15 PASS trong 19.34s |
| Toàn bộ `uv run pytest -q --tb=short` sau thay đổi cuối | exit0, **705 passed, 37 skipped**, 50.33s |
| `uv run ruff check .` | exit0 |
| `uv run ruff format --check` trên 7 file Python thay đổi | exit0 |
| `uv lock --check` | exit0, 81 packages |
| `git diff --check` | exit0 |
| Dependency audit environment dự án | exit1, **30 advisories baseline ở filelock4.2.4**, giống Task3; không đổi dependency/lockfile |

5 test DB chứng minh:

1. Board hai tài liệu BGE cũ: trước chạy `--check` không đổi record; trong embedding context khác không lấy được shared lock cùng board nhưng board khác dùng được; sau chạy IDs/source identity/unknown metadata còn nguyên, chunks chứa nguồn mới, indices liên tục, count đúng, full fingerprint và marker complete. Chạy lại lần nữa không nhân documents/chunk indices, hash file export giữ nguyên; board khác không đổi.
2. Lỗi ở tài liệu thứ hai: tài liệu thứ nhất đã lưu, mọi marker vẫn pending; release maintenance connection rồi read vẫn bị chặn. Rerun thành công xử lý lại cả hai và mở read.
3. CLI qua Python subprocess thật với `--check` và key Gemini/Google rỗng trả exit0; snapshot record trước/sau giống nhau.
4. Manifest board khác bị từ chối trước ghi, board nguồn không đổi và board đích vẫn rỗng.
5. Một document có count sai: completion bị từ chối và không có marker nào chuyển complete.

## Môi trường và giới hạn

PostgreSQL17.12 portable `127.0.0.1:55433`, pgvector0.8.7, DB riêng `nexora_ai_prisma_test`; dùng 17 migration Prisma thật. Snapshot tree giống Backend staging `c534c91` như `native-pg17-results.md`. Không dùng bootstrap AI hay DB runtime của nhóm. Sau suite cuối, User/Workspace/Board/documents/document_chunks đều 0 row và advisory locks 0. Không sửa PostgreSQL18 hoặc các repo khác.

**Embedding trong test DB là fake Gemini trả vector 1024/L2 hợp lệ.** Các test chạy extraction UTF-8/chunking/persistence/lock thật; chưa gọi Gemini cloud hoặc Tika thật. 37 skip là các test opt-in còn lại của suite; 5 test Task4 và 5 test Prisma Task3 đều thực sự chạy. Smoke Gemini/Tika thật, gỡ local model/dependencies và nghiệm thu tích hợp Backend thuộc Task5. Task4 không đủ để đóng toàn issue #6.

Backend vẫn cần giữ cùng dedicated connection cho shared lock → check marker → mutation file/record → unlock. Nếu Backend chưa triển khai contract thì AI không thể bảo đảm Backend không thay nguồn trong lúc reindex; yêu cầu đã ghi lại trong handover. Chưa chạy lệnh bảo trì trên tài liệu thật của nhóm.

## Review và quyết định triển khai

Reviewer độc lập `review_ai6_task4`, context riêng, đọc diff/untracked Task4 và spec sections6/7: **không có material findings; phù hợp để commit local**. Reviewer tự chạy 15 test trên PostgreSQL17 thật; không sửa code, commit hoặc làm tác vụ remote. Giới hạn review: vectors giả lập, cloud/Tika/dependency cleanup để Task5.

- Tách SQL/DTO nguồn vào `src/persistence/reindex_storage.py`, giữ các transaction ngắn ở persistence thay vì trộn vào orchestration; thêm dependency injection storage/embedder tùy chọn để test trên DB riêng. Chi phí: thêm một module nội bộ, CLI mặc định không thay đổi so với spec.
- Cập nhật `chunk_count` trong writer hiện có vì dữ liệu Prisma cần khớp chunks vừa thay. Chi phí: chạm thêm một field trong transaction READY hiện có; được test trên schema thật và full suite.

## Chạy lại và bằng chứng lưu

```text
uv run python -m scripts.db.reindex_board --board-id <uuid> --sources <manifest.json> --check
uv run python -m scripts.db.reindex_board --board-id <uuid> --sources <manifest.json>
```

DB test opt-in yêu cầu `PRISMA_TEST_DATABASE_URL` trỏ DB đã migrate thật. Không đặt `DATABASE_URL`/`TEST_DATABASE_URL` của nhóm cho full test suite. Ví dụ ở môi trường local đã chuẩn bị (file private bị ignore, không in giá trị):

```powershell
uv run python -c "import os,subprocess; from pathlib import Path; from scripts.local_env import load_local_env; load_local_env(Path('.local/pg17-test.env')); os.environ.pop('DATABASE_URL',None); os.environ.pop('TEST_DATABASE_URL',None); raise SystemExit(subprocess.call(['uv','run','pytest','tests/ingestion/test_reindex_board.py','tests/persistence/test_reindex_board_database.py','-vv','--tb=short']))"
```

- `task4-targeted.txt`, `task4-full-suite.txt`: output thực tế đã thay đường dẫn checkout bằng `<repo>`.
- `task4-audit.json`: báo cáo audit thực tế của environment `.venv/Lib/site-packages` bằng `uvx pip-audit --path ... --format json`.
- Raw logs local ignored: `raw/task4-red.log`, `task4-targeted.log`, `task4-full-suite.log`, `task4-ruff.log`, `task4-format.log`. Không xóa raw logs.
- Không commit manifest/export/key/URL private, DB cluster, compiler hoặc thư viện cài local. Không push hoặc tạo PR.
