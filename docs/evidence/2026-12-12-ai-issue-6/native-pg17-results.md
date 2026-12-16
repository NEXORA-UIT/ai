# Chốt Task3 — PostgreSQL17/pgvector native, không dùng Docker

Ngày2026-12-12. Người dùng cho phép cài PostgreSQL17 và pgvector cổng riêng, giữ PostgreSQL18, chạy lại5ca DB và review trước commit. Không push/PR.

## Môi trường thực tế

- PostgreSQL **17.12**, bản Windows x64 portable EDB, nằm tại `.tools/postgresql17/pgsql`; data riêng `.local/pg17-data`.
- Listen **127.0.0.1:55433**, database riêng `nexora_ai_prisma_test`; không thay DATABASE_URL của ứng dụng/nhóm.
- pgvector **0.8.7**, build từ upstream tagv0.8.7 commit`f37c13f68b57d2c3472b2214fbcff699d6d34876`, cài DLL/control/SQL vào đúng PGROOT17; không cài extension vào PG18.
- MSVC build tools14.44.35207 và Windows SDK10.0.22621 từ Microsoft, installer signatureValid/Microsoft Corporation. Build tools ở `.tools/vs-buildtools`; SDK/VS installer có các thành phần hệ thống đi kèm theo cách cài của Microsoft.
- Archive PG17 SHA256 đã đối chiếu checksum EDB: `a8cc32b7b87f849fe02f53a07a08f5f3fea1941bd607d347f1454e0502806a08`.
- Mật khẩu admin/test được sinh ngẫu nhiên, chỉ trong `.local/pg17-admin.json`, `.local/pg17-admin.pw`, `.local/pg17-test.env` đã ignore. Không ghi password/connection URL thật vào commit hoặc log công khai.
- PostgreSQL18 vẫn là service`postgresql-x64-18`, trạng tháiRunning, port5432 còn listen. Không dừng service18, không sửa config/data/database của instance18.

Đây là **instance portable dành cho kiểm thử**, không phải thay DB dùng chung của Nexora và không tự khởi động theo Windows. Giữ worktree/thư mục `.tools`/`.local` nếu muốn tiếp tục dùng instance này; xóa worktree sẽ mất môi trường test này.

## Schema Prisma được kiểm tra

- Đã deploy **17 migration thật từ Backend Prisma**, không tạo bảng bootstrap thay thế.
- Snapshot lúc dựng DB: BackendPR14 commit`20c872b5be8e0a601dd473b57f89c9b8426a4575`.
- Trong lúc kiểm thử, PR14 được merge. Đã fetch staging và so sánh: Prisma tree ở snapshot trên **giống hệt** Backend staging`c534c91b1d74d01206e597b07114dc85adb16b0c`.
- Cả hai Prisma tree có hash`89ad8f2d37b057b1d13e925e41582c1881aeb358`. `git diff <snapshot> origin/staging -- prisma` rỗng; không cần giả định schema ứng viên vẫn là schema cuối.
- DB catalog xác nhận `vector(1024)`, enum`DocumentStatus`, HNSW cosine index, extensionversion0.8.7. Tên và checksum từng migration, schemaSHA256 nằm trong `native-pg17-environment.json`.
- Prisma command`migrate deploy --schema <snapshot/prisma/schema.prisma>` exit0. Helper in console ban đầu gặp encodingCP1252 sau khi migration đã thành công; logUTF-8 và catalog17migration xác nhận trạng thái, không reset schema hay bỏ qua migration lỗi.

## Kết quả thực thi

| Kiểm tra | Kết quả |
| --- | --- |
| Build/install pgvector qua nmake | exit0 |
| Native PostgreSQL init/start | thành công, server17.12 tại55433 |
| Prisma migrate deploy | exit0,17migration được áp dụng |
| `uv run pytest tests/persistence/test_board_index_prisma.py -vv -rs --tb=short` | **exit0,5 PASSED, không skip**,3.13s |
| `uv run pytest -q --tb=short` với PRISMA_TEST_DATABASE_URL riêng | **exit0,690 passed/37 skipped**,34.12s |
| `uv run ruff check .` | exit0 |
| `uv lock --check` | exit0,81packages |
| Python dependency audit trước commit | exit1,30advisories baseline ở filelock4.2.4, không phát sinh dependency Python mới |

5ca thực sự chạy: hai connection/context cùng board bị loại trừ và board khác không bị khóa; pending marker bền vững; legacy READY yêu cầu reindex; dense/BM25 loại BGE/deleted/wrong-board/wrong-tokenizer; writer dùng enum/fingerprint Prisma đúng.

Sau5ca, catalog ghi0row trong User/Workspace/documents/document_chunks và0advisory lock còn giữ. Đây là DB test riêng mới tạo, không phải DB nhóm. Toàn suite bật chỉ PRISMA_TEST_DATABASE_URL; DATABASE_URL/TEST_DATABASE_URL được loại khỏi child process test để không chạm DB ứng dụng hoặc bộ schema legacy.

37skip còn lại là các ca opt-in baseline khác; **5ca Prisma không còn thuộc số skip**. Chưa nghiệm thu Gemini cloud/quota, Tika thật hay ingestion/reindex file gốc toàn luồng của Task4/5.

## Bằng chứng và khả năng chạy lại

- `native-pg17-environment.json`: truy vấn catalog thật, checksum, source commit, migration ledger và trạng tháiPG18.
- `native-pg17-five-tests.txt`: output5test thật, đã thay đường dẫn cá nhân bằng`<repo>`.
- `native-pg17-full-suite.txt`: outputfullsuite690/37, không chứa credential.
- Raw build/migrate/check/audit logs giữ local tại`raw/native-pg17-*`, không commit thư viện, compiler, clusterdata hoặc filecredential.

Từ thư mục worktree, kiểm tra/start/stop đúng instance riêng:

```powershell
& .tools/postgresql17/pgsql/bin/pg_ctl.exe -D .local/pg17-data status
# Chỉ start nếu instance đang dừng:
& .tools/postgresql17/pgsql/bin/pg_ctl.exe -D .local/pg17-data -l .local/pg17-server.log -w start
# Chỉ dừng instance test khi không còn dùng:
& .tools/postgresql17/pgsql/bin/pg_ctl.exe -D .local/pg17-data -m fast -w stop
```

Nạp URL private chỉ vào process con rồi chạy5test (không in URL):

```powershell
uv run python -c "from pathlib import Path; from scripts.local_env import load_local_env; import subprocess; load_local_env(Path('.local/pg17-test.env')); raise SystemExit(subprocess.call(['uv','run','pytest','tests/persistence/test_board_index_prisma.py','-vv','-rs']))"
```

Không dùng lệnh stop/drop/reset trên PG18. Không cần bật Docker cho bộ test này.

## Review trước commit

Reviewer độc lập `review_ai6_native_db_acceptance`: **clean, không có blocking findings**. Đã tự chạy5testDB thật:5PASS trong3.52s; xác minh server17.12/port55433/vector0.8.7,17checksum migration khớp snapshot/catalog/evidence, schemaSHA256 và Prisma tree khớp merged staging. Sau rerun, User/Workspace/Board/documents/document_chunks cùng advisory locks đều0. Đã kiểm tra PG18 serviceRunning và credential/tool binaries ignored, không có generated password trong evidence.

Giới hạn reviewer: không chạy lại fullsuite690/37 (đọc output đã lưu); sandbox chặn kiểm tra TCP ownership độc lập, nên xác minh PG18 service status; checksum/signature installer được rà theo evidence, không tải lại binary. Root agent đã trực tiếp chạyfullsuite và kiểm tra cả hai cổng.

Không có thay đổi production Python trong đợt dựng native/test này. **Gate DB Task3 đã đạt, chốt Task3.** Task4/5 và toàn issue#6 vẫn chưa hoàn tất. Không push/PR.

## Nguồn cài đặt

- https://www.postgresql.org/download/windows/
- https://www.enterprisedb.com/download-postgresql-binaries
- https://get.enterprisedb.com/postgresql/postgresql-17.12-4-windows-x64-binaries.zip.sha256
- https://github.com/pgvector/pgvector/tree/v0.8.7 (Makefile.win)
- https://aka.ms/vs/17/release/vs_BuildTools.exe (đã kiểm Authenticode)
