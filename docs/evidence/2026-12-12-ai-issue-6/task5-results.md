# Task5 — Cloud-First và smoke Gemini/Tika/Prisma thật

Ngày2026-12-12. Nhánh `feat/ws2-gemini-embedding`, base Task5 `2b5f29e`, base toàn nhánh `4fe136d`. Bản cuối nằm trong commit chứa hồ sơ này. Người dùng yêu cầu thực hiện phần5, test có bằng chứng, review trước commit; chưa cho phép push/PR.

## Đã thay đổi

- Gỡ BgeM3Embedder, BgeM3Tokenizer và toàn bộ implementation cross-encoder; protocol embedding còn nhẹ, không import thư viện model. Chuyển preview/evaluation factories sang Gemini và tiktoken. Các tham số reranker cũ được nhận và bỏ qua để giữ tương thích caller; không còn đường chạy model local.
- Bỏ torch/sentence-transformers/tokenizers cùng PyTorch CPU index khỏi pyproject/lock. `uv sync --locked --group dev` thực sự uninstall31 package; lock còn48 package. torch, sentence-transformers, tokenizers, transformers, huggingface-hub và filelock đều không còn cài. Project không còn import numpy trực tiếp; numpy còn là dependency hợp lệ của pgvector/rank-bm25.
- Cấu hình embedding mặc định là Gemini; ingestion/preview/adapter dùng batch8. Chunk512/64, cl100k_base; PDF/DOCX qua Tika, TXT/MD strictUTF-8. Preview hiển thị đúng tokenizer/provider, không có CPU/CUDA flag. Import/health không tạo SDK client, không cần key hoặc model cache.
- Compose chỉ khởi động AI+Tika và yêu cầu DB chung đã được Backend Prisma migrate. Bỏ DB/bootstrap/model-cache riêng và biến cấu hình reranker/HF. Cloud warmup mặc định0; truyền GEMINI_API_KEY từ cấu hình private.
- Corpus evaluation BGE đóng băng giữ nguyên bytes/checksum. Seeder Gemini vẫn kiểm tra model khớp manifest; benchmark CLI từ chối corpus lịch sử trước khi mở DB, không đổi nhãn vector. VariantC còn là RRF top-k compatibility alias, nhãn report không nói có cross-encoder.

## RED → GREEN và test tương ứng

1. Trước cleanup:3test cấu trúc RED — dependency local còn khai báo, import protocol kéo torch, preview còn --device/BGE. Sau cleanup các test import toàn entrypoint/health chạy với meta-path blocker cho mọi thư viện model và SDK client bị cấm tạo.
2. Benchmark legacy:1test RED vì mở DB trước phát hiện fingerprint không phù hợp; sau fix báo cần corpus Gemini, không mở DB hoặc gọi embedding.
3. Reviewer phát hiện console tokenizer label cũ:1test RED tái hiện `BGE-M3 @ 0.14.0` dù tokenizer là cl100k_base; sửa lấy đúng tên/revision từ chunking config rồi GREEN.
4. Reviewer phát hiện batch ingestion2 lệch spec8:1test RED quan sát batch thực truyền vào embed_chunks; sửa dùng hằng Gemini8 rồi GREEN. Test runtime cache vẫn kiểm tra default8 và override3 hoạt động riêng.
5. Full suite trung gian phát hiện5 assertion/fixture theo BGE cũ; cập nhật double seeder khớp chính manifest lịch sử và bỏ kỳ vọng load_model local trong preview. Không giảm kiểm tra fingerprint hoặc thay checksum. Sau đổi batch, thêm một assertion default2 cũ được cập nhật thành8 và vẫn kiểm tra override.

Các test chỉ phục vụ implementation BGE/cross-encoder đã bị xóa cùng implementation; không skip để che lỗi. Contract batching/order/dimension/norm/input/lifecycle/retry/timeout được kiểm tra qua test_gemini_embedder; load-error/token-count/Unicode-offset/no-truncation qua tiktoken; top-k/tie/scope/score alias qua RRF và retrieval tests. Test chống legacy fingerprint/deleted/wrong board vẫn giữ. Số case giảm so với Task4 vì implementation/tests local đã được bỏ, không phải bỏ qua cả bộ để có kết quả xanh.

## Kết quả cuối

| Lệnh/kiểm tra | Kết quả quan sát |
| --- | --- |
| `uv sync --locked --group dev` | exit0; uninstall31 package local/transitive |
| Prisma `migrate deploy --schema <Backend snapshot>` trên DB test riêng | exit0;17migration, không có migration chờ áp dụng |
| `uv run pytest tests/embedding/test_gemini_cloud.py tests/ingestion/workflow/test_pipeline_smoke_db.py -vv -rs --tb=short` với RUN_CLOUD_TESTS=1 và PRISMA_TEST_DATABASE_URL riêng | **exit0,2 PASS,0 skip,7.17s** sau sửa batch8 |
| `uv run pytest tests/ingestion/extraction/test_integration_tika.py -vv --tb=short` | **exit0,4 PASS**,1.06s; DOCX/PDF thật qua Tika, TXT trực tiếp |
| `uv run pytest -q -rs --tb=short` với PRISMA_TEST_DATABASE_URL riêng, cloud opt-in tắt | **exit0,665 passed,32 skipped**,29.26s |
| `uv run ruff check .` | exit0 |
| `uv run ruff format --check <changed-python-files>` | exit0,29file |
| `uv lock --check` | exit0,48package |
| Docker Compose `config --quiet` với DB URL mẫu container-reachable | exit0; chỉ kiểm tra cấu hình, không build/start Docker |
| `git diff --check` | exit0 |
| `uvx pip-audit --path .venv/Lib/site-packages --format json` | **exit0,không có lỗ hổng đã biết**;30advisory filelock cũ hết khi dependency model được bỏ |

32skip trong full suite:2cloud chủ động tắt (đã chạy riêng và PASS),1Groq và1DeepSeek opt-in ngoài #6,10test Board DB chưa có TEST_BOARD_DATABASE_URL,18test schema/dev DB legacy chưa có TEST_DATABASE_URL. Mười ca Prisma của Task3/4 thực sự chạy trên DB17, không nằm trong số skip. Một warning Starlette/httpx TestClient còn có; không phải failure, không tự bổ sung HTTP client ngoài phạm vi cleanup.

## Smoke thật và môi trường

- SDK google-genai2.34.0, tiktoken0.14.0, psycopg3.3.6, Python pgvector0.5.1; server PostgreSQL17.12/pgvector extension0.8.7 ở127.0.0.1:55433, DBtest `nexora_ai_prisma_test`.
- Tika3.3.3 native, Java21.0.13+9, localhost9998. Dùng Java/JAR đã có trong ~/Tools, không cần bật Docker.
- Schema gồm17 migration Backend Prisma, tree trùng Backend stagingc534c91 như native-pg17-results.md. Migrate deploy chạy lại trên DBtest sạch dữ liệu xác nhận không còn pending migration. Không bootstrap bảng thay thế, không thay DATABASE_URL runtime của nhóm hoặc PostgreSQL18.
- Smoke document/query gọi Google thật, model gemini-embedding-001 cố định,1024d,finite,L2; semantic query phải gần tài liệu về Tika hơn tài liệu cafeteria.
- Smoke board tạo hai record fingerprint BGE cũ cùng FKs riêng rồi reindex DOCX/PDF gốc qua Tika+Gemini thật. Tìm lại đúng tên file/nội dung đã biết, IDs trả về thuộc hai document, board khác rỗng. Fixtures dọn row của chính mình; giữ file mẫu local ignored để đối chiếu hash.
- Manifest che ID/path, kích thước và SHA-256 của **đúng file đã gửi smoke cuối** nằm trong task5-live-environment.json. Nguồn tổng hợp: guide.docx và architecture.pdf, không dùng dữ liệu thật của nhóm. Key do người dùng đặt trong .env ignored; không in hoặc commit key/URL DB private.

Lượt chạy bị ngắt khi đang chuẩn bị lưu manifest làm các session native dừng. Đã kiểm tra và khởi động lại đúng PG17 test/Tika, không sửa PG18, rồi chạy lại smoke thành công. Raw log cloud cuối không phải lượt mock hoặc lượt bị ngắt.

## Review độc lập trước commit

Reviewer `review_ai6_task5_final` đọc Task5 từ2b5f29e và toàn nhánh từ4fe136d: không có Critical/Important findings; hai inconsistency nhỏ về tokenizer label/batch đã được executor sửa bằng RED→GREEN và final full suite đạt. Không dispatch reviewer lần hai chỉ để xác nhận các test đã sửa.

Reviewer tự chạy49test về Gemini contract/RRF/import-health/chunking/API maintenance/evaluation CLI PASS. Một ca khác bị chặn ở fixture temp-dir bởi sandbox; helper fullsuite bị từ chối ghi log, nên không tính là reviewer chạy fullsuite thành công. Root trực tiếp chạy fullsuite và cloud thật, có output đi kèm; reviewer không gọi lại paid cloud không cần thiết. Reviewer cho phép local commit sau khi ghi rõ hai inconsistency/gate cuối; các điều kiện đó đã được xử lý.

Những phần reviewer đặt ngoài phạm vi được executor giữ nguyên ranh giới:

- Backend tuân thủ lock/marker cho mutation: repo của Người1 và handover; chi phí nếu bỏ sót là nguồn đổi trong bảo trì, nên cần đối chiếu trước chạy dữ liệu nhóm.
- Migration/export/backup của DB runtime thật: DB test không chứng minh deployment readiness; chưa tuyên bố đã chạy dữ liệu nhóm.
- Corpus Gemini đóng băng/benchmark chất lượng: thuộc WS5, giữ fingerprint lịch sử; chi phí là CLI benchmark cần dataset Gemini mới trước sử dụng thật.
- Chat-provider migration và KB lifecycle APIs: issue#7/#8, không mở rộng #6; các luồng đó cần triển khai/kiểm thử riêng.

## Quyết định và giới hạn bàn giao

Compose chuyển sang DB do Backend quản lý thay vì demo DB bootstrap riêng; cần migrate và cấu hình URL truy cập được từ container. Giữ corpus lịch sử bất biến và từ chối sai fingerprint thay vì cho benchmark âm thầm trả rỗng. Hai sửa từ review là hoàn tất contract hiển thị/batch đã duyệt; không thêm tính năng ngoài happy path. Không có minor code finding bị để lại sau fix; warning TestClient được ghi ở trên.

Đã kiểm chứng phía AI với cloud/Tika/Prisma thật; **chưa nghiệm thu end-to-end qua Backend proxy trên dữ liệu nhóm**, chưa xác minh mutation Backend dùng lock/marker. Phần còn cần Người1 nằm trong handover. Không đóng issue hoặc tuyên bố sẵn sàng triển khai chỉ dựa trên smoke test riêng. Chưa push/PR, chưa sửa repo Backend/Frontend.

## Bằng chứng và chạy lại

- task5-cloud.txt, task5-tika.txt, task5-full-suite.txt: output thật, checkout path đã thay `<repo>`.
- task5-live-environment.json: phiên bản và manifest/hash nguồn mẫu thật, che IDs/paths.
- task5-audit.json: audit environment cuối.
- Raw local ignored: task5-red.log, task5-evaluation-red.log, task5-review-red.log, task5-batch-red.log, task5-cloud.log, task5-tika.log, task5-full-suite.log. Không xóa raw logs.

Xem docs/guides/testing.md để nạp key local, DB Prisma riêng và bật RUN_CLOUD_TESTS=1 cho đúng hai test smoke. Tắt opt-in khi chạy suite thường. Không dùng URL nhóm cho bất kỳ biến DB test nào.
