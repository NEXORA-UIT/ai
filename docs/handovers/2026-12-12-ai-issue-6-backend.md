# Bàn giao Người 1 — AI issue #6

Trạng thái: spec/plan đã được người dùng duyệt2026-12-12; còn chờ đối chiếu contract với Người1. Không phải yêu cầu đã gửi lên GitHub.

## Phần đã thống nhất với người dùng

Giữ file gốc, dùng lệnh bảo trì chủ động từng board, tạm dừng hỏi đáp tài liệu trong lúc lập chỉ mục lại. Không ảnh hưởng card APIs. AI #6 chưa xây KB lifecycle API, Gemini chat hay KB UI.

## Cần từ Backend trước khi nghiệm thu

1. Schema Prisma/pgvector chung đã migrate và kiểm tra trên DB test: documents/document_chunks, DocumentStatus, vector1024, index cosine, offset và soft delete. PR #14 đã merge; DB test AI dùng đúng Prisma tree của staging `c534c91`. Cần xác nhận migration/dữ liệu trên DB chạy chung trước nghiệm thu hai bên.
2. Backup DB và xác định tài liệu đang nằm ở DB chung hay DB AI cũ. Nếu cần chuyển records thì bàn giao IDs, board/user FKs, checksum và storage_key trước reindex; AI không tự migrate dữ liệu qua hai DB trong task này.
3. File gốc đọc được: đợt đầu dùng bản export/mount local và manifest `{documents:[{document_id,path}]}`. Với file lưu R2, cung cấp bản export đúng bytes/checksum; không ghi đè source key trong DB bằng path export.
4. KB proxy cần giữ HTTP503 và detail.code `KB_REINDEXING` / `KB_REINDEX_REQUIRED`; UI mapping để task KB UI sau, không đổi thành lỗi xác thực hoặc no-results.
5. Nếu KB upload/retry/delete chạy ở Backend: trước mutation file/record phải dùng cùng board advisory lock + kiểm tra metadata marker với AI. Spec đề xuất SHA256 của UTF-8 `nexora:kb-index:<board_uuid_canonical>` (UUID chữ thường có gạch ngang), 8 byte đầu big-endian signed int64; metadata.index_migration pending chặn ngay cả khi CLI đã thoát. Cần đối chiếu implementation cùng test vector giữa Python/Node và thêm test hai process.
6. Không chặn tạo/sửa/kéo card hoặc board khác. Lệnh hoàn tất mới mở lại hỏi đáp; lệnh thất bại giữ trạng thái cần bảo trì để người vận hành chạy lại chủ động.

## Cấu hình

AI giữ BACKEND_INTERNAL_URL/INTERNAL_SERVICE_KEY theo PR #5; EXPRESS_BASE_URL vẫn là http://127.0.0.1:3000. GEMINI_API_KEY chỉ trong AI service. Không đổi tên hoặc precedence config ngầm.

## Bằng chứng nghiệm thu chung

DB test đã migrate bằng Prisma; board mẫu có ≥2 file gốc; kiểm tra reindex đang chạy → query503 → hoàn tất query đúng → board khác/card APIs vẫn dùng được; IDs và storage_key trước/sau không đổi. Ghi rõ mock so với cloud/DB/Tika thật và các phần còn blocked.

## Cập nhật Task3

AI đã có guard shared/exclusive, full fingerprint SQL, lỗi503 và seam marker; chưa có lệnh reindex (Task4). DB gate đã đạt: PostgreSQL17.12/pgvector0.8.7 native port55433,17Prisma migrations,5test thậtPASS. PR14 đã merge; Prisma tree snapshot20c872b trùng stagingc534c91. Test dùng PRISMA_TEST_DATABASE_URL riêng, không dùng bootstrap AI hoặc DB nhóm. Backend/AI runtime DATABASE_URL vẫn chưa được đổi sang instance test này.

Backend phải giữ cùng một dedicated DB connection trong toàn bộ session advisory lock → kiểm tra marker → thao tác → unlock. Không lấy lock và unlock bằng hai Prisma pooled query độc lập: có thể dùng hai connection khác nhau và để lock bị giữ lại. Nếu dùng transaction-scoped locks thì phải thiết kế thời gian transaction riêng, không giữ transaction mở trong lúc chờ cloud; cần hai bên xác nhận trước tích hợp.

Giá trị fingerprint hiện tại: model gemini-embedding-001; model_revision gemini-embedding-001:retrieval-v1; provider google; task_profile document:RETRIEVAL_DOCUMENT/query:RETRIEVAL_QUERY; dimension1024; normalizedtrue; cl100k_base; tokenizer_revision0.14.0; chunk_size512; chunk_overlap64; chunking_version2.0.0. Marker namespace index_migration có state complete mới được mở lại. Đây là contract implementation cần đối chiếu, không phải Backend đã triển khai.

## Cập nhật Task4 — lệnh bảo trì đã có

Từ checkout AI, cấu hình `DATABASE_URL` trỏ đúng DB cần bảo trì và `GEMINI_API_KEY` bằng môi trường riêng. Kiểm tra trước khi chạy thật:

```text
uv run python -m scripts.db.reindex_board --board-id <uuid> --sources <manifest.json> --check
uv run python -m scripts.db.reindex_board --board-id <uuid> --sources <manifest.json>
```

Manifest UTF-8: `{"documents":[{"document_id":"<uuid>","path":"D:/kb-export/original.txt"}]}`. Path tương đối được tính từ thư mục chứa manifest. Phải cung cấp đủ và chỉ các document chưa soft-delete của board; file export giữ nguyên basename, MIME type, size và SHA-256 của record. Các file trùng tên có thể nằm ở thư mục export khác nhau. Không commit manifest thật hoặc bản export.

`--check` đọc và đối chiếu schema/file/record, không ghi DB hoặc gọi Gemini. Chạy thật giữ exclusive lock, smoke model, đánh dấu tất cả pending rồi xử lý tuần tự. Mỗi tài liệu giữ ID/uploader/source key, thay chunks và READY nguyên tử; `chunk_count` được cập nhật bằng số chunk thực tế. Chỉ khi toàn bộ READY/fingerprint/count đúng thì tất cả marker chuyển complete trong cùng transaction. Exit0 khi thành công/check/no-op; exit1 khi lỗi; ID tài liệu lỗi được in nếu lỗi xảy ra trong ingestion. Không in nội dung nguồn hoặc credential.

Nếu một tài liệu lỗi hoặc process dừng: marker pending giữ nguyên, không tự mở board và không tự gửi lại. Sửa cấu hình/file/provider rồi chạy lại toàn board cùng lệnh. File gốc và export không bị sửa/xóa. Phải sao lưu trước lần chạy trên dữ liệu nhóm. Backend vẫn cần triển khai lock/marker trong KB upload/retry/delete như mục5; AI không thể chặn mutation từ một Backend chưa tuân thủ contract.

Bằng chứng Task4 dùng DB Prisma thật và Gemini giả lập, gồm CLI `--check` qua process riêng không có key. Gemini/Tika thật và nghiệm thu tích hợp Backend còn thuộc Task5; không coi Task4 là đã hoàn thành toàn issue #6.

## Cập nhật Task5 — phía AI đã smoke cloud thật

Đã gỡ implementation và dependency torch/sentence-transformers/tokenizers/Hugging Face/cross-encoder. Runtime, preview và evaluation dùng Gemini; cl100k_base và RRF không cần local model. Batch mặc định8 thống nhất giữa adapter/ingestion/preview. Cấu hình cũ AI_RERANK/HF cache/CPU wheel index được bỏ; AI_WARMUP_MODELS mặc định0. Compose chỉ chạy AI+Tika, yêu cầu DATABASE_URL của DB chung đã được Backend migrate, không tự tạo DB/schema thay thế.

Smoke thật trên DB test PostgreSQL17.12/pgvector0.8.7 áp dụng17 migration Prisma: Gemini model cố định trả1024/L2; reindex hai tài liệu PDF/DOCX mẫu qua Tika3.3.3 và Gemini thật, tìm lại đúng nội dung đã biết. Hai test cloud PASS, không skip; mã nguồn/manifest che ID/hash/phiên bản và log được ghi ở `docs/evidence/2026-12-12-ai-issue-6/task5-results.md` cùng JSON environment. Các nguồn là file tổng hợp, không dùng tài liệu/DB nhóm.

Phần Backend còn cần đối chiếu trước chạy dữ liệu thật: migration/export/backup đúng DB runtime, proxy giữ503, mutation KB giữ cùng dedicated connection cho lock → check marker → thay file/record → unlock. Evidence phía AI không chứng minh Backend đã triển khai contract đó. Tạo corpus Gemini đóng băng để benchmark WS5 và migration chat/lifecycle ở issue#7/#8 vẫn riêng; corpus BGE lịch sử không bị đổi nhãn hoặc sửa checksum.

Các thay đổi chỉ commit local sau review; chưa push, tạo PR hoặc gửi tài liệu bàn giao lên GitHub.
