# Bàn giao Người 1 — AI issue #6

Trạng thái: spec/plan đã được người dùng duyệt2026-12-12; còn chờ đối chiếu contract với Người1. Không phải yêu cầu đã gửi lên GitHub.

## Phần đã thống nhất với người dùng

Giữ file gốc, dùng lệnh bảo trì chủ động từng board, tạm dừng hỏi đáp tài liệu trong lúc lập chỉ mục lại. Không ảnh hưởng card APIs. AI #6 chưa xây KB lifecycle API, Gemini chat hay KB UI.

## Cần từ Backend trước khi nghiệm thu

1. Schema Prisma/pgvector chung đã migrate và kiểm tra trên DB test: documents/document_chunks, DocumentStatus, vector1024, index cosine, offset và soft delete. PR #14 đang có review cần xử lý; không coi PR mở là schema đã bàn giao.
2. Backup DB và xác định tài liệu đang nằm ở DB chung hay DB AI cũ. Nếu cần chuyển records thì bàn giao IDs, board/user FKs, checksum và storage_key trước reindex; AI không tự migrate dữ liệu qua hai DB trong task này.
3. File gốc đọc được: đợt đầu dùng bản export/mount local và manifest `{documents:[{document_id,path}]}`. Với file lưu R2, cung cấp bản export đúng bytes/checksum; không ghi đè source key trong DB bằng path export.
4. KB proxy cần giữ HTTP503 và detail.code `KB_REINDEXING` / `KB_REINDEX_REQUIRED`; UI mapping để task KB UI sau, không đổi thành lỗi xác thực hoặc no-results.
5. Nếu KB upload/retry/delete chạy ở Backend: trước mutation file/record phải dùng cùng board advisory lock + kiểm tra metadata marker với AI. Spec đề xuất SHA256 của UTF-8 `nexora:kb-index:<board_uuid_canonical>` (UUID chữ thường có gạch ngang), 8 byte đầu big-endian signed int64; metadata.index_migration pending chặn ngay cả khi CLI đã thoát. Cần đối chiếu implementation cùng test vector giữa Python/Node và thêm test hai process.
6. Không chặn tạo/sửa/kéo card hoặc board khác. Lệnh hoàn tất mới mở lại hỏi đáp; lệnh thất bại giữ trạng thái cần bảo trì để người vận hành chạy lại chủ động.

## Cấu hình

AI giữ BACKEND_INTERNAL_URL/INTERNAL_SERVICE_KEY theo PR #5; EXPRESS_BASE_URL vẫn là http://127.0.0.1:3000. GEMINI_API_KEY chỉ trong AI service. Không đổi tên hoặc precedence config ngầm.

## Bằng chứng nghiệm thu chung

DB test đã migrate bằng Prisma; board mẫu có ≥2 file gốc; kiểm tra reindex đang chạy → query503 → hoàn tất query đúng → board khác/card APIs vẫn dùng được; IDs và storage_key trước/sau không đổi. Ghi rõ mock so với cloud/DB/Tika thật và các phần còn blocked.
